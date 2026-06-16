import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from timm.layers import trunc_normal_, DropPath
from typing import Optional
from harm_reduction_core import compute_layer_Q1_Q2_Gdg_dgdg, custom_fwd_bwd_per_sample

class Block(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim) # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x
    

class ConvNeXtVmapPart(nn.Module):
    def __init__(self, parent_convnext, num_classes, dims):
        super().__init__()              
        self.baseline = parent_convnext.baseline   
        self.vmap_sum_grads = parent_convnext.vmap_sum_grads
        self.num_blocks_vmap = parent_convnext.num_blocks_vmap
        self.depths_vmap = parent_convnext.depths_vmap.copy()
        self.num_classes = num_classes    

        self.grad_scale_params = dict()
        if parent_convnext.grad_scale_params is not None: 
            self.grad_scale_params = parent_convnext.grad_scale_params.copy()   
        self.optimizer_hyperparams = {}
        self.name_optimiser = None
        
        self.smooth_condition_Q1 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)  
        self.smooth_dgdg = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)

        if not self.baseline:
            self.head = nn.Linear(dims[-1], num_classes) #USE BIAS=True (i.e. default)

        self.name2params = dict(self.named_parameters())
        self.param2name = {p: n for n, p in self.name2params.items()}
        self.loss_fn = None
        if not self.baseline:
            self.weights = None               
        
    def register_optimizer_state(self, optimizer, name_optimizer):
        self.optimizer = optimizer
        self.name_optimiser = name_optimizer.lower()     
        for group in optimizer.param_groups:      
            for p in group['params']:
                self.optimizer_hyperparams[p] = group  
       
    def fwd_bwd_per_sample(self, feat, targets):         
        if self.num_blocks_vmap == 1:
            LR = self.optimizer_hyperparams[self.head.weight]['lr']
            logits, grad_input, self.weights = custom_fwd_bwd_per_sample(feat, targets, 
                                                                self.head, self.loss_fn,
                                                                self.name_optimiser, 
                                                                self.optimizer_hyperparams,
                                                                self.optimizer.state,
                                                                self.smooth_condition_Q1, self.smooth_dgdg, 
                                                                LR, self.grad_scale_params)
        else:
            raise NotImplementedError
        return logits, grad_input

    def forward(self, x):
        if not self.baseline:
            x = self.head(x)
        return x


class ConvNeXt(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000, 
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0., 
                 layer_scale_init_value=1e-6, head_init_scale=1.,
                 stem_drop_dim = 4,
                 grad_scale_params: Optional[dict]=None,
                 ):
        super().__init__()
        self.baseline = grad_scale_params is None or grad_scale_params["num_blocks_approx"] == 0
        self.grad_scale_params = grad_scale_params
        self.num_blocks_vmap = grad_scale_params["num_blocks_approx"] if grad_scale_params is not None else 0
        if self.baseline:
            assert self.num_blocks_vmap == 0
        else:
            assert self.num_blocks_vmap == 1, "As I want to use DDP and disable the requires_grad of the vmap part, it is "
            "simpler to only have the approximation using the linear head and doing a custom forward and backward for that"
        self.vmap_sum_grads = False # use AVG of loss like standard training
        if grad_scale_params is not None:
            self.vmap_sum_grads = grad_scale_params["sum_grads"]
        num_layers = sum(depths)
        self.num_blocks_tot = num_layers + 2 # including stem and head
        self.num_blocks_std = self.num_blocks_tot - self.num_blocks_vmap
        print(f"num_blocks_vmap={self.num_blocks_vmap}")
        print(f"num_blocks_standard={self.num_blocks_std}")
        print(f"num_blocks_tot={self.num_blocks_tot}")

        self.optimizer = None
        self.name_optimiser = None
        self.loss_fn = None
        self.optimizer_hyperparams = dict()     

        # Feature Blocks kwargs:
        # If number of blocks per stage are [A, B, C, D] and I want to have "N+1"-blocks (+1 for linear head)
        #  in vmap with C + D < N < B + C + D, then below it creates layer_vmap = [0, N-C-D, C, D] and 
        # layer_std = [A, B-(N-C-D), 0, 0]
        self.num_stages = len(depths)
        self.depths_vmap = [0] * self.num_stages
        n_blocks_vmap = self.num_blocks_vmap - 1  # exclude head
        pos = self.num_stages - 1
        while n_blocks_vmap > 0 and pos >= 0:
            take = min(depths[pos], n_blocks_vmap)
            self.depths_vmap[pos] = take
            n_blocks_vmap -= take
            pos -= 1
        self.depths_std = [l - v for l, v in zip(depths, self.depths_vmap)]        


        # deeper layers => higher probability of drop path
        self.dp_rates=[x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        self.layers_std = nn.ModuleList() # stem + stages + downsamples
               
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=stem_drop_dim, stride=stem_drop_dim),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.layers_std.append(stem)
    
        curr = 0
        for i in range(self.num_stages):
            depth = self.depths_std[i]
            if depth > 0:
                stage = nn.Sequential(
                    *[Block(dim=dims[i], drop_path=self.dp_rates[curr + j], 
                    layer_scale_init_value=layer_scale_init_value) for j in range(depth)]
                )
                self.layers_std.append(stage)

                # downsample belongs to std only if vmap has ZERO blocks in this stage
                if i < 3 and self.depths_vmap[i] == 0:
                    downsample_layer = nn.Sequential(
                            LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                            nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
                    )
                    self.layers_std.append(downsample_layer)
            curr += depths[i]
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6) # final norm layer
        if self.baseline:
            self.head = nn.Linear(dims[-1], num_classes)

        
        # VMAP PART        
        self.vmap_part = ConvNeXtVmapPart(self, num_classes, dims) # KEEP NAME self.vmap_part
        self.feat = None
        self.per_feat_grads = None


        self.apply(self._init_weights)
        if self.baseline:
            self.head.weight.data.mul_(head_init_scale)
            self.head.bias.data.mul_(head_init_scale)
        else:
            self.vmap_part.head.weight.data.mul_(head_init_scale)
            self.vmap_part.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def register_optimizer_state(self, optimizer, name_optimizer):
        self.optimizer = optimizer
        self.name_optimiser = name_optimizer.lower()     
        self.vmap_part.register_optimizer_state(optimizer, name_optimizer)

    def compute_layer_Q1_Q2_Gdg_dgdg(self, param, grad_per_sample):
        # This function is called only when we desire to collect statistics for some epochs      
        return compute_layer_Q1_Q2_Gdg_dgdg(param, grad_per_sample, 
                                            self.vmap_sum_grads,
                                            self.name_optimiser, 
                                            self.optimizer_hyperparams,
                                            self.optimizer.state)

    def set_loss_fn(self, loss_fn):
        # assuming AVERAGE reduction
        self.loss_fn = loss_fn
        self.vmap_part.loss_fn = loss_fn

    def backward(self, logits, targets):        
        if self.baseline:            
            loss = self.loss_fn(logits, targets)
            loss.backward()
        else:                        
            # Compute the final gradients for the std part of the model
            # Note that iff vmap_sum_grad is true then per_feat_grads assume sum over 
            # samples and weights are divided by batch size to go back to average scale
            if self.num_blocks_vmap == 1:
                weights = self.vmap_part.weights
            else:
                raise NotImplementedError("Only num_blocks_vmap=1 is implemented for ConvNeXt")
            grad_in = torch.einsum('b...,b->b...', self.per_feat_grads, weights)
            if grad_in.dtype != self.feat.dtype:
                grad_in = grad_in.to(self.feat.dtype)
            self.feat.backward(grad_in)

            # Release memory
            self.feat = None
            self.per_feat_grads = None
            self.vmap_part.weights = None

    def forward_std(self, x):
        # Standard backward pass
        for layer in self.layers_std:
            x = layer(x)
        x = x.mean([-2, -1])  # global average pooling            
        x = self.norm(x)
        if self.baseline:
            x = self.head(x)  
        return x
    
    def forward(self, x, targets=None):
        out_std = self.forward_std(x)
        if self.baseline:
            # i.e. num_blocks_vmap == 0
            return out_std
        
        self.feat = out_std
        if targets is not None:
            assert self.training
            # To get the vmap grads the forward-pass should be done also
            #  by vmap+functional_call. So it needs to be done inside this function
            logits, self.per_feat_grads = self.vmap_part.fwd_bwd_per_sample(self.feat, targets)
        else:
            logits = self.vmap_part(self.feat)
        return logits


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


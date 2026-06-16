# Modified from https://github.com/omihub777/ViT-CIFAR
import torch
import torch.nn as nn
from typing import Optional
from harm_reduction_core import get_sample_scales, compute_layer_Q1_Q2_Gdg_dgdg, custom_fwd_bwd_per_sample
from torch.func import functional_call, vmap, grad

class TransformerEncoder(nn.Module):
    def __init__(self, feats:int, mlp_hidden:int, head:int=8, dropout:float=0.):
        super().__init__()
        self.msa = MultiHeadSelfAttention(feats, head=head, dropout=dropout)
        self.ln1 = nn.LayerNorm(feats)
        self.ln2 = nn.LayerNorm(feats)
        self.mlp = nn.Sequential(
            nn.Linear(feats, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, feats),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        out = self.msa(self.ln1(x)) + x
        out = self.mlp(self.ln2(out)) + out
        return out

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, feats:int, head:int=8, dropout:float=0. ):
        super().__init__()
        self.head = head # NAME MUST BE HEAD
        self.feats = feats
        self.sqrt_d = (feats // head)**0.5
        self.q = nn.Linear(feats, feats)
        self.k = nn.Linear(feats, feats)
        self.v = nn.Linear(feats, feats)
        self.o = nn.Linear(feats, feats)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, n, f = x.size()
        q = self.q(x).view(b, n, self.head, f // self.head).transpose(1, 2)
        k = self.k(x).view(b, n, self.head, f // self.head).transpose(1, 2)
        v = self.v(x).view(b, n, self.head, f // self.head).transpose(1, 2)
        scores = torch.einsum("bhif,bhjf->bhij", q, k) / self.sqrt_d
        attn = scores.softmax(dim=-1)
        out = torch.einsum("bhij,bhjf->bhif", attn, v).transpose(1, 2).reshape(b, n, f)
        return self.dropout(self.o(out))

class ViTVmapPart(nn.Module):
    def __init__(self, parent_vit):
        super().__init__()
        self.baseline = parent_vit.baseline   
        self.num_blocks_vmap = parent_vit.num_blocks_vmap
        self.num_blocks_enc_vmap = parent_vit.num_blocks_enc_vmap
        self.num_blocks_tot = parent_vit.num_blocks_tot
        self.is_cls_token = parent_vit.is_cls_token
        self.patch_size = parent_vit.patch_size
        self.patch = parent_vit.patch
        self.vmap_sum_grads = parent_vit.vmap_sum_grads
        self.grad_scale_params = dict()
        if parent_vit.grad_scale_params is not None: 
            self.grad_scale_params = parent_vit.grad_scale_params.copy()   
        self.optimizer_hyperparams = {}
        self.name_optimiser = None
        self.num_classes = parent_vit.num_classes
                    
        self.smooth_condition_Q1 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)  
        self.smooth_dgdg = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)
        
        # Share embedding parts only if full vmap is active
        if self.num_blocks_vmap == self.num_blocks_tot:            
            self.emb = nn.Linear(parent_vit.f, parent_vit.hidden)        
            self.cls_token = nn.Parameter(torch.randn(1, 1, parent_vit.hidden)) if parent_vit.is_cls_token else None        
            self.pos_emb = nn.Parameter(torch.randn(1,parent_vit.num_tokens, parent_vit.hidden))
            
        self.enc_vmap = nn.Sequential(*[
            TransformerEncoder(parent_vit.hidden,
                               mlp_hidden=parent_vit.mlp_hidden,
                               head=parent_vit.head,
                               dropout=parent_vit.dropout,)
            for _ in range(self.num_blocks_enc_vmap)
        ])
        if self.num_blocks_vmap > 1:
            # (layer norm is included in the previous transformer encoder block)        
            self.head_norm = nn.LayerNorm(parent_vit.hidden)
        if self.num_blocks_vmap > 0:
            self.head = nn.Linear(parent_vit.hidden, parent_vit.num_classes)       
        
        if not self.baseline and self.num_blocks_vmap == 1:
            self.weights = None # weight per sample       
        self.name2params = dict(self.named_parameters())
        self.param2name = {p: n for n, p in self.name2params.items()}
        self.loss_fn = None
        self.per_param_grads = {} # 'head.weight', 'head.bias',...

    def register_optimizer_state(self, optimizer, name_optimizer):
        self.optimizer = optimizer
        self.name_optimiser = name_optimizer.lower()     
        for group in optimizer.param_groups:      
            for p in group['params']:
                self.optimizer_hyperparams[p] = group  
    
    @torch.no_grad()
    def backward_and_weights(self,):        
        # Compute Q1, Q2, Gdg, dgdg (note logits are not needed as grads of vmap-part are already computed)
        BS = None
        for name_param, param in self.name2params.items():            
            grad = self.per_param_grads[name_param] # e.g. 'head.weight' -> tensor of per-sample grads
            if BS is None:
                BS = grad.size(0)
                Q1 = torch.zeros((BS, BS), device=grad.device)
                Q2 = torch.zeros((BS, BS), device=grad.device)
                Gdg = torch.zeros(BS, device=grad.device)
                dgdg = torch.tensor(0., device=grad.device)

            l_Q1, l_Q2, l_Gdg, l_dgdg = compute_layer_Q1_Q2_Gdg_dgdg(param, grad, 
                                                        self.vmap_sum_grads,
                                                        self.name_optimiser, 
                                                        self.optimizer_hyperparams, 
                                                        self.optimizer.state)     
            Q1 += l_Q1
            if l_Q2 is not None:
                Q2 += l_Q2
            Gdg += l_Gdg
            dgdg += l_dgdg
        Q1 = 0.5 * (Q1 + Q1.t()) # assure symmetry of the gram matrix
        if self.name_optimiser == 'sgd':
            Q2 = Q1
        elif self.name_optimiser == 'adamw':
            Q2 = 0.5 * (Q2 + Q2.t())
        
        # Solve the optimization problem to get the weights
        LR = self.optimizer_hyperparams[self.head.weight]['lr']
        weights = get_sample_scales(Q1, Q2, Gdg, dgdg, 
                                    self.smooth_condition_Q1, self.smooth_dgdg, 
                                    LR, self.grad_scale_params) 
        if self.vmap_sum_grads:
            weights = weights / BS # going back to AVERAGE scale

        # Compute the final gradients for the vmap part of the model
        for name_param, param in self.name2params.items():       
            grad = self.per_param_grads[name_param]
            param.grad = torch.einsum('b...,b->b...', grad, weights).sum(dim=0)

        return weights

    def fwd_bwd_per_sample(self, feat, targets):         
        if self.num_blocks_vmap == 1:
            LR = self.optimizer_hyperparams[self.head.weight]['lr']
            logits, grad_input, self.weights = custom_fwd_bwd_per_sample(feat, targets, self.head, self.loss_fn,
                                                                self.name_optimiser, 
                                                                self.optimizer_hyperparams,
                                                                self.optimizer.state,
                                                                self.smooth_condition_Q1, self.smooth_dgdg, 
                                                                LR, self.grad_scale_params)
        else:   
            # use of vmap for general case
            BS = targets.size(0)
            # when collecting targets is None even though in training mode
            def loss_and_logits(params, feat_i, target_i):
                logits_i = functional_call(self, params, feat_i.unsqueeze(0))
                # Note: as loss is per sample (i.e. BS=1 for each) the grads are without reduction
                loss_i = self.loss_fn(logits_i.squeeze(0), target_i) 
                if not self.vmap_sum_grads:
                    loss_i = loss_i / BS  # AVERAGE
                return loss_i, logits_i
        
            (grads, logits) = vmap(
                grad(loss_and_logits, argnums=(0, 1), has_aux=True), in_dims=(None, 0, 0)
            )(self.name2params, feat, targets)
            self.per_param_grads, grad_input = grads
            logits.squeeze_(1)
        return logits, grad_input

    def forward_embed(self, x):
        # Used only when all model is in vmap (i.e. computing explicitly all per sample grads)
        # (b, c, h, w) -> (b, n, f)
        out = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size).permute(0,2,3,4,5,1)
        out = out.reshape(x.size(0), self.patch**2 ,-1) 
        # (b, n, f) -> (b, n, hidden)
        out = self.emb(out) 

        # Adding class token and positional embeddings
        if self.is_cls_token:
            # (b, n, f) -> (b, n+1, hidden)
            out = torch.cat([self.cls_token.repeat(out.size(0),1,1), out],dim=1)
        out = out + self.pos_emb
        return out
    
    def forward(self, x):
        if self.num_blocks_vmap == self.num_blocks_tot:
            x = self.forward_embed(x)
        x = self.enc_vmap(x)

        if self.num_blocks_vmap > 1:
            # (layer norm is included in the previous transformer encoder block)    
            x = x[:, 0] if self.is_cls_token else x.mean(1)    
            x = self.head_norm(x)
        if self.num_blocks_vmap > 0:
            x = self.head(x)
        return x
   

class ViT(nn.Module):
    def __init__(self,
                 num_classes:int=10,
                 img_size:int=32,
                 patch:int=8,
                 dropout:float=0.,
                 num_layers:int=7,
                 hidden:int=384,
                 mlp_hidden:int=384*4,
                 head:int=8,
                 is_cls_token:bool=True,
                 grad_scale_params: Optional[dict]=None,
                 ):
        super().__init__()        
        self.baseline = grad_scale_params is None or grad_scale_params["num_blocks_approx"] == 0
        self.grad_scale_params = grad_scale_params
        self.num_blocks_vmap = grad_scale_params["num_blocks_approx"] if grad_scale_params is not None else 0
        self.vmap_sum_grads = False # use AVG of loss like standard training
        if grad_scale_params is not None and grad_scale_params["sum_grads"] is not None:
            self.vmap_sum_grads = grad_scale_params["sum_grads"]
        self.num_blocks_tot = num_layers + 2 # including embedding and head
        self.num_blocks_vmap = min(self.num_blocks_vmap, self.num_blocks_tot)
        self.num_blocks_std = max(0, self.num_blocks_tot - self.num_blocks_vmap)
        self.num_blocks_enc_std = self.num_blocks_std -1  # -1 -> excluding embedding
        if self.num_blocks_vmap == 0:
            self.num_blocks_enc_std = num_layers
        self.num_blocks_enc_vmap = self.num_blocks_vmap -1  # -1 -> excluding head
        if self.num_blocks_std == 0:
            self.num_blocks_enc_vmap = num_layers
            
        assert self.num_blocks_vmap + self.num_blocks_std == self.num_blocks_tot
        print(f"num_blocks_vmap={self.num_blocks_vmap}")
        print(f"num_blocks_standard={self.num_blocks_std}")
        print(f"num_blocks_tot={self.num_blocks_tot}")

        self.optimizer = None
        self.name_optimiser = None
        self.loss_fn = None
        self.optimizer_hyperparams = dict()     

        self.hidden = hidden
        self.mlp_hidden = mlp_hidden
        self.head = head
        self.dropout = dropout
        self.num_classes = num_classes
        self.patch = patch
        self.is_cls_token = is_cls_token
        self.img_size = img_size
        self.patch_size = img_size // patch
        self.f = (img_size // patch)**2 * 3
        self.num_tokens = patch * patch + (1 if is_cls_token else 0)

        # Standard part
        if self.num_blocks_std > 0:
            self.emb = nn.Linear(self.f, hidden)        
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden)) if is_cls_token else None        
            self.pos_emb = nn.Parameter(torch.randn(1,self.num_tokens, hidden))
        self.enc_std = nn.Sequential(*[
            TransformerEncoder(hidden,
                               mlp_hidden=mlp_hidden,
                               head=head,
                               dropout=dropout,)
            for _ in range(self.num_blocks_enc_std)
        ])
        
        if self.num_blocks_std >= self.num_blocks_tot - 1:
            self.head_norm = nn.LayerNorm(hidden)
        if self.num_blocks_std == self.num_blocks_tot:            
            self.head = nn.Linear(hidden, num_classes)    

        # Vmap part
        self.vmap_part = ViTVmapPart(self) # KEEP NAME self.vmap_part
        self.params_vmap = dict(self.vmap_part.named_parameters())
        self.feat = None
        self.per_param_grads = {}
        self.per_feat_grads = {}
        
    def compute_layer_Q1_Q2_Gdg_dgdg(self, param, grad_per_sample):
        # Is needed also here because when collecting_stats  is activated in 
        # some epochs this function is called          
        return compute_layer_Q1_Q2_Gdg_dgdg(param, grad_per_sample, 
                                            self.vmap_sum_grads,
                                            self.name_optimiser, 
                                            self.vmap_part.optimizer_hyperparams,
                                            self.optimizer.state)
    
    def register_optimizer_state(self, optimizer, name_optimizer):
        # Is needed also here because when collecting_stats  is activated in 
        # some epochs this function is called     
        self.optimizer = optimizer
        self.name_optimiser = name_optimizer.lower()
        self.vmap_part.register_optimizer_state(optimizer, name_optimizer)

    def set_loss_fn(self, loss_fn):
        # assuming AVERAGE reduction
        self.loss_fn = loss_fn
        self.vmap_part.loss_fn = loss_fn
     
    def backward(self, logits, targets):        
        if self.num_blocks_std == self.num_blocks_tot:
            assert self.baseline            
            loss = self.loss_fn(logits, targets)
            loss.backward()
        else:
            if self.num_blocks_vmap == 1:
                weights = self.vmap_part.weights
            else:
                weights = self.vmap_part.backward_and_weights()            
            if self.num_blocks_std > 0:                
                # Compute the final gradients for the std part of the model
                grad_in = torch.einsum('b...,b->b...', self.per_feat_grads, weights)
                if grad_in.dtype != self.feat.dtype:
                    grad_in = grad_in.to(self.feat.dtype)
                self.feat.backward(grad_in)

            # Release memory
            self.feat = None
            self.per_feat_grads = None
            self.vmap_part.weights = None
 
    def forward_embed(self, x):
        # (b, c, h, w) -> (b, n, f)
        out = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size).permute(0,2,3,4,5,1)
        out = out.reshape(x.size(0), self.patch**2 ,-1) 
        # (b, n, f) -> (b, n, hidden)
        out = self.emb(out) 

        # Adding class token and positional embeddings
        if self.is_cls_token:
            # (b, n, f) -> (b, n+1, hidden)
            out = torch.cat([self.cls_token.repeat(out.size(0),1,1), out],dim=1)
        out = out + self.pos_emb
        return out
    
    def forward_head(self, out):
        return self.head(self.head_norm(out))
    
    def forward_std(self, x):
        # Standard backward pass
        if self.num_blocks_std == 0:
            return x
        x = self.forward_embed(x)
        x = self.enc_std(x)
        
        if self.num_blocks_std >= self.num_blocks_tot - 1:
            x = x[:, 0] if self.is_cls_token else x.mean(1)
            x = self.head_norm(x)
        if self.num_blocks_std == self.num_blocks_tot:
            x = self.head(x) # logits
        return x
    
    def forward(self, x, targets=None):
        out_std = self.forward_std(x)
        if self.baseline:
            # i.e. num_blocks_vmap == 0
            return out_std
        
        self.feat = out_std
        if targets is not None:
            assert self.training
            # To get the vmap grads the forward should be done also by vmap+functional_call
            # So it needs to be done in this forward function
            logits, self.per_feat_grads  = self.vmap_part.fwd_bwd_per_sample(self.feat, targets)
        else:
            logits = self.vmap_part(self.feat)
        return logits


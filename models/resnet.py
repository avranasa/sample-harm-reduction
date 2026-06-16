# modified from https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/resnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, Union
from timm.layers import (
    DropBlock2d,
    DropPath,
    AvgPool2dSame,
    LayerType,
    create_attn,
    get_act_layer,
    create_aa,
    to_ntuple,
)
from timm.layers.adaptive_avgmax_pool import SelectAdaptivePool2d
from harm_reduction_core import get_sample_scales, compute_layer_Q1_Q2_Gdg_dgdg, custom_fwd_bwd_per_sample
from torch.func import functional_call, vmap, grad


def get_padding(kernel_size: int, stride: int, dilation: int = 1) -> int:
    padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
    return padding


class BasicBlock(nn.Module):
    """Basic residual block for ResNet.

    This is the standard residual block used in ResNet-18 and ResNet-34.
    """

    expansion = 1
    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        cardinality: int = 1,
        base_width: int = 64,
        reduce_first: int = 1,
        dilation: int = 1,
        first_dilation: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.ReLU,
        norm_layer: Type[nn.Module] = nn.BatchNorm2d,
        attn_layer: Optional[Type[nn.Module]] = None,
        aa_layer: Optional[Type[nn.Module]] = None,
        drop_block: Optional[Type[nn.Module]] = None,
        drop_path: Optional[nn.Module] = None,
    ) -> None:
        """
        Args:
            inplanes: Input channel dimensionality.
            planes: Used to determine output channel dimensionalities.
            stride: Stride used in convolution layers.
            downsample: Optional downsample layer for residual path.
            cardinality: Number of convolution groups.
            base_width: Base width used to determine output channel dimensionality.
            reduce_first: Reduction factor for first convolution output width of residual blocks.
            dilation: Dilation rate for convolution layers.
            first_dilation: Dilation rate for first convolution layer.
            act_layer: Activation layer class.
            norm_layer: Normalization layer class.
            attn_layer: Attention layer class.
            aa_layer: Anti-aliasing layer class.
            drop_block: DropBlock layer class.
            drop_path: Optional DropPath layer instance.
        """
        super(BasicBlock, self).__init__()

        assert cardinality == 1, "BasicBlock only supports cardinality of 1"
        assert base_width == 64, "BasicBlock does not support changing base width"
        first_planes = planes // reduce_first
        outplanes = planes * self.expansion
        first_dilation = first_dilation or dilation
        use_aa = aa_layer is not None and (stride == 2 or first_dilation != dilation)

        self.conv1 = nn.Conv2d(
            inplanes,
            first_planes,
            kernel_size=3,
            stride=1 if use_aa else stride,
            padding=first_dilation,
            dilation=first_dilation,
            bias=False,
        )
        self.bn1 = norm_layer(first_planes)
        self.drop_block = drop_block() if drop_block is not None else nn.Identity()
        self.act1 = act_layer(inplace=True)
        self.aa = create_aa(
            aa_layer, channels=first_planes, stride=stride, enable=use_aa
        )

        self.conv2 = nn.Conv2d(
            first_planes,
            outplanes,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = norm_layer(outplanes)

        self.se = create_attn(attn_layer, outplanes)

        self.act2 = act_layer(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.drop_path = drop_path

    def zero_init_last(self) -> None:
        """Initialize the last batch norm layer weights to zero for better convergence."""
        if getattr(self.bn2, "weight", None) is not None:
            nn.init.zeros_(self.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.drop_block(x)
        x = self.act1(x)
        x = self.aa(x)

        x = self.conv2(x)
        x = self.bn2(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        x += shortcut
        x = self.act2(x)

        return x


class Bottleneck(nn.Module):
    """Bottleneck residual block for ResNet.

    This is the bottleneck block used in ResNet-50, ResNet-101, and ResNet-152.
    """

    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        cardinality: int = 1,
        base_width: int = 64,
        reduce_first: int = 1,
        dilation: int = 1,
        first_dilation: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.ReLU,
        norm_layer: Type[nn.Module] = nn.BatchNorm2d,
        attn_layer: Optional[Type[nn.Module]] = None,
        aa_layer: Optional[Type[nn.Module]] = None,
        drop_block: Optional[Type[nn.Module]] = None,
        drop_path: Optional[nn.Module] = None,
    ) -> None:
        """
        Args:
            inplanes: Input channel dimensionality.
            planes: Used to determine output channel dimensionalities.
            stride: Stride used in convolution layers.
            downsample: Optional downsample layer for residual path.
            cardinality: Number of convolution groups.
            base_width: Base width used to determine output channel dimensionality.
            reduce_first: Reduction factor for first convolution output width of residual blocks.
            dilation: Dilation rate for convolution layers.
            first_dilation: Dilation rate for first convolution layer.
            act_layer: Activation layer class.
            norm_layer: Normalization layer class.
            attn_layer: Attention layer class.
            aa_layer: Anti-aliasing layer class.
            drop_block: DropBlock layer class.
            drop_path: Optional DropPath layer instance.
        """
        super(Bottleneck, self).__init__()

        width = int(math.floor(planes * (base_width / 64)) * cardinality)
        first_planes = width // reduce_first
        outplanes = planes * self.expansion
        first_dilation = first_dilation or dilation
        use_aa = aa_layer is not None and (stride == 2 or first_dilation != dilation)

        self.conv1 = nn.Conv2d(inplanes, first_planes, kernel_size=1, bias=False)
        self.bn1 = norm_layer(first_planes)
        self.act1 = act_layer(inplace=True)

        self.conv2 = nn.Conv2d(
            first_planes,
            width,
            kernel_size=3,
            stride=1 if use_aa else stride,
            padding=first_dilation,
            dilation=first_dilation,
            groups=cardinality,
            bias=False,
        )
        self.bn2 = norm_layer(width)
        self.drop_block = drop_block() if drop_block is not None else nn.Identity()
        self.act2 = act_layer(inplace=True)
        self.aa = create_aa(aa_layer, channels=width, stride=stride, enable=use_aa)

        self.conv3 = nn.Conv2d(width, outplanes, kernel_size=1, bias=False)
        self.bn3 = norm_layer(outplanes)

        self.se = create_attn(attn_layer, outplanes)

        self.act3 = act_layer(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.drop_path = drop_path

    def zero_init_last(self) -> None:
        """Initialize the last batch norm layer weights to zero for better convergence."""
        if getattr(self.bn3, "weight", None) is not None:
            nn.init.zeros_(self.bn3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.drop_block(x)
        x = self.act2(x)
        x = self.aa(x)

        x = self.conv3(x)
        x = self.bn3(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        x += shortcut
        x = self.act3(x)

        return x


def downsample_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    dilation: int = 1,
    first_dilation: Optional[int] = None,
    norm_layer: Optional[Type[nn.Module]] = None,
) -> nn.Module:
    norm_layer = norm_layer or nn.BatchNorm2d
    kernel_size = 1 if stride == 1 and dilation == 1 else kernel_size
    first_dilation = (first_dilation or dilation) if kernel_size > 1 else 1
    p = get_padding(kernel_size, stride, first_dilation)
    return nn.Sequential(
        *[
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=p,
                dilation=first_dilation,
                bias=False,
            ),
            norm_layer(out_channels),
        ]
    )


def downsample_avg(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    dilation: int = 1,
    first_dilation: Optional[int] = None,
    norm_layer: Optional[Type[nn.Module]] = None,
) -> nn.Module:
    norm_layer = norm_layer or nn.BatchNorm2d
    avg_stride = stride if dilation == 1 else 1
    if stride == 1 and dilation == 1:
        pool = nn.Identity()
    else:
        avg_pool_fn = (
            AvgPool2dSame if avg_stride == 1 and dilation > 1 else nn.AvgPool2d
        )
        pool = avg_pool_fn(2, avg_stride, ceil_mode=True, count_include_pad=False)

    return nn.Sequential(
        *[
            pool,
            nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False),
            norm_layer(out_channels),
        ]
    )


def drop_blocks(drop_prob: float = 0.0) -> List[Optional[partial]]:
    """Create DropBlock layer instances for each stage.

    Args:
        drop_prob: Drop probability for DropBlock.

    Returns:
        List of DropBlock partial instances or None for each stage.
    """
    return [
        None,
        None,
        partial(DropBlock2d, drop_prob=drop_prob, block_size=5, gamma_scale=0.25)
        if drop_prob
        else None,
        partial(DropBlock2d, drop_prob=drop_prob, block_size=3, gamma_scale=1.00)
        if drop_prob
        else None,
    ]


def make_blocks(
    block_repeats: Tuple[int, ...],
    inplanes: int,
    block_fns: Tuple[Union[Type[BasicBlock], Type[Bottleneck]], ...],
    channels: Tuple[int, ...],
    reduce_first: int = 1,
    output_stride: int = 32,
    down_kernel_size: int = 1,
    avg_down: bool = False,
    drop_block_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    **kwargs,
) -> Tuple[List[Tuple[str, nn.Module]], List[Dict[str, Any]]]:
    """Create ResNet stages with specified block configurations.

    Args:
        block_fns: Block class to use for each stage.
        channels: Number of channels for each stage.
        block_repeats: Number of blocks to repeat for each stage.
        inplanes: Number of input channels.
        reduce_first: Reduction factor for first convolution in each stage.
        output_stride: Target output stride of network.
        down_kernel_size: Kernel size for downsample layers.
        avg_down: Use average pooling for downsample.
        drop_block_rate: DropBlock drop rate.
        drop_path_rate: Drop path rate for stochastic depth.
        **kwargs: Additional arguments passed to block constructors.

    Returns:
        Tuple of stage modules list and feature info list.
    """
    stages = nn.ModuleList()
    feature_info = []
    net_num_blocks = sum(block_repeats)
    net_block_idx = 0
    net_stride = 4
    dilation = prev_dilation = 1
    for stage_idx, (block_fn, planes, num_blocks, db) in enumerate(
        zip(block_fns, channels, block_repeats, drop_blocks(drop_block_rate))
    ):  
        if num_blocks == 0:
            continue
        stage_name = f"layer{stage_idx + 1}"  
        stride = 1 if stage_idx == 0 else 2
        if net_stride >= output_stride:
            dilation *= stride
            stride = 1
        else:
            net_stride *= stride

        downsample = None
        if stride != 1 or inplanes != planes * block_fn.expansion:
            down_kwargs = dict(
                in_channels=inplanes,
                out_channels=planes * block_fn.expansion,
                kernel_size=down_kernel_size,
                stride=stride,
                dilation=dilation,
                first_dilation=prev_dilation,
                norm_layer=kwargs.get("norm_layer"),
            )
            downsample = (
                downsample_avg(**down_kwargs)
                if avg_down
                else downsample_conv(**down_kwargs)
            )

        block_kwargs = dict(
            reduce_first=reduce_first, dilation=dilation, drop_block=db, **kwargs
        )
        blocks = []
        for block_idx in range(num_blocks):
            downsample = downsample if block_idx == 0 else None
            stride = stride if block_idx == 0 else 1
            block_dpr = (
                drop_path_rate * net_block_idx / max(net_num_blocks - 1, 1)
            )  # stochastic depth linear decay rule
            blocks.append(
                block_fn(
                    inplanes,
                    planes,
                    stride,
                    downsample,
                    first_dilation=prev_dilation,
                    drop_path=DropPath(block_dpr) if block_dpr > 0.0 else None,
                    **block_kwargs,
                )
            )
            prev_dilation = dilation
            inplanes = planes * block_fn.expansion
            net_block_idx += 1

        stages.append(nn.Sequential(*blocks))
        feature_info.append(
            dict(num_chs=inplanes, reduction=net_stride, module=stage_name)
        )

    return stages, feature_info


def create_pool(num_features, num_classes, pool_type='avg', use_conv=False):
    flatten_in_pool = not use_conv  # flatten when we use a Linear layer after pooling
    if not pool_type:
        assert num_classes == 0 or use_conv,\
            'Pooling can only be disabled if classifier is also removed or conv classifier is used'
        flatten_in_pool = False  # disable flattening if pooling is pass-through (no pooling)
    global_pool = SelectAdaptivePool2d(pool_type=pool_type, flatten=flatten_in_pool)
    num_pooled_features = num_features * global_pool.feat_mult()
    return global_pool, num_pooled_features


class ResNetStem(nn.Module):
    def __init__(self, stem_type, stem_width, in_chans, norm_layer, act_layer, no_stem_pool, replace_stem_pool, aa_layer):
        super().__init__() 
        deep_stem = "deep" in stem_type
        if deep_stem:
            inplanes = stem_width * 2
            stem_chs = (stem_width, stem_width)
            if "tiered" in stem_type:
                stem_chs = (3 * (stem_width // 4), stem_width)
            self.conv1 = nn.Sequential(
                *[
                    nn.Conv2d(
                        in_chans, stem_chs[0], 3, stride=2, padding=1, bias=False
                    ),
                    norm_layer(stem_chs[0]),
                    act_layer(inplace=True),
                    nn.Conv2d(
                        stem_chs[0], stem_chs[1], 3, stride=1, padding=1, bias=False
                    ),
                    norm_layer(stem_chs[1]),
                    act_layer(inplace=True),
                    nn.Conv2d(
                        stem_chs[1], inplanes, 3, stride=1, padding=1, bias=False
                    ),
                ]
            )
        elif stem_type == "shallow":
            inplanes = stem_width
            self.conv1 = nn.Conv2d(
                in_chans, inplanes, kernel_size=3, stride=1, padding=1, bias=False
            )
        else:
            inplanes = 64
            self.conv1 = nn.Conv2d(
                in_chans, inplanes, kernel_size=7, stride=2, padding=3, bias=False
            )
        self.bn1 = norm_layer(inplanes)
        self.act1 = act_layer(inplace=True)
        self.feature_info = [dict(num_chs=inplanes, reduction=2, module="act1")]

        # Stem pooling. The name 'maxpool' remains for weight compatibility.
        if no_stem_pool:
            self.maxpool = nn.Identity()
        elif replace_stem_pool:
            self.maxpool = nn.Sequential(
                *filter(
                    None,
                    [
                        nn.Conv2d(
                            inplanes,
                            inplanes,
                            3,
                            stride=1 if aa_layer else 2,
                            padding=1,
                            bias=False,
                        ),
                        create_aa(aa_layer, channels=inplanes, stride=2)
                        if aa_layer is not None
                        else None,
                        norm_layer(inplanes),
                        act_layer(inplace=True),
                    ],
                )
            )
        else:
            if aa_layer is not None:
                if issubclass(aa_layer, nn.AvgPool2d):
                    self.maxpool = aa_layer(2)
                else:
                    self.maxpool = nn.Sequential(
                        *[
                            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                            aa_layer(channels=inplanes, stride=2),
                        ]
                    )
            else:
                self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool(x)
        return x


class ResNetPoolDropout(nn.Module):
    def __init__(self, num_features, num_classes,  global_pool, drop_rate=0.0):
        super().__init__()        
        self.global_pool, self.num_pooled_features = create_pool(num_features, num_classes, pool_type=global_pool)
        self.drop_rate = drop_rate

    def forward(self, x):
        x = self.global_pool(x)                  
        if self.drop_rate:
            x = F.dropout(x, p=float(self.drop_rate), training=self.training)
        return x


class ResNetVmapPart(nn.Module):
    # ADDED code

    def __init__(self, parent_resnet, stem_kwargs, general_feat_bloks_kwargs, head_kwargs):
        super().__init__()
        self.baseline = parent_resnet.baseline   
        self.num_blocks_vmap = parent_resnet.num_blocks_vmap
        self.num_blocks_tot = parent_resnet.num_blocks_tot
        self.layers_vmap = parent_resnet.layers_vmap.copy()
        self.has_stem_vmap = self.num_blocks_vmap == self.num_blocks_tot
        self.has_pool_vmap = self.num_blocks_vmap > 1
        self.has_head_vmap = self.num_blocks_vmap > 0
        self.vmap_sum_grads = parent_resnet.vmap_sum_grads
        
        self.grad_scale_params = dict()
        if parent_resnet.grad_scale_params is not None: 
            self.grad_scale_params = parent_resnet.grad_scale_params.copy()
        self.optimizer_hyperparams = {}
        self.name_optimiser = None

        self.smooth_condition_Q1 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)  
        self.smooth_dgdg = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32), requires_grad=False)                
        
        if self.has_stem_vmap: 
            assert not parent_resnet.has_stem_std
            self.stem = ResNetStem(**stem_kwargs)
            parent_resnet.feature_info.extend(self.stem.feature_info.copy())        
            inplanes = self.stem.feature_info[0]["num_chs"]
        else:
            inplanes = parent_resnet.feature_info[-1]["num_chs"]
        self.stage_modules_vmap, stage_feature_info = make_blocks(
            self.layers_vmap,
            inplanes,
            **general_feat_bloks_kwargs,
        )
        parent_resnet.feature_info.extend(stage_feature_info)
                
        # Create Pool + Head  
        self.num_head_feat = head_kwargs['num_features']
        self.num_classes = head_kwargs['num_classes']
        if self.has_pool_vmap:
            self.pool_dp = ResNetPoolDropout(**head_kwargs)
            self.num_head_feat = self.pool_dp.num_pooled_features
        if self.has_head_vmap:
            self.head = nn.Linear(self.num_head_feat, self.num_classes) # name must be 'head'
        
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

    def forward(self, x):
        if self.has_stem_vmap:
            x = self.stem(x)
        for stage_module in self.stage_modules_vmap:
            x = stage_module(x)
        if self.has_pool_vmap:
            x = self.pool_dp(x)
        if self.has_head_vmap:
            x = self.head(x)
        return x


class ResNet(nn.Module):
    """ResNet / ResNeXt / SE-ResNeXt / SE-Net

    This class implements all variants of ResNet, ResNeXt, SE-ResNeXt, and SENet that
      * have > 1 stride in the 3x3 conv layer of bottleneck
      * have conv-bn-act ordering

    This ResNet impl supports a number of stem and downsample options based on the v1c, v1d, v1e, and v1s
    variants included in the MXNet Gluon ResNetV1b model. The C and D variants are also discussed in the
    'Bag of Tricks' paper: https://arxiv.org/pdf/1812.01187. The B variant is equivalent to torchvision default.

    ResNet variants (the same modifications can be used in SE/ResNeXt models as well):
      * normal, b - 7x7 stem, stem_width = 64, same as torchvision ResNet, NVIDIA ResNet 'v1.5', Gluon v1b
      * c - 3 layer deep 3x3 stem, stem_width = 32 (32, 32, 64)
      * d - 3 layer deep 3x3 stem, stem_width = 32 (32, 32, 64), average pool in downsample
      * e - 3 layer deep 3x3 stem, stem_width = 64 (64, 64, 128), average pool in downsample
      * s - 3 layer deep 3x3 stem, stem_width = 64 (64, 64, 128)
      * t - 3 layer deep 3x3 stem, stem width = 32 (24, 48, 64), average pool in downsample
      * tn - 3 layer deep 3x3 stem, stem width = 32 (24, 32, 64), average pool in downsample

    ResNeXt
      * normal - 7x7 stem, stem_width = 64, standard cardinality and base widths
      * same c,d, e, s variants as ResNet can be enabled

    SE-ResNeXt
      * normal - 7x7 stem, stem_width = 64
      * same c, d, e, s variants as ResNet can be enabled

    SENet-154 - 3 layer deep 3x3 stem (same as v1c-v1s), stem_width = 64, cardinality=64,
        reduction by 2 on width of first bottleneck convolution, 3x3 downsample convs after first block
    """

    def __init__(
        self,
        block: str,
        layers: Tuple[int, ...],
        num_classes: int = 1000,
        in_chans: int = 3,
        output_stride: int = 32,
        global_pool: str = "avg",
        cardinality: int = 1,
        base_width: int = 64,
        stem_width: int = 64,
        stem_type: str = "",
        no_stem_pool: bool = False,
        replace_stem_pool: bool = False,
        block_reduce_first: int = 1,
        down_kernel_size: int = 1,
        avg_down: bool = False,
        channels: Optional[Tuple[int, ...]] = (64, 128, 256, 512),
        act_layer: LayerType = nn.ReLU,
        norm_layer: LayerType = nn.BatchNorm2d,
        aa_layer: Optional[Type[nn.Module]] = None,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_block_rate: float = 0.0,
        zero_init_last: bool = True,
        grad_scale_params: Optional[dict]=None,
    ):
        """
        Args:
            block (nn.Module): class for the residual block. Options are "BasicBlock", "Bottleneck"
            layers (List[int]) : number of layers in each block
            num_classes (int): number of classification classes (default 1000)
            in_chans (int): number of input (color) channels. (default 3)
            output_stride (int): output stride of the network, 32, 16, or 8. (default 32)
            global_pool (str): Global pooling type. One of 'avg', 'max', 'avgmax', 'catavgmax' (default 'avg')
            cardinality (int): number of convolution groups for 3x3 conv in Bottleneck. (default 1)
            base_width (int): bottleneck channels factor. `planes * base_width / 64 * cardinality` (default 64)
            stem_width (int): number of channels in stem convolutions (default 64)
            stem_type (str): The type of stem (default ''):
                * '', default - a single 7x7 conv with a width of stem_width
                * 'deep' - three 3x3 convolution layers of widths stem_width, stem_width, stem_width * 2
                * 'deep_tiered' - three 3x3 conv layers of widths stem_width//4 * 3, stem_width, stem_width * 2
                * 'shallow' - one 3x3 conv with a width of stem_width ( ADDED )
            no_stem_pool: if true there is no pooling after stem ( ADDED )

            replace_stem_pool (bool): replace stem max-pooling layer with a 3x3 stride-2 convolution
            block_reduce_first (int): Reduction factor for first convolution output width of residual blocks,
                1 for all archs except senets, where 2 (default 1)
            down_kernel_size (int): kernel size of residual block downsample path,
                1x1 for most, 3x3 for senets (default: 1)
            avg_down (bool): use avg pooling for projection skip connection between stages/downsample (default False)
            act_layer (str, nn.Module): activation layer
            norm_layer (str, nn.Module): normalization layer
            aa_layer (nn.Module): anti-aliasing layer
            drop_rate (float): Dropout probability before classifier, for training (default 0.)
            drop_path_rate (float): Stochastic depth drop-path rate (default 0.)
            drop_block_rate (float): Drop block rate (default 0.)
            zero_init_last (bool): zero-init the last weight in residual path (usually last BN affine weight)
        """
        super(ResNet, self).__init__() 
        num_layers = sum(layers)
        self.baseline = grad_scale_params is None or grad_scale_params["num_blocks_approx"] == 0
        self.grad_scale_params = grad_scale_params
        self.num_blocks_vmap = grad_scale_params["num_blocks_approx"] if grad_scale_params is not None else 0
        
        self.vmap_sum_grads = False  
        if grad_scale_params is not None and grad_scale_params["sum_grads"] is not None:
            self.vmap_sum_grads = grad_scale_params["sum_grads"]
        self.num_blocks_tot = num_layers + 2 # including stem and head
        self.num_blocks_vmap = min(self.num_blocks_vmap, self.num_blocks_tot)
        self.num_blocks_std = max(0, self.num_blocks_tot - self.num_blocks_vmap)
        assert self.num_blocks_vmap + self.num_blocks_std == self.num_blocks_tot
        print(f"num_blocks_vmap={self.num_blocks_vmap}")
        print(f"num_blocks_standard={self.num_blocks_std}")
        print(f"num_blocks_tot={self.num_blocks_tot}")
        
        self.loss_fn = None

        if block.lower() == "basicblock":
            block = BasicBlock
        elif block.lower() == "bottleneck":
            block = Bottleneck
        else:
            raise NotImplementedError
        assert output_stride in (8, 16, 32)
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.grad_checkpointing = False 
        self.feature_info = []

        act_layer = get_act_layer(act_layer)
        # norm_layer = get_norm_layer(norm_layer)

        # Stem kwargs:
        stem_kwargs = dict(stem_type=stem_type, stem_width=stem_width, 
                           in_chans=in_chans, norm_layer=norm_layer, 
                           act_layer=act_layer, no_stem_pool=no_stem_pool, 
                           replace_stem_pool=replace_stem_pool, aa_layer=aa_layer)
        # Feature Blocks kwargs:
        # If number of blocks per stage are [A, B, C] and I want to have "N+1"-blocks (+1 for linear head) in vmap 
        # with C < N < A+B, then below it creates layer_vmap = [0, N-C, C] and layer_std = [A, B-(N-C), 0]
        self.layers_vmap = [0] * len(layers)
        n_blocks_vmap = self.num_blocks_vmap - 1  # exclude head
        pos = len(layers) - 1
        while n_blocks_vmap > 0 and pos >= 0:
            take = min(layers[pos], n_blocks_vmap)
            self.layers_vmap[pos] = take
            n_blocks_vmap -= take
            pos -= 1
        self.layers_std = [l - v for l, v in zip(layers, self.layers_vmap)]
            
        block_fns = to_ntuple(len(channels))(block)
        general_feat_bloks_kwargs = dict(
            block_fns=block_fns, channels=channels,
            cardinality=cardinality, base_width=base_width,
            output_stride=output_stride, reduce_first=block_reduce_first,
            avg_down=avg_down, down_kernel_size=down_kernel_size,
            act_layer=act_layer, norm_layer=norm_layer,
            aa_layer=aa_layer, drop_block_rate=drop_block_rate,
            drop_path_rate=drop_path_rate)
        
        # Head kwargs:        
        self.num_features = self.head_hidden_size = (channels[-1] * block_fns[-1].expansion)
        head_kwargs = dict(num_features=self.num_features, num_classes=self.num_classes, 
                           global_pool=global_pool, drop_rate=drop_rate)    

        # STD PART
        self.has_head_std = self.num_blocks_std == self.num_blocks_tot
        self.has_pool_std = self.num_blocks_std >= self.num_blocks_tot - 1
        self.has_stem_std = self.num_blocks_std > 0
        # Create Stem
        if self.has_stem_std:
            self.stem = ResNetStem(**stem_kwargs)
            self.feature_info.extend( self.stem.feature_info.copy() )
            inplanes = self.feature_info[0]["num_chs"]

            # Create Feature Blocks   
            self.stage_modules_std, stage_feature_info = make_blocks(
                self.layers_std,
                inplanes,
                **general_feat_bloks_kwargs,
            )
            self.feature_info.extend(stage_feature_info)

            # Create Head (Pooling and Classifier)     
            if self.has_pool_std:
                self.pool_dp = ResNetPoolDropout(**head_kwargs)
                self.num_head_feat = self.pool_dp.num_pooled_features
            if self.has_head_std:
                self.head = nn.Linear(self.num_head_feat, self.num_classes)    

        # VMAP PART
        self.vmap_part = ResNetVmapPart(self, stem_kwargs, general_feat_bloks_kwargs, head_kwargs) # KEEP NAME self.vmap_part
        self.feat = None
        self.per_feat_grads = None

        #initialize weights
        self.init_weights(zero_init_last=zero_init_last)


    @torch.jit.ignore
    def init_weights(self, zero_init_last: bool = True) -> None:
        """Initialize model weights.

        Args:
            zero_init_last: Zero-initialize the last BN in each residual branch.
        """
        for n, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if zero_init_last:
            for m in self.modules():
                if hasattr(m, "zero_init_last"):
                    m.zero_init_last()
    

    def register_optimizer_state(self, optimizer, name_optimizer):    
        # Is needed also here because when collecting_stats  is activated in 
        # some epochs this function is called     
        self.optimizer = optimizer
        self.name_optimiser = name_optimizer.lower()
        self.vmap_part.register_optimizer_state(optimizer, name_optimizer)


    def compute_layer_Q1_Q2_Gdg_dgdg(self, param, grad_per_sample):
        # Is needed also here because when collecting_stats  is activated in 
        # some epochs this function is called          
        return compute_layer_Q1_Q2_Gdg_dgdg(param, grad_per_sample, 
                                            self.vmap_sum_grads,
                                            self.name_optimiser, 
                                            self.vmap_part.optimizer_hyperparams,
                                            self.optimizer.state)
    
    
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


    def forward_std(self, x):
        # Standard backward pass
        if not self.has_stem_std:
            return x
        x = self.stem(x)
        for stage_module in self.stage_modules_std:
            x = stage_module(x)
        if self.has_pool_std:
            x = self.pool_dp(x)
        if self.has_head_std:
            x = self.head(x)  
        return x
    

    def forward(self, x, targets=None):
        out_std = self.forward_std(x)
        if self.baseline:
            # i.e. num_blocks_vmap == 0
            return out_std
        
        self.feat = out_std
        if targets is not None:
            # To get the vmap grads the forward should be done also by vmap+functional_call
            # So it needs to be done in this forward function
            logits, self.per_feat_grads = self.vmap_part.fwd_bwd_per_sample(self.feat, targets)
        else:
            logits = self.vmap_part(self.feat)
        return logits
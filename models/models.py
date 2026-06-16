
import torch.nn as nn
from models.resnet import ResNet
from models.vit_cifar import ViT
from functools import partial
from models.convnext import ConvNeXt

NumClassesDict = {
    "cifar10": 10,
    "cifar100": 100,
    "tiny-imagenet": 200,
    "imagenet-100": 100,
    "imagenet": 1000,
}

def create_model(optim_params, grad_scale_params=None):
    model_name = optim_params["model_name"]
    dataset = optim_params["dataset"]
    
    if "resnet" in model_name.lower() and dataset in ["cifar10", "cifar100"]:
        # Normal resnet has per stage number of channels (64, 128, 256, 512)
        # In the "Group Normalization" paper sets #groups=32 which means
        # channels per group are (2, 4, 8, 16). So for cifar10/100 we set
        # #groups=8 so that channels per group are (2, 4, 8).
        if  'gn' in model_name.lower():
            # First positional is num_groups, so norm_layer(channels) will set num_groups=8
            norm_layer = partial(nn.GroupNorm, 8)  
        else:
            check_GG = optim_params["epochs_check_GG"]
            assert check_GG is None or len(check_GG) == 0
            norm_layer = nn.BatchNorm2d
        n = int(model_name.split('-')[-1]) - 2
        assert n % 6 == 0
        n_blocks_stage = n // 6 # 3 stages and each block has 2 layers. 
        model = ResNet(
            block="BasicBlock",
            layers=(n_blocks_stage,)*3,
            num_classes=NumClassesDict[dataset],
            stem_width=16,
            norm_layer=norm_layer,
            stem_type="shallow",
            no_stem_pool=True, 
            channels=(16, 32, 64), # as in original ResNet for cifar10/100
            grad_scale_params=grad_scale_params,
        )
    elif "resnet" in model_name.lower() and "imagenet" in dataset.lower():
        if  'gn' in model_name.lower():
            norm_layer = partial(nn.GroupNorm, 32)
        else:
            check_GG = optim_params["epochs_check_GG"]
            assert check_GG is None or len(check_GG) == 0
            norm_layer = nn.BatchNorm2d
            
        n = int(model_name.split('-')[-1])
        if n == 50:
            layers = (3, 4, 6, 3)
            block = "Bottleneck"
        else:
            raise ValueError(f"ResNet depth {n} not implemented for ImageNet")
            
        model = ResNet(
            block=block,
            layers=layers,
            num_classes=NumClassesDict[dataset],
            stem_width=64,
            norm_layer=norm_layer,
            stem_type="deep",
            no_stem_pool=False, 
            channels=(64, 128, 256, 512), 
            grad_scale_params=grad_scale_params,
        )
    elif "vit" in model_name.lower() and dataset in ["cifar10", "cifar100"]:
        print("In original ViT mlp_hidden=4*hidden. Here it is set mlp_hidden=hidden")
        heads = 12
        hidden = 16*heads if "small" in model_name.lower() else 32*heads
        mlp_hidden = 16*heads if "small" in model_name.lower() else 32*heads
        model = ViT(
            num_classes=NumClassesDict[dataset],
            img_size=32,
            patch=8,
            dropout=0.0,
            num_layers=7,
            hidden=hidden,
            mlp_hidden=mlp_hidden,
            head=heads,
            is_cls_token=True,
            grad_scale_params=grad_scale_params,
        )
    elif "convnext" in model_name.lower():
        kwargs = {
            'num_classes': NumClassesDict[dataset],
            'grad_scale_params': grad_scale_params,
            }
        if "tiny" in model_name.lower():
            kwargs.update({
                "depths": [3, 3, 9, 3],
                "dims": [96, 192, 384, 768],
                "drop_path_rate": 0.1,
                "stem_drop_dim": 4, # stem output W/4 & H/4
            }) 
        else:
            raise NotImplementedError
        model = ConvNeXt(**kwargs)
    else:
        raise NotImplementedError     
   
    return model

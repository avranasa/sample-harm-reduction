
import torch
import random
import numpy as np
from collections import OrderedDict
import torch.distributed as dist
from helpers_distributed import get_distributed_info

def set_global_seed(seed: int = 0) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    #torch.use_deterministic_algorithms(True) #doesn't work with Fp16 (its exclusion may cause mismatches due to floating point errors)
    g = torch.Generator()
    g.manual_seed(seed)
    return g

def get_layer_execution_order(model, trainloader, device):
    """
    Determines the execution order of layers by running a dummy forward pass.
    Returns an OrderedDict where keys are module names and values are lists of parameter names.
    Order is strictly Forward: [Input Layer, ..., Output Layer].
    """
    execution_order = []
    hooks = []

    def hook(module, input, output, name):
        execution_order.append(name)

    # Register hooks on leaf modules that have parameters
    # AND the root module to capture top-level params like cls_token
    for name, module in model.named_modules():
        # Check if module has direct parameters (not just in children)
        has_direct_params = any(p.requires_grad for p in module.parameters(recurse=False))
        if has_direct_params:
            hooks.append(module.register_forward_hook(
                lambda m, i, o, n=name: hook(m, i, o, n)
            ))

    # Run a dummy forward pass
    model.eval()
    try:
        batch = next(iter(trainloader))
        
        # Handle different batch types
        if isinstance(batch, dict):
            x = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.no_grad():
                model(**x)
        elif isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
            with torch.no_grad():
                model(x)
        else:
            # for the classifcation datasets this is the case
            x = batch.to(device)
            with torch.no_grad():
                model(x)
    except Exception as e:
        print(f"Warning: Could not determine execution order via forward pass: {e}")
        print("Falling back to named_modules definition order (may be inaccurate).")
        # Fallback to named_modules order
        execution_order = [n for n, m in model.named_modules() 
                          if any(p.requires_grad for p in m.parameters(recurse=False))]
    finally:
        # Remove hooks
        for h in hooks:
            h.remove()
        model.train()

    # Remove duplicates while preserving order
    unique_order = list(OrderedDict.fromkeys(execution_order))
    
    # FIX: The Root module ('') hook triggers LAST (after forward completes).
    # But Root (for ViT-transformer) contains Input params (cls_token, pos_emb).
    # We must move '' to the FRONT to maintain Input -> Output order.
    if '' in unique_order:
        unique_order.remove('')
        unique_order.insert(0, '')

    # Build the result dictionary
    layer_grouped_names = OrderedDict()
    for module_name in unique_order:
        # Get parameter names for this module
        # Note: named_modules() includes the module itself with name '' for root
        if module_name == '':
            module = model
        else:
            module = dict(model.named_modules())[module_name]
            
        params = [f"{module_name}.{n}" if module_name else n 
                 for n, p in module.named_parameters(recurse=False) if p.requires_grad]
        
        if params:
            layer_grouped_names[module_name] = params
            
    return layer_grouped_names


def _resolve_amp_dtype(optim_params, device):
    amp_dtype_name = str(optim_params.get("amp_dtype", "auto")).lower()
    if amp_dtype_name == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if amp_dtype_name == "float16":
        return torch.float16, "float16"
    if amp_dtype_name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16, "bfloat16"
        return torch.float16, "float16"
    raise ValueError(f"Unsupported amp_dtype={amp_dtype_name}. Use auto|bfloat16|float16")



def create_run_cpkt_name(optim_params, world_size=1):
    # Names need to be deterministic because they are used for checkpointing
    dataset_name = optim_params["dataset"]
    if "cifar100" in dataset_name:
        dataset_run_name = "C100"
    elif "cifar10" in dataset_name:
        dataset_run_name = "C10"
    elif "tiny-imagenet" in dataset_name:
        dataset_run_name = "tINET"
    elif "imagenet-100" in dataset_name:
        dataset_run_name = "INET100"
    else:
        raise NotImplementedError
    run_name = dataset_run_name + "-"
    run_name += optim_params["model_name"]+f"-BS{optim_params['batch_size'] * world_size}"

    if optim_params['baseline']:
        run_name += f"-lr{optim_params['lr']}-BASE-Ep{optim_params['Epochs']}-{optim_params['optimizer']}"
    else: 
        blocks_approx = optim_params["num_blocks_approx"]
        run_name += f"-Nblocks{blocks_approx}"
        if optim_params["sum_grads"] is not None:
            run_name += "-SumG" if optim_params["sum_grads"] else "-AvgG"
        radius_bound=optim_params["radius_bound"]
        allow_neg_weights = optim_params["allow_neg_weights"]
        constraint_type=optim_params["constraint"].lower()
        if constraint_type in ["box", "both"]:            
            box_bound=optim_params["box_bound"]
            run_name += f"-Box[{-box_bound if allow_neg_weights else 0},{box_bound}]"  
        if constraint_type in ["radius", "both"]:
            run_name += f"-Radius{radius_bound}"
        if constraint_type == "radius" and not allow_neg_weights:
            run_name += "-w>=0"
        l2_reg = optim_params["l2_reg"]      
        if l2_reg > 0.0:
            run_name += f"-L2reg{l2_reg}"
        if optim_params["rank_approx_Q_adamw"] > 0 and optim_params["optimizer"].lower() == "adamw":
            run_name += f"-RankQ{optim_params['rank_approx_Q_adamw']}"
    run_name += f"-Seed{optim_params['seed']}"
    if optim_params["wandb_comment"] is not None:
        run_name += optim_params['wandb_comment']
            
    ckpt_run_name = run_name.replace("[", "_").replace("]", "_").replace("#", "N").replace(",", "_").replace(".", "_").replace("/", "_")
    ckpt_run_name += optim_params["group_wandb"]
    return run_name, ckpt_run_name



def norm_rng_state(state):
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().to(torch.uint8)
    return torch.tensor(state, dtype=torch.uint8)

def norm_cuda_rng_state_all(state_list):
    if state_list is None:
        return None
    return [
        s.detach().cpu().to(torch.uint8) if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8)
        for s in state_list
    ]



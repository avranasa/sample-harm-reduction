import torch
import os
import torch.distributed as dist

def get_distributed_info():
    distributed, rank, world_size, local_rank = False, 0, 1, 0 
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        distributed = True
    return distributed, rank, world_size, local_rank

def init_distributed_mode():
    distributed, _, _, local_rank = get_distributed_info()
    if distributed:   
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            n_devs = torch.cuda.device_count()
            if local_rank < 0 or local_rank >= n_devs:
                raise RuntimeError(
                    f"Invalid LOCAL_RANK={local_rank} for visible CUDA devices={n_devs}. "
                    "Check torchrun --nproc_per_node and CUDA_VISIBLE_DEVICES."
                )
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")
        dist.barrier()
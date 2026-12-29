"""Initialize PyTorch distributed training from the Slurm task environment."""
import os

import torch
import torch.distributed as dist


def init_from_slurm():
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(local_rank)

    # Use index zero when the task sees a single GPU.
    n_visible = torch.cuda.device_count()
    device_index = local_rank if local_rank < n_visible else 0
    torch.cuda.set_device(device_index)

    if world > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl", rank=rank, world_size=world,
            device_id=torch.device(f"cuda:{device_index}"),
        )
    return rank, world, local_rank, device_index


def barrier():
    if dist.is_initialized():
        dist.barrier()


def is_rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0

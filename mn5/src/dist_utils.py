"""Slurm ortam değişkenlerinden torch.distributed başlatma (saf srun deseni).

srun --ntasks-per-node=4 ile GPU başına bir süreç başlatılır; torchrun KULLANILMAZ.
MASTER_ADDR/MASTER_PORT sbatch şablonunda ihraç edilir.
"""
import os

import torch
import torch.distributed as dist


def init_from_slurm():
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))

    # DeepSpeed/torch bu değişkenleri env'de arar:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(local_rank)

    # Bazı kümelerde --gpus-per-task=1 görünürlüğü tek GPU'ya indirir; o durumda cihaz 0 kullanılır.
    n_visible = torch.cuda.device_count()
    device_index = local_rank if local_rank < n_visible else 0
    torch.cuda.set_device(device_index)

    if world > 1 and not dist.is_initialized():
        # device_id vermek hem barrier() uyarısını susturur hem NCCL'in doğru
        # cihaza erken bağlanmasını sağlar.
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

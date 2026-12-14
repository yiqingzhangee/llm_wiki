"""GPU placement and torchrun/DDP setup for all training entry points."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

_AMP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "none": None}


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("training is configured for CUDA but no GPU is visible (check CUDA_VISIBLE_DEVICES)")
        if name == "cuda" and "LOCAL_RANK" in os.environ:
            name = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        device = torch.device(name)
        torch.cuda.set_device(device)
        return device
    return torch.device(name)


def amp_dtype(name: str) -> torch.dtype | None:
    return _AMP[name]


def init_distributed() -> bool:
    """Initialise NCCL when launched by torchrun; no-op for single-process runs."""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return False
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return True


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0

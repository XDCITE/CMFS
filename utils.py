import os
import random

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed: int, rank: int = 0):
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ------------------------------ distributed ------------------------------ #
def init_distributed():
    """torchrun-style DDP. Returns (rank, world_size, local_rank)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def is_main(rank: int) -> bool:
    return rank == 0


def reduce_mean(x: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size > 1:
        x = x.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x /= world_size
    return x


def unwrap(model):
    return model.module if hasattr(model, "module") else model


# ------------------------------ EMA (optional) ------------------------------ #
@torch.no_grad()
def ema_update(ema_model, model, decay: float):
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


# ------------------------------ checkpoints ------------------------------ #
TRAINABLE_KEYS = ("unet", "token_head", "msib_align")


def save_checkpoint(path, model, optimizer, iteration, cfg_dict, ema=None):
    m = unwrap(model)
    state = {"iter": iteration, "config": cfg_dict, "optimizer": optimizer.state_dict()}
    for k in TRAINABLE_KEYS:
        mod = getattr(m, k, None)
        if mod is not None:
            state[k] = mod.state_dict()
    if ema is not None:
        state["ema_unet"] = ema.state_dict()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu", use_ema=False):
    state = torch.load(path, map_location=map_location)
    m = unwrap(model)
    for k in TRAINABLE_KEYS:
        mod = getattr(m, k, None)
        if mod is not None and k in state:
            mod.load_state_dict(state[k])
    if use_ema and "ema_unet" in state:
        m.unet.load_state_dict(state["ema_unet"])
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return state.get("iter", 0)

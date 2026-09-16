# TCL — Copyright (c) 2023 Kakao Brain. All Rights Reserved.
# Supplied from the experiment server; comments condensed, function behavior retained.
import os
import sys
import torch
import torch.distributed as dist
import torch.distributed.nn


def dist_info() -> str:
    keys = ["NODE_RANK", "GROUP_RANK", "LOCAL_RANK", "RANK", "GLOBAL_RANK",
            "MASTER_ADDR", "MASTER_PORT", "ROLE_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE",
            "ROLE_WORLD_SIZE", "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
            "TORCHELASTIC_RUN_ID"]
    rs = []
    for key in keys:
        r = os.getenv(key)
        if r:
            rs.append(f"{key} = {r}")
    return " | ".join(rs)


def dprint(s: str, printf=print):
    rank = get_node_rank()
    local_rank = os.getenv("LOCAL_RANK")
    kwargs = {}
    if printf == print:
        kwargs["flush"] = True
    printf(f"[NODE RANK {rank}, LOCAL RANK {local_rank}] " + s, **kwargs)


def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


def get_node_rank():
    rank = os.getenv("NODE_RANK") or os.getenv("GROUP_RANK")
    if rank:
        rank = int(rank)
    return rank


def is_master():
    return get_node_rank() in [None, 0]


def is_rank_zero():
    return get_local_rank() == 0


def is_global_zero():
    return get_node_rank() in [None, 0] and get_local_rank() == 0


class ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.contiguous()


def gather_cat(x: torch.Tensor, grad=False, contiguous_grad=False) -> torch.Tensor:
    if not grad:
        gathers = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(gathers, x)
    else:
        gathers = torch.distributed.nn.all_gather(x)
    if x.ndim == 0:
        gathers = torch.stack(gathers)
    else:
        gathers = torch.cat(gathers)
    if contiguous_grad:
        gathers = ContiguousGrad.apply(gathers)
    return gathers


def reduce(x: torch.Tensor, reduce_op="mean") -> torch.Tensor:
    assert reduce_op in ["sum", "mean"]
    dist.all_reduce(x)
    if reduce_op == "mean":
        x /= dist.get_world_size()
    return x

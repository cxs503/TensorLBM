"""Experimental first-order mixed precision VJP for constant left GEMMs."""

import os

import torch
from torch.autograd.function import once_differentiable


class _MixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x, mode):
        ctx.save_for_backward(a)
        ctx.mode = mode
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        with torch.autocast(device_type=g.device.type, enabled=False):
            if ctx.mode == "float32":
                dx = torch.mm(a.T.float(), g.float())
            elif ctx.mode == "bfloat16":
                # CUDA GEMM with FP32 output/accumulation; unsupported backends fail.
                dx = torch.mm(a.T.bfloat16(), g.bfloat16(), out_dtype=torch.float32)
            else:
                raise ValueError(ctx.mode)
        return None, dx.to(torch.float64), None


def mixed_mm(a, x, mode="float64"):
    """FP64 forward, approximate first-order VJP; no trainable left matrix."""
    if mode == "float64":
        return torch.mm(a, x)
    backend = os.environ.get("TENSORLBM_VJP_BACKEND", "local")
    if backend == "tensorphysics":
        from tensorphysics.mixed_vjp import mixed_mm as shared_mm

        return shared_mm(a, x, mode)
    if backend != "local":
        raise ValueError("unknown TENSORLBM_VJP_BACKEND")
    if mode not in ("float32", "bfloat16"):
        raise ValueError(mode)
    if a.requires_grad or a.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("mixed VJP requires constant FP64 matrix and FP64 state")
    if mode == "bfloat16" and (x.device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 mode requires supported CUDA hardware")
    return _MixedMM.apply(a, x, mode)

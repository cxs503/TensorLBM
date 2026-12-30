"""Mixed-precision VJP for constant left GEMMs.

The FP64 forward is paired with an FP32 or BF16 first-order state VJP.  The FP32
backward is written with differentiable cast and matrix-product operations, so
``create_graph=True`` preserves the graph and a double backward differentiates
the approximate VJP instead of silently returning a missing Hessian.  The BF16
VJP quantizes its upstream gradient and has no trustworthy second derivative;
double backward through that mode raises explicitly.
"""

import os

import torch
import torch.nn.functional as F

try:
    torch.is_autocast_enabled("cpu")
except TypeError:  # PyTorch 2.0-2.3 expose device-specific CPU/CUDA queries.
    _AUTOCAST_DEVICE_API = False
else:
    _AUTOCAST_DEVICE_API = True


def _autocast_enabled(device_type: str) -> bool:
    if _AUTOCAST_DEVICE_API:
        return torch.is_autocast_enabled(device_type)
    if device_type == "cpu":
        return torch.is_autocast_cpu_enabled()
    return torch.is_autocast_enabled()


def bf16_mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """BF16 matrix product with an FP32 result container across torch builds.

    Newer builds expose ``torch.mm(..., out_dtype=torch.float32)``.  Older CPU
    builds do not, so the already-quantized BF16 operands are promoted exactly
    to FP32 before the same product is evaluated.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("bf16_mm_fp32 requires two bfloat16 matrices")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("bf16_mm_fp32 requires two bfloat16 matrices")
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except NotImplementedError:
        # Some builds expose the keyword but do not register an out_dtype
        # kernel.  Promoting the already-quantized operands is exact.
        return torch.mm(a.float(), b.float())
    except TypeError as exc:
        if "out_dtype" not in str(exc):
            raise
        return torch.mm(a.float(), b.float())


def _mixed_vjp(a_t: torch.Tensor, g: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "float32":
        if a_t.device.type == "cpu" and a_t.shape[1] <= 4:
            # ``linear`` computes the same short dot products as ``mm`` but
            # with a layout that is faster for the tall/skinny collision VJPs.
            return F.linear(g.float().transpose(0, 1), a_t).transpose(0, 1)
        return torch.mm(a_t, g.float())
    if mode == "bfloat16":
        return bf16_mm_fp32(a_t, g.bfloat16())
    raise ValueError(mode)


class _MixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x, mode):
        ctx.mode = mode
        if ctx.needs_input_grad[1]:
            # Convert the constant left matrix once, in the forward graph, and
            # save the low-precision transpose for the VJP.  This moves the
            # cast/transpose out of the backward hot path; forward-only calls
            # pay no conversion.
            a_t = a.T.float() if mode == "float32" else a.T.bfloat16()
            # Keep the original tensor as well so saved-tensor version checks
            # still reject mutation of the constant matrix before backward.
            ctx.save_for_backward(a, a_t)
        if _autocast_enabled(x.device.type):
            with torch.autocast(device_type=x.device.type, enabled=False):
                return torch.mm(a, x)
        return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled() and ctx.mode == "bfloat16":
            raise RuntimeError("BF16 mixed VJP does not support double backward")
        (_a, a_t) = ctx.saved_tensors
        if _autocast_enabled(g.device.type):
            with torch.autocast(device_type=g.device.type, enabled=False):
                dx = _mixed_vjp(a_t, g, ctx.mode)
        else:
            dx = _mixed_vjp(a_t, g, ctx.mode)
        # Autograd casts the FP32/BF16 VJP result back to the FP64 input dtype.
        return None, dx, None


def mixed_mm(a, x, mode="float64"):
    """FP64 forward with an approximate state VJP; no trainable left matrix.

    The local FP32 mode supports double backward and differentiates the
    approximate VJP.  The local BF16 mode is first-order only and raises on
    double backward; an external shared backend retains its own contract.
    """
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
    if mode == "bfloat16":
        if x.device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 mode requires supported CUDA hardware")
        elif os.environ.get("TENSORLBM_BF16_CPU", "0") != "1":
            # The local BF16 VJP is device-agnostic by construction (BF16
            # quantization plus FP32 accumulation via ``bf16_mm_fp32``); CPU
            # use is an explicit opt-in so the default contract stays
            # CUDA-only and the public error is unchanged.
            raise RuntimeError("BF16 mode requires supported CUDA hardware")
    return _MixedMM.apply(a, x, mode)

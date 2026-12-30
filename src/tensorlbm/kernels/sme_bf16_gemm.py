"""Opt-in SME BF16 GEMM with FP32 accumulation and a torch fallback.

Inputs must be CPU bf16 matrices.  Native results are FP32; callers that want
torch-bf16 Linear semantics cast the result back to bf16 after adding any bias
in FP32.  The native path is disabled unless ``TENSORLBM_SME_BF16_GEMM=1``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from . import sme_build

__all__ = [
    "SOURCE",
    "available",
    "build",
    "build_attempts",
    "build_info",
    "feature_status",
    "last_error",
    "library",
    "portable_bf16_mm",
    "reset",
    "sme_bf16_mm",
    "try_sme_bf16_mm",
    "try_sme_bf16_mm_out",
]

_HERE = Path(__file__).resolve().parent
SOURCE = _HERE / "sme_bf16_gemm.c"
_ENV = "TENSORLBM_SME_BF16_GEMM"
_THREADS_ENV = "TENSORLBM_SME_BF16_THREADS"
_CACHE_ENV = "TENSORLBM_SME_BF16_CACHE_DIR"
_DEFAULT_CACHE = "/tmp/tensorlbm_sme_bf16_gemm"

_lib: ctypes.CDLL | None = None
_error: str | None = None
_tried = False
_attempts: list[str] = []


def _enabled() -> bool:
    return sme_build.enabled(_ENV)


def _cache_dir() -> Path:
    return sme_build.cache_dir(_CACHE_ENV, _DEFAULT_CACHE)


def feature_status() -> dict[str, object]:
    return sme_build.feature_status(require_bf16=True)


def build(*, force: bool = False) -> Path:
    return sme_build.build_shared(
        SOURCE,
        target_prefix="libsme_bf16_gemm",
        cache=_cache_dir(),
        force=force,
        attempts=_attempts,
    )


def build_attempts() -> list[str]:
    return list(_attempts)


def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.sme_bf16_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    lib.sme_bf16_gemm.restype = ctypes.c_int
    lib.sme_bf16_vector_lanes.argtypes = []
    lib.sme_bf16_vector_lanes.restype = ctypes.c_int
    lib.sme_bf16_gemm_info.argtypes = []
    lib.sme_bf16_gemm_info.restype = ctypes.c_int
    return lib


def library() -> ctypes.CDLL | None:
    """Build/load the kernel on first use; ``None`` selects the torch path."""
    global _lib, _error, _tried
    if not _enabled():
        _error = "disabled by " + _ENV
        return None
    if _tried:
        return _lib
    status = feature_status()
    if not status["available"]:
        _error = "SME/SVE/BF16 runtime features unavailable: " + ", ".join(status["reasons"])
        _lib = None
        _tried = True
        return None
    try:
        _lib = _load(build())
        if int(_lib.sme_bf16_vector_lanes()) != 16:
            raise RuntimeError("SME BF16 fast path requires a 512-bit SVE vector length")
        _error = None
    except Exception as exc:  # noqa: BLE001 - native failure must fall back
        _lib = None
        _error = str(exc)
    _tried = True
    return _lib


def last_error() -> str | None:
    return _error


def available() -> bool:
    return library() is not None


def build_info() -> dict[str, object]:
    lib = library()
    return {
        "enabled": _enabled(),
        "available": lib is not None,
        "vector_lanes": int(lib.sme_bf16_vector_lanes()) if lib is not None else None,
        "native_info": int(lib.sme_bf16_gemm_info()) if lib is not None else None,
        "form": "unpacked_b16b16_fp32_accumulate",
        "tile": 16,
        "features": feature_status(),
        "error": _error,
    }


def _valid_bf16_matrix(value: torch.Tensor) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.dtype == torch.bfloat16
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.ndim == 2
    )


def _threads(threads: int | None) -> int:
    if threads is not None:
        return int(threads)
    try:
        return int(os.environ.get(_THREADS_ENV, "0") or 0)
    except ValueError:
        return 0


def try_sme_bf16_mm(
    A: torch.Tensor, X: torch.Tensor, *, threads: int | None = None
) -> torch.Tensor | None:
    """Return an FP32 SME product, or ``None`` when the fast path cannot run."""
    if not _valid_bf16_matrix(A) or not _valid_bf16_matrix(X):
        return None
    M, K = A.shape
    K2, N = X.shape
    if K != K2 or M < 1 or K < 1 or N < 1:
        return None
    lib = library()
    if lib is None:
        return None
    A = A.contiguous()
    X = X.contiguous()
    out = torch.empty((M, N), dtype=torch.float32, device="cpu")
    rc = lib.sme_bf16_gemm(A.data_ptr(), X.data_ptr(), out.data_ptr(), M, K, N, _threads(threads))
    return out if rc == 0 else None


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively reject dtype views and shifted views of one storage."""

    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def try_sme_bf16_mm_out(
    A: torch.Tensor,
    X: torch.Tensor,
    out: torch.Tensor,
    *,
    threads: int | None = None,
) -> bool:
    """Write ``out = A @ X`` with SME; return ``False`` when unsupported."""
    if not isinstance(out, torch.Tensor):
        return False
    if not _valid_bf16_matrix(A) or not _valid_bf16_matrix(X):
        return False
    M, K = A.shape
    K2, N = X.shape
    if (
        K != K2
        or M < 1
        or K < 1
        or N < 1
        or out.shape != (M, N)
        or out.dtype != torch.float32
        or out.device.type != "cpu"
        or out.layout != torch.strided
        or not out.is_contiguous()
        or _shares_storage(A, out)
        or _shares_storage(X, out)
    ):
        return False
    lib = library()
    if lib is None:
        return False
    A = A.contiguous()
    X = X.contiguous()
    return (
        lib.sme_bf16_gemm(A.data_ptr(), X.data_ptr(), out.data_ptr(), M, K, N, _threads(threads))
        == 0
    )


def _require_bf16_pair(A: torch.Tensor, X: torch.Tensor) -> None:
    if not _valid_bf16_matrix(A) or not _valid_bf16_matrix(X):
        raise TypeError("SME BF16 GEMM requires two CPU bf16 matrices")


def portable_bf16_mm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Portable bf16 product with an FP32 result container."""
    _require_bf16_pair(A, X)
    return torch.matmul(A, X).to(torch.float32)


class _SmeBf16MM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, X):
        out = try_sme_bf16_mm(A, X)
        ctx.save_for_backward(A, X)
        return portable_bf16_mm(A, X) if out is None else out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        A, X = ctx.saved_tensors
        grad_bf16 = grad.to(torch.bfloat16)
        dA = try_sme_bf16_mm(grad_bf16, X.t())
        dX = try_sme_bf16_mm(A.t(), grad_bf16)
        if dA is None:
            dA = torch.matmul(grad_bf16, X.t())
        if dX is None:
            dX = torch.matmul(A.t(), grad_bf16)
        return dA.to(torch.bfloat16), dX.to(torch.bfloat16)


def sme_bf16_mm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """SME when enabled and available, otherwise the portable bf16 product."""
    _require_bf16_pair(A, X)
    if (A.requires_grad or X.requires_grad) and _valid_bf16_matrix(A) and _valid_bf16_matrix(X):
        return _SmeBf16MM.apply(A, X)
    out = try_sme_bf16_mm(A, X)
    return portable_bf16_mm(A, X) if out is None else out


def reset() -> None:
    """Reset process-local loader state (used by fallback and toggle tests)."""
    global _lib, _error, _tried
    _lib = None
    _error = None
    _tried = False
    _attempts.clear()

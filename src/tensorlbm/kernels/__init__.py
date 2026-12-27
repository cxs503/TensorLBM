"""On-demand native kernels of :mod:`tensorlbm`.

Every kernel here is optional: the loader compiles its C source on first use and
callers fall back to the pure-torch path when no compiler is available.
"""

from .small_k_gemm import (
    MAX_K,
    MAX_R,
    SOURCE,
    build,
    build_attempts,
    last_error,
    library,
    small_k_mm,
    small_k_mm_autograd,
    small_k_mm_mixed,
    small_k_mm_out,
)

__all__ = [
    "MAX_K",
    "MAX_R",
    "SOURCE",
    "build",
    "build_attempts",
    "last_error",
    "library",
    "small_k_mm",
    "small_k_mm_autograd",
    "small_k_mm_mixed",
    "small_k_mm_out",
]

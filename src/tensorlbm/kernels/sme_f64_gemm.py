"""Runtime-dispatched SME FP64 GEMM with a portable fallback.

The native source is compiled on demand and cached under ``/tmp``.  No ACLE
intrinsics are required: the kernel uses SME streaming-mode inline assembly.
The dispatch is opt-in through ``TENSORLBM_SME_F64_GEMM=1``; the default is the
portable path.  ``TENSORLBM_SME_F64_THREADS`` can override the OpenMP thread
count (zero uses the OpenMP default).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

__all__ = [
    "SOURCE",
    "available",
    "build",
    "build_attempts",
    "build_info",
    "feature_status",
    "last_error",
    "library",
    "portable_f64_mm",
    "reset",
    "sme_f64_mm",
    "try_sme_f64_mm",
    "try_sme_f64_mm_out",
]

_HERE = Path(__file__).resolve().parent
SOURCE = _HERE / "sme_f64_gemm.c"
_MANDATORY = ("-shared", "-fPIC", "-fopenmp")
_DEFAULT_FLAGS = ("-O3",)
_ARCH_FLAGS = ("-march=native", "-mcpu=native", "")
_AT_HWCAP = 16
_AT_HWCAP2 = 26
_HWCAP_SVE = 1 << 22
_HWCAP2_SME = 1 << 23

_lib: ctypes.CDLL | None = None
_error: str | None = None
_tried = False
_attempts: list[str] = []


def _enabled() -> bool:
    return os.environ.get("TENSORLBM_SME_F64_GEMM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _compiler() -> str | None:
    cc = os.environ.get("CC")
    if cc:
        return cc
    for name in ("gcc", "cc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _flag_sets() -> list[list[str]]:
    user = os.environ.get("CFLAGS")
    if user is not None and user.strip():
        base = user.split()
        arch = ("",) if any(tok.startswith(("-march", "-mcpu")) for tok in base) else _ARCH_FLAGS
    else:
        base = list(_DEFAULT_FLAGS)
        arch = _ARCH_FLAGS
    tail = [tok for tok in _MANDATORY if tok not in base]
    return [base + ([flag] if flag else []) + tail for flag in arch]


def _cache_dir() -> Path:
    return Path(os.environ.get("TENSORLBM_SME_F64_CACHE_DIR", "/tmp/tensorlbm_sme_f64_gemm"))


def _cpuinfo_features() -> set[str]:
    features: set[str] = set()
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return features
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() in ("features", "flags"):
            features.update(value.lower().split())
    return features


def _auxv_features() -> tuple[bool, bool, str | None]:
    getauxval = getattr(os, "getauxval", None)
    if getauxval is None:
        try:
            libc = ctypes.CDLL(None)
            getauxval = libc.getauxval
            getauxval.argtypes = [ctypes.c_ulong]
            getauxval.restype = ctypes.c_ulong
        except (AttributeError, OSError) as exc:
            return False, False, "getauxval unavailable: " + type(exc).__name__
    try:
        hwcap = int(getauxval(_AT_HWCAP))
        hwcap2 = int(getauxval(_AT_HWCAP2))
    except (OSError, ValueError) as exc:
        return False, False, type(exc).__name__
    return bool(hwcap & _HWCAP_SVE), bool(hwcap2 & _HWCAP2_SME), None


def feature_status() -> dict[str, object]:
    """Return the raw feature evidence and the dispatch decision."""
    machine = platform.machine().lower()
    cpuinfo = _cpuinfo_features()
    auxv_sve, auxv_sme, auxv_error = _auxv_features()
    reasons: list[str] = []
    if machine not in ("aarch64", "arm64"):
        reasons.append("not arm64")
    if "sve" not in cpuinfo:
        reasons.append("SVE absent from /proc/cpuinfo")
    if "sme" not in cpuinfo:
        reasons.append("SME absent from /proc/cpuinfo")
    if not auxv_sve:
        reasons.append("SVE absent from getauxval")
    if not auxv_sme:
        reasons.append("SME absent from getauxval")
    return {
        "machine": machine,
        "cpuinfo_sve": "sve" in cpuinfo,
        "cpuinfo_sme": "sme" in cpuinfo,
        "auxv_sve": auxv_sve,
        "auxv_sme": auxv_sme,
        "auxv_error": auxv_error,
        "available": not reasons,
        "reasons": reasons,
    }


def build_attempts() -> list[str]:
    return list(_attempts)


def build(*, force: bool = False) -> Path:
    """Compile the hash-cached shared library; raise with diagnostics on failure."""
    if not SOURCE.exists():  # pragma: no cover - packaging error
        raise RuntimeError(f"kernel source missing: {SOURCE}")
    cc = _compiler()
    if cc is None:
        raise RuntimeError("no C compiler found")
    source = SOURCE.read_bytes()
    _attempts.clear()
    for flags in _flag_sets():
        digest = hashlib.sha256(source + ("\0".join([cc, *flags])).encode()).hexdigest()[:16]
        out_dir = _cache_dir()
        target = out_dir / f"libsme_f64_gemm_{digest}.so"
        sidecar = target.with_suffix(".flags")
        if target.exists() and sidecar.exists() and not force:
            return target
        out_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".sme_f64_gemm_", suffix=".so", dir=str(out_dir))
        os.close(fd)
        cmd = [cc, *flags, str(SOURCE), "-o", tmp_name]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:  # pragma: no cover - environment dependent
            os.unlink(tmp_name)
            raise RuntimeError(f"cannot run the compiler: {type(exc).__name__}") from exc
        if proc.returncode != 0:
            os.unlink(tmp_name)
            _attempts.append(" ".join(cmd) + "\n" + proc.stderr[-2000:])
            continue
        fd, flags_name = tempfile.mkstemp(
            prefix=".sme_f64_gemm_", suffix=".flags", dir=str(out_dir)
        )
        with os.fdopen(fd, "w") as handle:
            handle.write(" ".join(flags) + "\n")
        os.replace(flags_name, sidecar)
        os.replace(tmp_name, target)
        return target
    raise RuntimeError("SME FP64 GEMM build failed:\n" + "\n".join(_attempts))


def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.sme_f64_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
    ]
    lib.sme_f64_gemm.restype = ctypes.c_int
    lib.sme_f64_vector_lanes.argtypes = []
    lib.sme_f64_vector_lanes.restype = ctypes.c_int
    lib.sme_f64_gemm_info.argtypes = []
    lib.sme_f64_gemm_info.restype = ctypes.c_int
    return lib


def library() -> ctypes.CDLL | None:
    """Build/load the kernel on first use; ``None`` means use the portable path."""
    global _lib, _error, _tried
    if not _enabled():
        _error = "disabled by TENSORLBM_SME_F64_GEMM"
        return None
    if _tried:
        return _lib
    status = feature_status()
    if not status["available"]:
        _error = "SME/SVE runtime features unavailable: " + ", ".join(status["reasons"])
        _lib = None
        _tried = True
        return None
    try:
        _lib = _load(build())
        if int(_lib.sme_f64_vector_lanes()) != 8:
            raise RuntimeError("SME FP64 fast path requires a 512-bit SVE vector length")
        _error = None
    except Exception as exc:  # noqa: BLE001 - any native problem means fall back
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
        "vector_lanes": int(lib.sme_f64_vector_lanes()) if lib is not None else None,
        "native_info": int(lib.sme_f64_gemm_info()) if lib is not None else None,
        "features": feature_status(),
        "error": _error,
    }


def _valid_f64_matrix(value: torch.Tensor) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.dtype == torch.float64
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.ndim == 2
    )


def try_sme_f64_mm(
    A: torch.Tensor, X: torch.Tensor, *, threads: int | None = None
) -> torch.Tensor | None:
    """Return the SME result, or ``None`` when the call cannot use the fast path."""
    if not _valid_f64_matrix(A) or not _valid_f64_matrix(X):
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
    out = torch.empty((M, N), dtype=torch.float64, device="cpu")
    if threads is None:
        threads = int(os.environ.get("TENSORLBM_SME_F64_THREADS", "0") or 0)
    rc = lib.sme_f64_gemm(A.data_ptr(), X.data_ptr(), out.data_ptr(), M, K, N, int(threads))
    return out if rc == 0 else None


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively reject dtype views and shifted views of one storage."""

    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def try_sme_f64_mm_out(
    A: torch.Tensor,
    X: torch.Tensor,
    out: torch.Tensor,
    *,
    threads: int | None = None,
) -> bool:
    """Write ``out = A @ X`` with SME; return ``False`` when unsupported."""
    if not isinstance(out, torch.Tensor):
        return False
    if not _valid_f64_matrix(A) or not _valid_f64_matrix(X):
        return False
    M, K = A.shape
    K2, N = X.shape
    if (
        K != K2
        or M < 1
        or K < 1
        or N < 1
        or out.shape != (M, N)
        or out.dtype != torch.float64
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
    if threads is None:
        threads = int(os.environ.get("TENSORLBM_SME_F64_THREADS", "0") or 0)
    return lib.sme_f64_gemm(A.data_ptr(), X.data_ptr(), out.data_ptr(), M, K, N, int(threads)) == 0


def portable_f64_mm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Portable FP64 product: the small-K kernel when eligible, otherwise torch."""
    if not _valid_f64_matrix(A) or not _valid_f64_matrix(X):
        return torch.matmul(A, X)
    from .small_k_gemm import small_k_mm

    out = small_k_mm(A, X)
    return torch.matmul(A, X) if out is None else out


class _SmeF64MM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, X):
        out = try_sme_f64_mm(A, X)
        ctx.save_for_backward(A, X)
        return torch.matmul(A, X) if out is None else out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        A, X = ctx.saved_tensors
        return grad @ X.t(), A.t() @ grad


def sme_f64_mm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """SME when enabled and available, otherwise ``torch.matmul``.

    The small-K kernel is an independent opt-in backend.  Selecting it as an
    implicit SME fallback makes the forward result depend on ``requires_grad``
    and confounds SME A/B measurements, so the unavailable path stays on the
    same portable product used by the autograd fallback.
    """
    if (A.requires_grad or X.requires_grad) and _valid_f64_matrix(A) and _valid_f64_matrix(X):
        return _SmeF64MM.apply(A, X)
    out = try_sme_f64_mm(A, X)
    return torch.matmul(A, X) if out is None else out


def reset() -> None:
    """Reset process-local loader state (used by fallback tests)."""
    global _lib, _error, _tried
    _lib = None
    _error = None
    _tried = False
    _attempts.clear()

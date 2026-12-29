"""On-demand build and ctypes loader for :file:`small_k_gemm.c`.

``small_k_mm(A, X)`` computes ``A @ X`` for ``(R x K) @ (K x N)`` with ``K, R <= 32`` on the CPU
with the OpenMP kernel, or returns ``None`` when it cannot serve the call (unsupported shape,
dtype or device, no compiler, build failure) so that the caller falls back to ``torch.matmul``.

Environment:

``CC``
    compiler to use (default: ``gcc``, then ``cc``, then ``clang``);
``CFLAGS``
    replaces the default ``-O3 -fopenmp`` (the architecture flag is still appended unless
    ``CFLAGS`` already selects one);
``TENSORLBM_KERNEL_CACHE_DIR``
    directory of the compiled libraries (default ``~/.cache/tensorlbm/kernels``); the file name
    is keyed by a hash of the source, the flags and the compiler, so an edit or a flag change
    rebuilds and concurrent processes never share a half-written file;
``TENSORLBM_SMALL_K_GEMM=0``
    disables the kernel entirely (every call returns ``None``);
``TENSORLBM_SMALL_K_NT_VARIANT``
    selects the assembly spelling of the non-temporal store (1-5) and skips the probe for it;
``TENSORLBM_ALLOW_EXPERIMENTAL_SME=1``
    allows building the experimental SME path (``-DSKGEMM_SME``), which is off by default;
``TENSORLBM_SMALL_K_THREADS``
    thread count handed to the kernel (default: the OpenMP default).

The architecture flags are tried in the order ``-march=native``, ``-mcpu=native``, none.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ..mixed_ad import bf16_mm_fp32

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

_HERE = Path(__file__).resolve().parent
SOURCE = _HERE / "small_k_gemm.c"
MAX_K = 32
MAX_R = 32

_MANDATORY = ("-shared", "-fPIC")
_DEFAULT_FLAGS = ("-O3", "-fopenmp")
_ARCH_FLAGS = ("-march=native", "-mcpu=native", "")
_DTYPES = {torch.float32: "f32", torch.float64: "f64"}

_lib: ctypes.CDLL | None = None
_error: str | None = None
_tried = False


def _enabled() -> bool:
    return os.environ.get("TENSORLBM_SMALL_K_GEMM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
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
        arch: tuple[str, ...] = ("",)
        if any(tok.startswith(("-march", "-mcpu")) for tok in base):
            arch = ("",)
        else:
            arch = _ARCH_FLAGS
    else:
        base = list(_DEFAULT_FLAGS)
        arch = _ARCH_FLAGS
    tail = [tok for tok in _MANDATORY if tok not in base]
    return [base + ([a] if a else []) + tail for a in arch]


def _cache_dir() -> Path:
    env = os.environ.get("TENSORLBM_KERNEL_CACHE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "tensorlbm" / "kernels"


#: compile probes: does the architecture flag give SVE, and does the toolchain know the
#: non-temporal pair store?  (Older compilers have the SVE intrinsics but not ``svstnp1``.)
_SVE_PROBE = "#include <arm_sve.h>\nint main(void) { return (int)svcntd(); }\n"
_NT_PROBE = (
    "#include <arm_sve.h>\nint main(void) { double b[64]; svbool_t p = svptrue_b64();"
    " svfloat64_t a = svdup_n_f64(1.0); svstnp1_f64(p, b, a, a); return 0; }\n"
)
#: the same store as an ``stnp`` instruction, with general-purpose operands only (works with
#: toolchains without svstnp1 and with those that reject scalable vectors as asm operands)
_NT_ASM_PROBE = (
    "#include <arm_sve.h>\nvoid f(svfloat64_t a, svfloat64_t b, double *p) {"
    " double t[64] __attribute__((aligned(64))); svbool_t pg = svptrue_b64();"
    " svst1_f64(pg, t, a); svst1_f64(pg, t + 8, b);"
    ' __asm__ volatile("ldr z0, [%[b]]\\nldr z1, [%[b], #1, MUL VL]\\n'
    'stnp z0.d, z1.d, [%[p]]" : : [b] "r"(t), [p] "r"(p) : "z0", "z1", "memory"); }\n'
)

_attempts: list[str] = []


def _probe(cc: str, flags: list[str], source: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.c"
        path.write_text(source)
        try:
            proc = subprocess.run(
                [cc, *flags, "-c", str(path), "-o", os.devnull], capture_output=True, text=True
            )
        except OSError:
            return False
    if proc.returncode != 0:
        _attempts.append("probe failed: " + " ".join([cc, *flags]) + "\n" + proc.stderr[-600:])
        return False
    return True


def build_attempts() -> list[str]:
    """Diagnostics of the probes and flag sets that failed (empty after a build from cache)."""
    return list(_attempts)


def build(*, force: bool = False) -> Path:
    """Compile the kernel (hash-cached) and return the shared-library path; raises on failure."""
    if not SOURCE.exists():  # pragma: no cover - packaging error
        raise RuntimeError(f"kernel source missing: {SOURCE}")
    cc = _compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (set CC or install gcc)")
    if (
        "-DSKGEMM_SME" in os.environ.get("CFLAGS", "").split()
        and os.environ.get("TENSORLBM_ALLOW_EXPERIMENTAL_SME") != "1"
    ):
        raise RuntimeError(
            "the SME outer-product path is experimental and did not pass its equivalence run; "
            "set TENSORLBM_ALLOW_EXPERIMENTAL_SME=1 to build it anyway"
        )
    source = SOURCE.read_bytes()
    _attempts.clear()
    for flags in _flag_sets():
        digest = hashlib.sha256(source + ("\0".join([cc, *flags])).encode()).hexdigest()[:16]
        out_dir = _cache_dir()
        target = out_dir / f"libsmall_k_gemm_{digest}.so"
        sidecar = target.with_suffix(".flags")
        if target.exists() and sidecar.exists() and not force:
            return target
        full = list(flags)
        nt_variant = os.environ.get("TENSORLBM_SMALL_K_NT_VARIANT", "").strip()
        if nt_variant:
            # explicit request (assembler spelling of the non-temporal store), no probing
            full.append("-DSKGEMM_NT_VARIANT=" + str(int(nt_variant)))
            full.append("-DSKGEMM_NT_ASM=1")
        elif any(tok.startswith(("-march", "-mcpu")) for tok in flags) and _probe(
            cc, flags, _SVE_PROBE
        ):
            if _probe(cc, flags, _NT_ASM_PROBE):
                full.append("-DSKGEMM_NT_ASM=1")
            elif not _probe(cc, flags, _NT_PROBE):
                full.append("-DSKGEMM_NT_STORE=0")
        out_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".small_k_gemm_", suffix=".so", dir=str(out_dir))
        os.close(fd)
        cmd = [cc, *full, str(SOURCE), "-o", tmp_name]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:  # pragma: no cover - environment dependent
            os.unlink(tmp_name)
            raise RuntimeError(f"cannot run the compiler {cc!r}: {exc}") from exc
        if proc.returncode != 0:
            os.unlink(tmp_name)
            _attempts.append(" ".join(cmd) + "\n" + proc.stderr[-2000:])
            continue
        fd, flags_name = tempfile.mkstemp(
            prefix=".small_k_gemm_", suffix=".flags", dir=str(out_dir)
        )
        with os.fdopen(fd, "w") as fh:
            fh.write(" ".join(full) + "\n")
        os.replace(flags_name, sidecar)
        os.replace(tmp_name, target)
        return target
    raise RuntimeError("small-K kernel build failed:\n" + "\n".join(_attempts))


def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    for name in ("skgemm_f32", "skgemm_f64"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p] * 3 + [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
    lib.skgemm_info.argtypes = []
    lib.skgemm_info.restype = ctypes.c_int
    return lib


def library() -> ctypes.CDLL | None:
    """The compiled kernel, built on first use; ``None`` when it is unavailable (see ``last_error``)."""
    global _lib, _error, _tried
    if not _enabled():
        _error = "disabled by TENSORLBM_SMALL_K_GEMM"
        return None
    if _tried:
        return _lib
    try:
        _lib = _load(build())
        _error = None
    except Exception as exc:  # noqa: BLE001 - any build problem means "fall back"
        _lib = None
        _error = str(exc)
    _tried = True
    return _lib


def last_error() -> str | None:
    """Why :func:`library` returned ``None`` (``None`` when the kernel is available)."""
    return _error


def build_info() -> dict[str, bool]:
    """Which variant of the kernel was compiled (``sve``, ``nt_store``, ``prefetch``, ``sme``)."""
    lib = library()
    if lib is None:
        return {
            "available": False,
            "sve": False,
            "nt_store": False,
            "prefetch": False,
            "sme": False,
            "axpy": False,
            "grouped_axpy": False,
        }
    bits = int(lib.skgemm_info())
    return {
        "available": True,
        "sve": bool(bits & 1),
        "nt_store": bool(bits & 2),
        "prefetch": bool(bits & 4),
        "sme": bool(bits & 8),
        "axpy": bool(bits & 16),
        "grouped_axpy": bool(bits & 32),
    }


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively reject views of the same storage, including shifted overlaps."""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _has_lazy_value_view(tensor: torch.Tensor) -> bool:
    """Whether tensor arithmetic is deferred behind a conjugate/negative bit."""
    return tensor.is_neg() or tensor.is_conj()


def _launch(A: torch.Tensor, X: torch.Tensor, out: torch.Tensor) -> bool:
    """Run the kernel for ``out = A @ X``; ``False`` when the call is outside its contract."""
    if not isinstance(A, torch.Tensor) or not isinstance(X, torch.Tensor):
        return False
    if A.dim() != 2 or X.dim() != 2:
        return False
    R, K = A.shape
    K2, N = X.shape
    if K != K2 or R < 1 or K < 1 or N < 1 or R > MAX_R or K > MAX_K:
        return False
    if A.dtype is not X.dtype or A.dtype not in _DTYPES:
        return False
    if A.device.type != "cpu" or X.device.type != "cpu":
        return False
    if A.layout is not torch.strided or X.layout is not torch.strided:
        return False
    if not isinstance(out, torch.Tensor):
        return False
    if _has_lazy_value_view(A) or _has_lazy_value_view(X) or _has_lazy_value_view(out):
        return False
    if out.layout is not torch.strided:
        return False
    if (
        out.shape != (R, N)
        or out.dtype is not A.dtype
        or out.device.type != "cpu"
        or not out.is_contiguous()
    ):
        return False
    if _shares_storage(A, out) or _shares_storage(X, out):
        return False
    lib = library()
    if lib is None:
        return False
    A = A.contiguous()
    X = X.contiguous()
    threads = int(os.environ.get("TENSORLBM_SMALL_K_THREADS", "0") or 0)
    rc = getattr(lib, "skgemm_" + _DTYPES[A.dtype])(
        A.data_ptr(), X.data_ptr(), out.data_ptr(), R, K, N, threads
    )
    return rc == 0


def small_k_mm_out(A: torch.Tensor, X: torch.Tensor, out: torch.Tensor) -> bool:
    """``out = A @ X`` into a preallocated contiguous ``(R, N)`` tensor; ``False`` when unsupported.

    Reusing the output keeps the allocation and its page faults out of the timed region (and out
    of a time-stepping loop).
    """
    return _launch(A, X, out)


def _supported(A: torch.Tensor, X: torch.Tensor) -> bool:
    """Whether the kernel contract accepts ``A @ X`` without executing it."""
    if not isinstance(A, torch.Tensor) or not isinstance(X, torch.Tensor):
        return False
    if A.dim() != 2 or X.dim() != 2:
        return False
    R, K = A.shape
    K2, N = X.shape
    if K != K2 or R < 1 or K < 1 or N < 1 or R > MAX_R or K > MAX_K:
        return False
    if A.dtype is not X.dtype or A.dtype not in _DTYPES:
        return False
    if A.device.type != "cpu" or X.device.type != "cpu":
        return False
    if A.layout is not torch.strided or X.layout is not torch.strided:
        return False
    if _has_lazy_value_view(A) or _has_lazy_value_view(X):
        return False
    return library() is not None


def small_k_mm(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor | None:
    """``A @ X`` for ``(R x K) @ (K x N)`` with ``K, R <= 32`` on the CPU, or ``None`` (unsupported)."""
    if not _supported(A, X):
        return None
    R, K = A.shape
    N = X.shape[1]
    out = torch.empty((R, N), dtype=A.dtype)
    if not _launch(
        A, X, out
    ):  # pragma: no cover - the guards above already reject everything the kernel refuses
        return None
    return out


class _SmallKMM(torch.autograd.Function):
    """``A @ X`` with the kernel in the forward and in the VJP with respect to ``X``."""

    @staticmethod
    def forward(ctx, a, x):  # type: ignore[override]
        out = small_k_mm(a, x)
        ctx.kernel = out is not None
        if out is None:
            out = torch.mm(a, x)
        ctx.save_for_backward(a, x if ctx.needs_input_grad[0] else None)
        return out

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        a, x = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[1]:
            g = g.contiguous()
            at = a.t().contiguous()
            if torch.is_grad_enabled():  # create_graph: stay differentiable
                dx = small_k_mm_autograd(at, g)
            else:
                dx = small_k_mm(at, g)
            if dx is None:
                dx = torch.mm(at, g)
        da = torch.mm(g, x.t()) if ctx.needs_input_grad[0] else None
        return da, dx


def small_k_mm_autograd(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Differentiable ``A @ X`` on the small-K kernel (falls back to ``torch.mm`` when unavailable).

    The VJP with respect to ``X`` is ``A^T @ g`` — the same small-K shape with ``K' = R`` — and
    runs on the kernel as well; the VJP with respect to ``A`` (only needed for a learnable
    matrix, e.g. a tensor relaxation time) is the reduction shape ``g @ X^T`` and stays on
    ``torch.mm``.
    """
    return _SmallKMM.apply(A, X)


class _SmallKMixedMM(torch.autograd.Function):
    """Constant FP64 left matrix: kernel forward, first-order low-precision VJP on the kernel."""

    @staticmethod
    def forward(ctx, a, x, mode):  # type: ignore[override]
        ctx.save_for_backward(a)
        ctx.mode = mode
        out = small_k_mm(a, x)
        return torch.mm(a, x) if out is None else out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):  # type: ignore[override]
        (a,) = ctx.saved_tensors
        at = a.t().contiguous()
        if ctx.mode == "float32":
            g32 = g.contiguous().float()
            dx = small_k_mm(at.float(), g32)
            if (
                dx is None
            ):  # pragma: no cover - shapes are inside the kernel's range by construction
                dx = torch.mm(at.float(), g32)
        else:
            dx = bf16_mm_fp32(at.bfloat16(), g.bfloat16())
        return None, dx.to(torch.float64), None


def small_k_mm_mixed(a: torch.Tensor, x: torch.Tensor, mode: str = "float64") -> torch.Tensor:
    """Drop-in for :func:`tensorlbm.mixed_ad.mixed_mm` that routes the supported calls to the kernel.

    Anything the kernel cannot serve — a non-CPU tensor, a shape outside ``K, R <= 32``, a missing
    build — is handed to ``mixed_mm`` unchanged, so the errors and the numerics of the default
    path are preserved.
    """
    from ..mixed_ad import mixed_mm

    if not _supported(a, x):
        return mixed_mm(a, x, mode)
    if mode == "float64":
        return _SmallKMM.apply(a, x)
    if (
        mode not in ("float32", "bfloat16")
        or a.requires_grad
        or a.dtype != torch.float64
        or x.dtype != torch.float64
    ):
        return mixed_mm(a, x, mode)
    return _SmallKMixedMM.apply(a, x, mode)

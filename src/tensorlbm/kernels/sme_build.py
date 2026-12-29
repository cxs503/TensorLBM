"""Shared runtime probing and cached builds for optional SME micro-kernels.

The helpers in this module are deliberately independent of any numerical
kernel.  They inspect the running CPU, select a system compiler, and build a
small shared library into a content-addressed temporary cache.  A failed probe
or build is reported to the caller; dispatch policy belongs to each kernel.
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

_AT_HWCAP = 16
_AT_HWCAP2 = 26
_HWCAP_SVE = 1 << 22
_HWCAP2_SME = 1 << 23
_HWCAP2_BF16 = 1 << 20
_MANDATORY = ("-shared", "-fPIC", "-fopenmp")
_DEFAULT_FLAGS = ("-O3",)
_ARCH_FLAGS = ("-march=native", "-mcpu=native", "")


def enabled(env_name: str, default: str = "0") -> bool:
    return os.environ.get(env_name, default).strip().lower() in ("1", "true", "yes", "on")


def compiler() -> str | None:
    explicit = os.environ.get("CC")
    if explicit:
        return explicit
    for name in ("gcc", "cc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def flag_sets(
    mandatory: tuple[str, ...] = _MANDATORY,
    default_flags: tuple[str, ...] = _DEFAULT_FLAGS,
) -> list[list[str]]:
    user = os.environ.get("CFLAGS")
    if user is not None and user.strip():
        base = user.split()
        arch = ("",) if any(tok.startswith(("-march", "-mcpu")) for tok in base) else _ARCH_FLAGS
    else:
        base = list(default_flags)
        arch = _ARCH_FLAGS
    tail = [tok for tok in mandatory if tok not in base]
    return [base + ([flag] if flag else []) + tail for flag in arch]


def cache_dir(env_name: str, default: str) -> Path:
    return Path(os.environ.get(env_name, default))


def cpuinfo_features() -> set[str]:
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


def _getauxval() -> tuple[object | None, str | None]:
    getauxval = getattr(os, "getauxval", None)
    if getauxval is None:
        try:
            libc = ctypes.CDLL(None)
            getauxval = libc.getauxval
            getauxval.argtypes = [ctypes.c_ulong]
            getauxval.restype = ctypes.c_ulong
        except (AttributeError, OSError) as exc:
            return None, "getauxval unavailable: " + type(exc).__name__
    return getauxval, None


def auxv_features() -> dict[str, object]:
    getauxval, error = _getauxval()
    if getauxval is None:
        return {"sve": False, "sme": False, "bf16": False, "error": error}
    try:
        hwcap = int(getauxval(_AT_HWCAP))
        hwcap2 = int(getauxval(_AT_HWCAP2))
    except (OSError, ValueError) as exc:
        return {"sve": False, "sme": False, "bf16": False, "error": type(exc).__name__}
    return {
        "sve": bool(hwcap & _HWCAP_SVE),
        "sme": bool(hwcap2 & _HWCAP2_SME),
        "bf16": bool(hwcap2 & _HWCAP2_BF16),
        "error": None,
    }


def feature_status(*, require_bf16: bool = False) -> dict[str, object]:
    """Return raw feature evidence and a conservative availability decision."""
    machine = platform.machine().lower()
    cpuinfo = cpuinfo_features()
    auxv = auxv_features()
    reasons: list[str] = []
    if machine not in ("aarch64", "arm64"):
        reasons.append("not arm64")
    if not bool(auxv["sve"]):
        reasons.append("SVE runtime feature unavailable")
    if not bool(auxv["sme"]):
        reasons.append("SME runtime feature unavailable")
    if require_bf16 and not bool(auxv["bf16"]):
        reasons.append("BF16 runtime feature unavailable")
    return {
        "machine": machine,
        "cpuinfo_features": sorted(cpuinfo),
        "cpuinfo_sve": "sve" in cpuinfo,
        "cpuinfo_sme": "sme" in cpuinfo,
        "cpuinfo_bf16": "bf16" in cpuinfo,
        "auxv_sve": bool(auxv["sve"]),
        "auxv_sme": bool(auxv["sme"]),
        "auxv_bf16": bool(auxv["bf16"]),
        "auxv_error": auxv["error"],
        "available": not reasons,
        "reasons": reasons,
    }


def build_shared(
    source: Path,
    *,
    target_prefix: str,
    cache: Path,
    mandatory: tuple[str, ...] = _MANDATORY,
    default_flags: tuple[str, ...] = _DEFAULT_FLAGS,
    force: bool = False,
    attempts: list[str] | None = None,
) -> Path:
    """Compile ``source`` once per compiler/flag/source digest and return it."""
    cc = compiler()
    if cc is None:
        raise RuntimeError("no system compiler found")
    source_bytes = source.read_bytes()
    flag_list = flag_sets(mandatory=mandatory, default_flags=default_flags)
    cache.mkdir(parents=True, exist_ok=True)
    errors: list[str] = [] if attempts is None else attempts
    for flags in flag_list:
        digest_input = "\0".join([cc, *flags]).encode() + b"\0" + source_bytes
        digest = hashlib.sha256(digest_input).hexdigest()[:16]
        target = cache / f"{target_prefix}_{digest}.so"
        sidecar = target.with_suffix(".flags")
        if target.exists() and sidecar.exists() and not force:
            return target
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target_prefix}_", suffix=".so", dir=str(cache))
        os.close(fd)
        cmd = [cc, *flags, str(source), "-o", tmp_name]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            os.unlink(tmp_name)
            errors.append("cannot run the compiler: " + type(exc).__name__)
            continue
        if proc.returncode != 0:
            os.unlink(tmp_name)
            errors.append("compiler exit %d: %s" % (proc.returncode, proc.stderr[-2000:]))
            continue
        fd, flags_name = tempfile.mkstemp(
            prefix=f".{target_prefix}_", suffix=".flags", dir=str(cache)
        )
        with os.fdopen(fd, "w") as handle:
            handle.write(" ".join(flags) + "\n")
        os.replace(flags_name, sidecar)
        os.replace(tmp_name, target)
        return target
    raise RuntimeError("SME shared-library build failed: " + " | ".join(errors))

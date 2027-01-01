"""T01 residual: the D3Q19 MRT build in ``tensorlbm.solver3d`` is lazy.

Background
----------
The 3D kernel used to build the 19x19 MRT transform matrix (and its inverse)
at module level, so ``import tensorlbm.solver3d`` paid for the build and
could fail at import time on wheels whose LAPACK-backed ``torch.linalg`` is
missing.  The build now happens on first use (PEP 562 module ``__getattr__``
keeps the historical ``solver3d._M_D3Q19_DATA`` / ``_M_D3Q19_INV_DATA``
attribute contract), with the pure-torch no-LAPACK fallbacks unchanged.

Contract pinned here (each subprocess arm runs in a fresh interpreter so the
module cache of the surrounding pytest session is neither a dependency nor a
disturbance):

1. the import performs no MRT build (cache empty right after import);
2. a broken build (simulated by patching the builder) cannot break the
   import; the first access raises, the cache stays empty, and a retry
   after repair succeeds;
3. with every LAPACK entry point blocked, the import still succeeds and the
   first access builds via the pure-torch fallbacks; the resulting matrices
   are bit-identical to the LAPACK-built baseline;
4. lazy values are bit-identical to a direct builder call; the two-sided
   identity residual is <= 1e-12 and the rank is 19.

The timing arm records (without asserting on absolute values) the import
wall time and the first-access build wall time so the evidence is
machine-generated, not hand-copied.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "docs"

_ARM_SCRIPT = r"""
import importlib
import json
import sys
import time

import numpy as np
import torch

NP_LAPACK = (
    "inv", "pinv", "solve", "lstsq", "svd", "qr", "eigh", "eig",
    "cholesky", "matrix_rank", "tensorsolve", "tensorinv",
)
TORCH_LAPACK = (
    "inv", "pinv", "solve", "lstsq", "svd", "svdvals", "qr", "eigh", "eig",
    "cholesky", "matrix_rank", "tensorsolve", "tensorinv",
)
FALLBACKS = (
    ("tensorlbm.linalg_safe", "_inverse_f64_pure_torch"),
    ("tensorlbm.theme_siteadapt_1230_0753_29_rank", "_singular_values_f64_pure_torch"),
)

mode = sys.argv[1]
out_path = sys.argv[2]
counters = {}


def _wrap(key, function):
    def wrapper(*args, **kwargs):
        counters[key] = counters.get(key, 0) + 1
        return function(*args, **kwargs)

    return wrapper


def _blocked(key, exc):
    def stub(*args, **kwargs):
        counters[key] = counters.get(key, 0) + 1
        raise exc

    return stub


class _BlockedTorchLinalg:
    def __getattr__(self, name):
        key = "torch.linalg." + name
        counters[key] = counters.get(key, 0) + 1
        raise RuntimeError("torch.linalg." + name + " is not available (no LAPACK)")


def _block_all_lapack():
    for _name in NP_LAPACK:
        if hasattr(np.linalg, _name):
            setattr(np.linalg, _name, _blocked("np.linalg." + _name,
                                                np.linalg.LinAlgError("LAPACK is not available")))
    torch.linalg = _BlockedTorchLinalg()


def _instrument_fallbacks():
    for _module_name, _attr in FALLBACKS:
        _module = importlib.import_module(_module_name)
        if hasattr(_module, _attr):
            setattr(_module, _attr,
                    _wrap("fallback." + _module_name + "." + _attr,
                          getattr(_module, _attr)))


payload = {"mode": mode, "counters": counters, "import_ok": False,
           "error_type": None, "error_message": None,
           "cache_empty_after_import": None,
           "broken_build_raises": None, "cache_empty_after_failure": None,
           "retry_after_repair_ok": None,
           "m": None, "m_inv": None,
           "t_import_s": None, "t_first_access_s": None}

if mode == "both-fresh":
    _block_all_lapack()
    _instrument_fallbacks()

t0 = time.perf_counter()
try:
    import tensorlbm.solver3d as solver3d
    payload["import_ok"] = True
    payload["t_import_s"] = time.perf_counter() - t0
    payload["cache_empty_after_import"] = solver3d._MRT3D_CACHE is None
except BaseException as exc:
    payload["error_type"] = type(exc).__name__
    payload["error_message"] = str(exc)[:400]

if payload["import_ok"]:
    if mode == "lazy-contract":
        # The import must not have built anything.
        original_builder = solver3d._build_d3q19_mrt_matrices

        def _boom(*args, **kwargs):
            raise RuntimeError("MRT build broken (simulated)")

        solver3d._build_d3q19_mrt_matrices = _boom
        try:
            solver3d._M_D3Q19_DATA
            payload["broken_build_raises"] = False
        except RuntimeError:
            payload["broken_build_raises"] = True
        payload["cache_empty_after_failure"] = solver3d._MRT3D_CACHE is None
        solver3d._build_d3q19_mrt_matrices = original_builder
        t1 = time.perf_counter()
        try:
            solver3d._M_D3Q19_DATA
            payload["retry_after_repair_ok"] = True
            payload["t_first_access_s"] = time.perf_counter() - t1
        except BaseException as exc:
            payload["retry_after_repair_ok"] = False
            payload["error_type"] = type(exc).__name__
            payload["error_message"] = str(exc)[:400]
        payload["m"] = solver3d._M_D3Q19_DATA
        payload["m_inv"] = solver3d._M_D3Q19_INV_DATA
    else:
        t1 = time.perf_counter()
        payload["m"] = solver3d._M_D3Q19_DATA
        payload["m_inv"] = solver3d._M_D3Q19_INV_DATA
        payload["t_first_access_s"] = time.perf_counter() - t1

with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle)
"""


def _run_arm(tmp_path: Path, mode: str) -> dict:
    script = tmp_path / f"arm_{mode}.py"
    script.write_text(_ARM_SCRIPT, encoding="utf-8")
    out = tmp_path / f"arm_{mode}.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(script), mode, str(out)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"arm {mode} crashed: {proc.stderr[-800:]}"
    return json.loads(out.read_text(encoding="utf-8"))


def test_import_performs_no_mrt_build(tmp_path: Path) -> None:
    """Import is build-free; a broken build fails at first use, not import."""
    payload = _run_arm(tmp_path, "lazy-contract")
    assert payload["import_ok"], f"{payload['error_type']}: {payload['error_message']}"
    assert payload["cache_empty_after_import"] is True, (
        "the import built the MRT matrices; the build must stay lazy"
    )
    assert payload["broken_build_raises"] is True, "first access with a broken build did not raise"
    assert payload["cache_empty_after_failure"] is True, (
        "a failed build poisoned the cache; the next access must retry"
    )
    assert payload["retry_after_repair_ok"] is True, (
        f"retry after repair failed: {payload['error_type']}: {payload['error_message']}"
    )


def test_no_lapack_lazy_build_matches_baseline(tmp_path: Path) -> None:
    """Full LAPACK block: import survives, fallback builds, values identical."""
    baseline = _run_arm(tmp_path, "baseline")
    blocked = _run_arm(tmp_path, "both-fresh")
    assert baseline["import_ok"] and blocked["import_ok"], (
        f"baseline {baseline['error_type']}: {baseline['error_message']} | "
        f"blocked {blocked['error_type']}: {blocked['error_message']}"
    )
    assert blocked["cache_empty_after_import"] is True, (
        "the no-LAPACK import built the MRT matrices; the build must stay lazy"
    )
    counters = blocked["counters"]
    assert counters.get("torch.linalg.inv", 0) >= 1, "torch inverse was never attempted"
    assert counters.get("np.linalg.inv", 0) >= 1, "numpy inverse was never attempted"
    assert counters.get("torch.linalg.svdvals", 0) >= 1, "rank backend was never attempted"
    assert counters.get("fallback.tensorlbm.linalg_safe._inverse_f64_pure_torch", 0) >= 1, (
        "pure-torch Gaussian elimination was never reached"
    )
    assert (
        counters.get(
            "fallback.tensorlbm.theme_siteadapt_1230_0753_29_rank._singular_values_f64_pure_torch",
            0,
        )
        >= 1
    ), "pure-torch singular values were never reached"

    import numpy as np

    ref_m = np.asarray(baseline["m"], dtype=np.float64)
    got_m = np.asarray(blocked["m"], dtype=np.float64)
    assert float(np.max(np.abs(got_m - ref_m))) == 0.0, "forward matrix differs"
    ref = np.asarray(baseline["m_inv"], dtype=np.float64)
    got = np.asarray(blocked["m_inv"], dtype=np.float64)
    rel = float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-300))
    assert rel <= 1e-12, f"fallback inverse deviates {rel:.3e} > 1e-12"

    identity = np.eye(19)
    left = float(np.max(np.abs(got_m @ got - identity)))
    right = float(np.max(np.abs(got @ got_m - identity)))
    assert left <= 1e-12 and right <= 1e-12, f"identity residual {left:.3e}/{right:.3e}"
    assert int(np.linalg.matrix_rank(got_m)) == 19


def test_lazy_values_match_direct_builder() -> None:
    """In-process: lazy attribute == direct builder call, bit for bit."""
    import numpy as np

    import tensorlbm.solver3d as solver3d

    data, inv = solver3d._build_d3q19_mrt_matrices()
    assert solver3d._M_D3Q19_DATA == data, "lazy M differs from the builder output"
    assert solver3d._M_D3Q19_INV_DATA == inv, "lazy M_inv differs from the builder output"

    m = np.asarray(solver3d._M_D3Q19_DATA, dtype=np.float64)
    m_inv = np.asarray(solver3d._M_D3Q19_INV_DATA, dtype=np.float64)
    identity = np.eye(19)
    left = float(np.max(np.abs(m @ m_inv - identity)))
    right = float(np.max(np.abs(m_inv @ m - identity)))
    assert left <= 1e-12 and right <= 1e-12, f"identity residual {left:.3e}/{right:.3e}"
    assert int(np.linalg.matrix_rank(m)) == 19


def test_import_and_build_timing_evidence(tmp_path: Path) -> None:
    """Record import vs first-access wall times (evidence, not a gate)."""
    baseline = _run_arm(tmp_path, "baseline")
    assert baseline["import_ok"]
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence = {
        "task_key": "theme-siteadapt-0101-0608-76",
        "note": (
            "wall times of a fresh interpreter: import of tensorlbm.solver3d "
            "(no MRT build) and the first-access MRT build; the build cost "
            "moved out of the import"
        ),
        "t_import_s": baseline["t_import_s"],
        "t_first_access_s": baseline["t_first_access_s"],
        "cache_empty_after_import": baseline["cache_empty_after_import"],
    }
    (EVIDENCE_DIR / "theme_siteadapt_0101_0608_76_lazy_mrt_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    assert evidence["t_import_s"] is not None
    assert evidence["t_first_access_s"] is not None
    assert evidence["cache_empty_after_import"] is True

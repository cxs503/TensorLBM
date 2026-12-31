"""Independent contract pins for the ``solver3d`` no-LAPACK import chain.

Why these tests exist
---------------------
An audit of the merged no-LAPACK gates for ``tensorlbm.solver3d`` measured that
neither gate exercises the import chain with *both* LAPACK backends unavailable:
one masks only numpy, the other masks only ``torch.linalg``.  The production
helpers (``linalg_safe.inverse_f64`` and the roundoff-aware rank helper) accept
the first LAPACK candidate whose residual passes, so under a single-backend
mask the pure-torch fallbacks are never reached and the gates cannot observe
the code path they are named after.

These tests close that gap directly:

* the import chain is exercised in a subprocess with **every** LAPACK entry
  point blocked, in a fresh interpreter (nothing preloaded);
* the numerical contract of the module-level MRT matrices is pinned there;
* the pure-torch fallbacks are instrumented so their use is measured, not
  assumed;
* the audited observation about the numpy-only mask is pinned so the audit
  conclusion cannot silently rot.

The last item documents a defect in an existing gate.  It is expected to fail
once that gate is strengthened to block ``torch.linalg`` as well; update this
expectation together with the audit report when that happens.

Every check runs in its own subprocess, so these tests neither depend on nor
disturb the module cache of the surrounding pytest session.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

_ARM_SCRIPT = r'''
import json
import sys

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
    ("tensorlbm.linalg_safe", "_singular_values_f64_pure_torch"),
    ("tensorlbm.theme_siteadapt_1230_0753_29_rank", "_singular_values_f64_pure_torch"),
    ("tensorlbm.theme_siteadapt_1230_0753_29_rank", "_column_norms_f64_pure_torch"),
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


for _name in NP_LAPACK:
    if hasattr(np.linalg, _name):
        setattr(np.linalg, _name, _wrap("np.linalg." + _name, getattr(np.linalg, _name)))
for _name in TORCH_LAPACK:
    if hasattr(torch.linalg, _name):
        setattr(torch.linalg, _name, _wrap("torch.linalg." + _name, getattr(torch.linalg, _name)))

if mode.endswith("instrumented"):
    # Instrument before blocking: the helpers look the fallbacks up as module
    # globals at call time, so wrapping the attributes observes every use.
    import importlib

    for _module_name, _attr in FALLBACKS:
        _module = importlib.import_module(_module_name)
        if hasattr(_module, _attr):
            setattr(
                _module,
                _attr,
                _wrap("fallback." + _module_name + "." + _attr, getattr(_module, _attr)),
            )


class _BlockedTorchLinalg:
    def __getattr__(self, name):
        key = "torch.linalg." + name
        counters[key] = counters.get(key, 0) + 1
        raise RuntimeError("torch.linalg." + name + " is not available (no LAPACK)")


if mode.startswith("both") or mode.startswith("torch"):
    torch.linalg = _BlockedTorchLinalg()

if mode.startswith("both"):
    for _name in NP_LAPACK:
        if hasattr(np.linalg, _name):
            setattr(
                np.linalg,
                _name,
                _blocked("np.linalg." + _name, np.linalg.LinAlgError("LAPACK is not available")),
            )
elif mode.startswith("numpy"):
    # Exactly the mask used by the audited gate.
    np.linalg.inv = None
    np.linalg.matrix_rank = None

payload = {"mode": mode, "counters": counters, "import_ok": False,
           "error_type": None, "error_message": None, "m": None, "m_inv": None}
try:
    import tensorlbm.solver3d as solver3d

    payload["import_ok"] = True
    payload["m"] = solver3d._M_D3Q19_DATA
    payload["m_inv"] = solver3d._M_D3Q19_INV_DATA
except BaseException as exc:
    payload["error_type"] = type(exc).__name__
    payload["error_message"] = str(exc)[:400]

with open(out_path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle)
'''


def _run_arm(tmp_path: Path, mode: str) -> dict:
    script = tmp_path / "arm.py"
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


def _residuals(payload: dict) -> tuple[float, float]:
    import numpy as np

    m = np.asarray(payload["m"], dtype=np.float64)
    m_inv = np.asarray(payload["m_inv"], dtype=np.float64)
    identity = np.eye(m.shape[0])
    return (
        float(np.max(np.abs(m @ m_inv - identity))),
        float(np.max(np.abs(m_inv @ m - identity))),
    )


def _rank(payload: dict) -> int:
    import numpy as np

    return int(np.linalg.matrix_rank(np.asarray(payload["m"], dtype=np.float64)))


def test_import_chain_survives_full_lapack_block(tmp_path: Path) -> None:
    """A fresh interpreter with no LAPACK at all must still import solver3d."""
    payload = _run_arm(tmp_path, "both-fresh")
    assert payload["import_ok"], f"{payload['error_type']}: {payload['error_message']}"

    left, right = _residuals(payload)
    assert left <= 1e-12, f"left identity residual {left:.3e} > 1e-12"
    assert right <= 1e-12, f"right identity residual {right:.3e} > 1e-12"
    assert _rank(payload) == 19

    counters = payload["counters"]
    assert counters.get("torch.linalg.inv", 0) >= 1, "torch inverse was never attempted"
    assert counters.get("np.linalg.inv", 0) >= 1, "numpy inverse was never attempted"
    assert counters.get("torch.linalg.svdvals", 0) >= 1, "rank backend was never attempted"


def test_pure_torch_fallbacks_are_exercised(tmp_path: Path) -> None:
    """With every backend blocked the pure-torch fallbacks must really run."""
    payload = _run_arm(tmp_path, "both-instrumented")
    assert payload["import_ok"], f"{payload['error_type']}: {payload['error_message']}"

    counters = payload["counters"]
    inverse = counters.get("fallback.tensorlbm.linalg_safe._inverse_f64_pure_torch", 0)
    rank = counters.get(
        "fallback.tensorlbm.theme_siteadapt_1230_0753_29_rank._singular_values_f64_pure_torch",
        0,
    )
    assert inverse >= 1, "pure-torch Gaussian elimination was never reached"
    assert rank >= 1, "pure-torch one-sided Jacobi SVD was never reached"


def test_fallback_matrices_match_lapack_matrices(tmp_path: Path) -> None:
    """The no-LAPACK matrices must agree with the LAPACK-built ones."""
    import numpy as np

    baseline = _run_arm(tmp_path, "baseline")
    blocked = _run_arm(tmp_path, "both-fresh")
    assert baseline["import_ok"] and blocked["import_ok"]

    ref = np.asarray(baseline["m_inv"], dtype=np.float64)
    got = np.asarray(blocked["m_inv"], dtype=np.float64)
    rel = float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-300))
    assert rel <= 1e-12, f"fallback inverse deviates {rel:.3e} > 1e-12 from the LAPACK path"

    ref_m = np.asarray(baseline["m"], dtype=np.float64)
    got_m = np.asarray(blocked["m"], dtype=np.float64)
    assert float(np.max(np.abs(got_m - ref_m))) == 0.0, "the forward matrix must be identical"


def test_numpy_only_mask_never_reaches_a_fallback(tmp_path: Path) -> None:
    """Pin the audited defect: the numpy-only mask leaves every fallback unused.

    The audited gate masks ``np.linalg.inv`` and ``np.linalg.matrix_rank`` only.
    ``inverse_f64`` returns the first candidate whose residual passes, and the
    torch candidate is tried first, so the mask changes no result and no
    fallback runs.  Strengthening that gate to block ``torch.linalg`` as well
    makes this expectation obsolete; update it together with the audit report.
    """
    payload = _run_arm(tmp_path, "numpy-instrumented")
    assert payload["import_ok"], f"{payload['error_type']}: {payload['error_message']}"

    used = {k: v for k, v in payload["counters"].items() if k.startswith("fallback.")}
    assert not used, (
        "the numpy-only mask now reaches a pure-torch fallback "
        f"({used}); the audited gate was strengthened — update this pin and the "
        "audit report together"
    )
    assert payload["counters"].get("torch.linalg.inv", 0) >= 1, (
        "expected the torch LAPACK candidate to be used under a numpy-only mask"
    )

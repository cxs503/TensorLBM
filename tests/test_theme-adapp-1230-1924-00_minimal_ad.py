"""Pytest gate for the differentiable fast-path minimal example.

Checks that the minimal example (1) runs on a CPU runner, (2) produces a complete
JSON evidence record, and (3) meets the pre-declared AD vs FD gradient criterion
(``ad_fd_rel_err < 1e-4``).  The threshold is the same one the example uses by
default; it is not relaxed here.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import pytest

_EXAMPLE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples",
    "theme-adapp-1230-1924-00_minimal_ad.py",
)
_REQUIRED = (
    "case",
    "L",
    "n_steps",
    "re",
    "u_in",
    "rho0",
    "dtype",
    "device",
    "solver",
    "form",
    "checkpoint",
    "grid",
    "tau",
    "param",
    "cd",
    "ad_grad",
    "fd_h",
    "cd_plus",
    "cd_minus",
    "fd_grad",
    "ad_fd_rel_err",
    "forward_s",
    "backward_s",
    "torch_version",
)
_REL_ERR_MAX = 1e-4


def _load_example():
    spec = importlib.util.spec_from_file_location("minimal_ad_example", _EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_minimal_case_runs_and_meets_gradient_criterion():
    mod = _load_example()
    rec = mod.run_case(L=12.0, n_steps=6, dtype="float64", device="cpu")
    for key in _REQUIRED:
        assert key in rec, f"missing field {key!r}"
    assert rec["case"] == "ad_fast_path_minimal"
    assert rec["device"] == "cpu"
    assert rec["dtype"] == "float64"
    assert len(rec["grid"]) == 3
    # The gradient criterion: AD must agree with the central finite difference.
    assert rec["ad_fd_rel_err"] < _REL_ERR_MAX, (
        f"AD vs FD relative error {rec['ad_fd_rel_err']:.3e} >= {_REL_ERR_MAX:.1e}"
    )
    # The measured quantities must be finite and the drag positive.
    for key in ("cd", "ad_grad", "fd_grad", "cd_plus", "cd_minus"):
        assert rec[key] == rec[key] and abs(rec[key]) != float("inf"), f"non-finite {key}"
    assert rec["cd"] > 0.0


def test_minimal_example_cli_writes_json(tmp_path):
    out = tmp_path / "minimal_ad.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
    )
    proc = subprocess.run(
        [sys.executable, _EXAMPLE, "--out", str(out)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, f"example exited {proc.returncode}: {proc.stderr[-500:]}"
    assert out.exists(), "example did not write the JSON evidence file"
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["verdict"] == "PASS"
    assert rec["ad_fd_rel_err"] < _REL_ERR_MAX


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

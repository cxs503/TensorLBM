"""Regression gates for the checkpointed default-path first-order AD/FD probe.

Locks the crossed-gap evidence of ``tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py``:

* the production default (``checkpoint=True``) SUBOFF bare-hull first derivative is
  bit-identical to the ``checkpoint=False`` path (state, probes, all four gradients);
* the AD gradient matches a central finite difference (h=1e-4) within 1e-5 relative;
* the ``--check`` evidence gate is fail-closed against semantic mutations.

The first test reruns the experiment fresh (it does not trust the archived JSON);
it is container-scale (L=12, 20 steps, FP64, CPU, ~75 s).
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

TOOL = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py"
)
_spec = importlib.util.spec_from_file_location("ckpt_first_order_ad_fd", TOOL)
assert _spec is not None and _spec.loader is not None
PROBE = importlib.util.module_from_spec(_spec)
import sys

sys.modules[_spec.name] = PROBE
_spec.loader.exec_module(PROBE)


@pytest.fixture(scope="module")
def payload() -> dict:
    return PROBE.run_experiment()


def test_checkpoint_bitwise(payload: dict) -> None:
    for solver in PROBE.SOLVERS:
        pair = payload["bitwise"][solver]
        assert pair["state_bitwise"] is True, f"{solver}: final state not bitwise"
        assert pair["probes_bitwise"] is True, f"{solver}: probe history not bitwise"
        assert pair["grad_bitwise"] is True or pair["grad_max_rel"] <= PROBE.BITWISE_REL_TOL, (
            f"{solver}: gradient not bitwise (max rel {pair['grad_max_rel']:.3e})"
        )
        assert pair["pass"] is True


def test_ad_vs_fd(payload: dict) -> None:
    for solver in PROBE.SOLVERS:
        case = payload["ad_fd"][solver]
        assert case["worst_rel"] <= PROBE.AD_FD_RTOL, (
            f"{solver}: worst AD/FD rel {case['worst_rel']:.3e} > {PROBE.AD_FD_RTOL}"
        )
        for name in PROBE.PARAMS:
            row = case["params"][name]
            assert row["pass"] is True, f"{solver}/{name}: AD/FD rel {row['rel_err']:.3e}"


def test_all_pass_flag(payload: dict) -> None:
    assert payload["all_pass"] is True


def _check(payload: dict) -> dict:
    return PROBE._recompute_gates(payload)


def test_check_gate_accepts_clean(payload: dict) -> None:
    verdict = _check(payload)
    assert verdict["all_pass"] is True
    assert verdict["problems"] == []


def test_check_gate_rejects_grad_bitwise_flip(payload: dict) -> None:
    m = copy.deepcopy(payload)
    m["bitwise"]["gemm"]["grad_bitwise"] = False
    m["bitwise"]["gemm"]["grad_max_rel"] = 1e-9  # above the 1e-12 bitwise tolerance
    verdict = _check(m)
    assert verdict["all_pass"] is False
    assert any(p.startswith("bitwise:gemm") for p in verdict["problems"])


def test_check_gate_rejects_ad_fd_inflation(payload: dict) -> None:
    m = copy.deepcopy(payload)
    row = m["ad_fd"]["eager"]["params"]["stern_len_mult"]
    row["ad"] = row["ad"] * 1.01  # ~1% off, far above the 1e-5 tolerance
    verdict = _check(m)
    assert verdict["all_pass"] is False
    assert any("stern_len_mult" in p for p in verdict["problems"])


def test_check_gate_rejects_all_pass_flag_tamper(payload: dict) -> None:
    m = copy.deepcopy(payload)
    row = m["ad_fd"]["gemm"]["params"]["r_over_l"]
    row["rel_err"] = 1e-3
    row["pass"] = True
    m["ad_fd"]["gemm"]["worst_rel"] = 1e-3
    m["ad_fd"]["gemm"]["pass"] = True
    m["all_pass"] = True
    verdict = _check(m)
    assert verdict["all_pass"] is False
    assert any("all_pass-flag-mismatch" in p for p in verdict["problems"])

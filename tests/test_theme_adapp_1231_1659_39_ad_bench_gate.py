"""Fail-closed gate tests for the T13 AD micro-benchmark (verification debt).

Pre-registered mutation matrix (declared before running; the subject
``examples/theme-adapp-1231-1231-59_ad_micro_bench.py`` is never modified):

* M0 control: the committed result document -> gate PASS, all checks ok.
* M1 drag normalisation x2 (the missing-``q*L^2`` common-mode class): the
  original gate's only check (AD-vs-FD) still passes, the gate must FAIL.
* M2 Reynolds number 5 % off (common-mode): gate FAIL.
* M3 force functional uses the squared solid weight (common-mode): gate FAIL.
* M4 AD path detaches the solid weight of the loss (AD-only): gate FAIL.
* M5 AD path relaxation time offset (AD-only): gate FAIL.
* M6 FD reference broken (FD-only): gate FAIL.
* M7 weight field decoupled from the shape parameters (zero gradient,
  ``rel_err = 0``): the original gate's only check passes, the gate must FAIL.
* S1 unknown field / S2 negative ``total_s`` / S3 non-finite ``cd`` /
  S4 illegal verdict / S5 missing required field: schema must reject all five.
* W1 ``total_s`` over the 10 s budget: wall_budget check FAIL.

The audit (``docs/theme-adapp-1231-1450-03``) pre-declared that M1-M3 and M7
pass the original gate; the tests assert that explicitly (the ``ad_vs_fd``
check stays ok on those rows) so the blind-spot closure is machine-checked.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from tensorlbm.theme_adapp_1231_1659_39_ad_bench_gate import (  # noqa: E402
    AD_VS_FD_MAX,
    PINNED,
    WALL_BUDGET_S,
    gate,
    validate_result,
)

COMMITTED = os.path.join(
    REPO_ROOT, "docs", "evidence", "ad_micro_bench",
    "theme-adapp-1231-1231-59_result.json",
)


@pytest.fixture(scope="module")
def committed() -> dict:
    with open(COMMITTED, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _mutate(doc: dict, **kw) -> dict:
    d = copy.deepcopy(doc)
    d.update(kw)
    return d


def _common_mode(doc: dict, factor: float) -> dict:
    """A change that hits the AD and FD paths identically: cd and both
    gradients scale by ``factor``, ``rel_err`` is unchanged."""
    return _mutate(
        doc,
        cd=doc["cd"] * factor,
        ad_grad=doc["ad_grad"] * factor,
        fd_grad=doc["fd_grad"] * factor,
    )


# --- M0 control -----------------------------------------------------------

def test_m0_control_committed_passes(committed):
    v = gate(committed)
    assert v["verdict"] == "PASS"
    assert all(c["ok"] for c in v["checks"].values())
    assert v["checks"]["schema"]["errors"] == []


def test_pinned_reference_matches_committed(committed):
    assert PINNED["cd"] == committed["cd"]
    assert PINNED["ad_grad"] == committed["ad_grad"]
    assert PINNED["fd_grad"] == committed["fd_grad"]


# --- common-mode mutants (the F1 blind spot) -------------------------------

def test_m1_drag_normalisation_x2_fails(committed):
    v = gate(_common_mode(committed, 2.0))
    assert v["verdict"] == "FAIL"
    # the original gate's only check is still green: that is the blind spot
    assert v["checks"]["ad_vs_fd"]["ok"] is True
    for name in ("pinned_cd", "pinned_ad_grad", "pinned_fd_grad"):
        assert v["checks"][name]["ok"] is False


def test_m2_reynolds_5pct_off_fails(committed):
    v = gate(_common_mode(committed, 1.05))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is True
    assert v["checks"]["pinned_cd"]["ok"] is False


def test_m3_squared_solid_weight_fails(committed):
    v = gate(_common_mode(committed, 0.97))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is True
    assert v["checks"]["pinned_cd"]["ok"] is False


def test_m7_zero_gradient_fails(committed):
    # both gradients zero -> rel_err = 0 < threshold: the original gate passes
    v = gate(_mutate(committed, ad_grad=0.0, fd_grad=0.0, rel_err=0.0))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is True
    assert v["checks"]["pinned_ad_grad"]["ok"] is False
    assert v["checks"]["pinned_fd_grad"]["ok"] is False


# --- single-side mutants ----------------------------------------------------

def test_m4_ad_detach_fails(committed):
    fd = committed["fd_grad"]
    v = gate(_mutate(committed, ad_grad=0.0, rel_err=abs(fd) / 1e-30))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is False
    assert v["checks"]["pinned_ad_grad"]["ok"] is False


def test_m5_ad_tau_offset_fails(committed):
    ad = committed["ad_grad"] * (1.0 + 2e-3)
    v = gate(_mutate(committed, ad_grad=ad, rel_err=2e-3))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is False
    assert v["checks"]["pinned_ad_grad"]["ok"] is False


def test_m6_fd_reference_broken_fails(committed):
    fd = committed["fd_grad"] * 0.5
    rel_err = abs(committed["ad_grad"] - fd) / abs(committed["ad_grad"])
    v = gate(_mutate(committed, fd_grad=fd, rel_err=rel_err))
    assert v["verdict"] == "FAIL"
    assert v["checks"]["ad_vs_fd"]["ok"] is False
    assert v["checks"]["pinned_fd_grad"]["ok"] is False


# --- schema mutants (the C3 blind spot) --------------------------------------

def test_s1_unknown_field_rejected(committed):
    d = _mutate(committed, extra_field=1.0)
    assert gate(d)["verdict"] == "FAIL"
    assert any("unknown field" in e for e in validate_result(d))


def test_s2_negative_total_s_rejected(committed):
    d = _mutate(committed, forward_s=6.0, backward_s=6.0, total_s=-1.0)
    assert gate(d)["verdict"] == "FAIL"
    assert any(">= 0" in e for e in validate_result(d))


def test_s3_non_finite_cd_rejected(committed):
    d = _mutate(committed, cd=float("nan"))
    assert gate(d)["verdict"] == "FAIL"
    assert any("finite" in e for e in validate_result(d))


def test_s4_illegal_verdict_rejected(committed):
    d = _mutate(committed, verdict="MAYBE")
    assert gate(d)["verdict"] == "FAIL"
    assert any("verdict" in e for e in validate_result(d))


def test_s5_missing_required_field_rejected(committed):
    d = _mutate(committed)
    del d["fd_grad"]
    assert gate(d)["verdict"] == "FAIL"
    assert any("missing required field: fd_grad" in e for e in validate_result(d))


def test_total_s_consistency_rejected(committed):
    d = _mutate(committed, total_s=committed["total_s"] + 0.5)
    assert gate(d)["verdict"] == "FAIL"
    assert any("total_s != forward_s + backward_s" in e for e in validate_result(d))


def test_nondefault_reynolds_cannot_use_reference_outputs(committed):
    record = _mutate(committed, re=1050.0)
    result = gate(record)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["case"]["mismatches"] == {
        "re": {"observed": 1050.0, "expected": 1000.0},
    }


def test_ad_vs_fd_recomputes_error_from_gradients(committed):
    record = _mutate(committed, fd_grad=committed["ad_grad"] * (1 + 2e-4), rel_err=0.0)
    result = gate(record)
    check = result["checks"]["ad_vs_fd"]
    assert result["checks"]["pinned_fd_grad"]["ok"] is True
    assert check["computed_rel_err"] == pytest.approx(2e-4)
    assert check["reported_error_matches"] is False
    assert result["verdict"] == "FAIL"


def test_producer_failure_is_not_promoted(committed):
    result = gate(_mutate(committed, verdict="FAIL"))
    assert result["checks"]["ad_vs_fd"]["reported_error_matches"] is True
    assert result["verdict"] == "FAIL"


# --- wall budget -------------------------------------------------------------

def test_w1_wall_budget_exceeded_fails(committed):
    d = _mutate(committed, forward_s=6.0, backward_s=6.0, total_s=12.0)
    v = gate(d)
    assert v["verdict"] == "FAIL"
    assert v["checks"]["wall_budget"]["ok"] is False
    assert v["checks"]["wall_budget"]["budget_s"] == WALL_BUDGET_S


def test_wall_budget_boundary_passes(committed):
    d = _mutate(committed, forward_s=5.0, backward_s=5.0, total_s=WALL_BUDGET_S)
    v = gate(d)
    assert v["checks"]["wall_budget"]["ok"] is True


# --- CLI ----------------------------------------------------------------------

def test_cli_pass_and_fail(tmp_path, committed):
    mod = "tensorlbm.theme_adapp_1231_1659_39_ad_bench_gate"
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO_ROOT, "src"))
    ok = subprocess.run(
        [sys.executable, "-m", mod, COMMITTED],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=120,
    )
    assert ok.returncode == 0
    assert json.loads(ok.stdout)["verdict"] == "PASS"

    bad = tmp_path / "m1.json"
    bad.write_text(json.dumps(_common_mode(committed, 2.0)), encoding="utf-8")
    out = tmp_path / "verdict.json"
    bad_run = subprocess.run(
        [sys.executable, "-m", mod, str(bad), "--out", str(out)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=120,
    )
    assert bad_run.returncode == 1
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "FAIL"


def test_cli_bad_document_exit_2(tmp_path):
    mod = "tensorlbm.theme_adapp_1231_1659_39_ad_bench_gate"
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO_ROOT, "src"))
    bad = tmp_path / "notjson.json"
    bad.write_text("{not json", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", mod, str(bad)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=120,
    )
    assert r.returncode == 2

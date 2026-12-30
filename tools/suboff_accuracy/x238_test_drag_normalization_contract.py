"""pytest contract tests for X238 (SUBOFF fast-path drag normalisation).

Run:  PYTHONPATH=$PWD/src python3 -m pytest -q \
          tools/suboff_accuracy/x238_test_drag_normalization_contract.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "src")
for p in (SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import x238_drag_normalization_contract as x238  # noqa: E402
from tensorlbm.suboff_fast_cpu import (  # noqa: E402
    SuboffFastConfig,
    _load_weight_sidecar,
    drag_coefficient,
)


# --------------------------------------------------------------------------- #
# drag_coefficient: 16 predeclared invalid inputs must raise ValueError
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,args", x238.INVALID_DRAG_CASES, ids=[c[0] for c in x238.INVALID_DRAG_CASES])
def test_invalid_normalisation_inputs_rejected(name, args) -> None:
    with pytest.raises(ValueError):
        drag_coefficient(*args)


@pytest.mark.parametrize("name,args", x238.INVALID_DRAG_CASES, ids=[c[0] for c in x238.INVALID_DRAG_CASES])
def test_legacy_fail_open_classification(name, args) -> None:
    """Every predeclared invalid case either returned a value (fail-open) or crashed off-contract."""
    status, value = x238.classify_legacy(x238.legacy_drag_coefficient, *args)
    assert status in ("returned", "raised")
    if status == "returned":
        assert isinstance(value, float)  # non-contract finite/non-finite value, no ValueError
    else:
        assert value != "ValueError"  # the legacy code never rejected with ValueError


# --------------------------------------------------------------------------- #
# drag_coefficient: 12 legal controls must keep the exact legacy bits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,args", x238.VALID_DRAG_CASES, ids=[c[0] for c in x238.VALID_DRAG_CASES])
def test_valid_controls_bitwise_unchanged(name, args) -> None:
    new = drag_coefficient(*args)
    legacy = x238.legacy_drag_coefficient(*args)
    assert new == legacy
    rho0 = args[4] if len(args) > 4 else 1.0
    formula = args[0] / (0.5 * rho0 * args[3] * args[3] * math.pi * 2.0 * args[1] * args[2] * args[2])
    assert new == formula


def test_negative_fx_is_legal_and_sign_preserving() -> None:
    assert drag_coefficient(-1.0, 0.0583, 4.356, 0.06) == -drag_coefficient(1.0, 0.0583, 4.356, 0.06)


def test_legacy_negative_velocity_vs_new() -> None:
    """Legacy produced a finite, sign-flipped 79.93 for u_in = -0.06; the fix rejects it."""
    legacy = x238.legacy_drag_coefficient(1.0, 0.0583, 4.356, -0.06)
    assert math.isfinite(legacy) and legacy == pytest.approx(79.92880677526095, rel=1e-15)
    with pytest.raises(ValueError):
        drag_coefficient(1.0, 0.0583, 4.356, -0.06)


def test_legacy_negative_ratio_vs_new() -> None:
    legacy = x238.legacy_drag_coefficient(1.0, -0.0583, 4.356, 0.06)
    assert math.isfinite(legacy) and legacy < 0.0
    with pytest.raises(ValueError):
        drag_coefficient(1.0, -0.0583, 4.356, 0.06)


def test_legacy_nan_ratio_vs_new() -> None:
    legacy = x238.legacy_drag_coefficient(1.0, float("nan"), 4.356, 0.06)
    assert math.isnan(legacy)
    with pytest.raises(ValueError):
        drag_coefficient(1.0, float("nan"), 4.356, 0.06)


# --------------------------------------------------------------------------- #
# sidecar parsing: 10 malformed rejected, 2 valid accepted identically
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", x238.SIDECAR_MALFORMED)
def test_malformed_sidecar_rejected(name) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = x238._write_sidecar(tmp, name)
        with pytest.raises(ValueError):
            _load_weight_sidecar(path)


@pytest.mark.parametrize("name", x238.SIDECAR_MALFORMED)
def test_malformed_sidecar_legacy_was_not_value_error(name) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = x238._write_sidecar(tmp, name)
        status, value = x238.classify_legacy(x238.legacy_sidecar_r_over_l, path)
        assert status in ("returned", "raised")
        assert value != "ValueError"


@pytest.mark.parametrize("name", x238.SIDECAR_VALID)
def test_valid_sidecar_accepted(name) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = x238.build_sidecar(tmp, name)
        assert _load_weight_sidecar(path) == 0.0583
        assert _load_weight_sidecar(path) == x238.legacy_sidecar_r_over_l(path)


def test_sidecar_missing_key_legacy_returns_nan() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = x238._write_sidecar(tmp, "missing_key")
        assert math.isnan(x238.legacy_sidecar_r_over_l(path))


def test_sidecar_string_nan_legacy_returns_nan() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = x238._write_sidecar(tmp, "nan_string")
        assert math.isnan(x238.legacy_sidecar_r_over_l(path))


# --------------------------------------------------------------------------- #
# config contract: NaN sentinel stays legal, every other invalid value rejected
# --------------------------------------------------------------------------- #
def test_config_nan_ratio_sentinel_is_legal() -> None:
    cfg = SuboffFastConfig(L=12.0)
    assert math.isnan(cfg.r_over_l)


def test_config_positive_ratio_is_kept() -> None:
    assert SuboffFastConfig(L=12.0, r_over_l=0.0583).r_over_l == 0.0583


@pytest.mark.parametrize("bad", [-0.0583, 0.0, float("inf"), True, "0.0583", None])
def test_config_invalid_ratio_rejected(bad) -> None:
    with pytest.raises(ValueError):
        SuboffFastConfig(L=12.0, r_over_l=bad)


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -1.0, True, "nan"])
def test_dist_config_invalid_ratio_rejected(bad) -> None:
    from tensorlbm.suboff_fast_dist import SuboffFastDistConfig

    if isinstance(bad, float) and math.isnan(bad):
        cfg = SuboffFastDistConfig(L=12.0, r_over_l=bad)
        assert math.isnan(cfg.r_over_l)
    else:
        with pytest.raises(ValueError):
            SuboffFastDistConfig(L=12.0, r_over_l=bad)


# --------------------------------------------------------------------------- #
# end-to-end provenance through the production CLI (body-free w = 1 weight)
# --------------------------------------------------------------------------- #
def test_cli_sidecar_provenance_end_to_end() -> None:
    out = x238.run_cli_smoke()
    side = out["sidecar"]
    assert side["rc"] == 0 and side["finite"] is True
    assert side["r_over_l_source"] == "sidecar"
    assert side["drag_normalization_ready"] is True
    assert abs(side["r_over_l"] - 0.0583) < 1e-12
    none = out["no_sidecar"]
    assert none["rc"] == 0
    assert none["r_over_l_source"] == "none"
    assert none["drag_normalization_ready"] is False
    assert none["r_over_l"] == "nan"
    bad = out["bad_sidecar"]
    assert bad["rc"] != 0 and bad["sres_seen"] is False and bad["rejected_sidecar"] is True

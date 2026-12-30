"""Regression tests for the SUBOFF AD geometry-multiplier contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import tensorlbm.suboff_ad as suboff_ad
from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry
from tensorlbm.suboff_fast_cpu import SuboffGrid
from tools.theme_adapp_1230_1750_32_geometry_multiplier_probe import (
    GRADIENT_RTOL,
    INVALID_CASES,
    _valid_float_case,
    run_probe,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = (
    ROOT
    / "docs/theme-adapp-1230-1750-32/theme-adapp-1230-1750-32_baseline.json"
)


def _config(mults: dict) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=4.0,
        n_steps=1,
        device="cpu",
        dtype="float64",
        mults=mults,
        checkpoint=False,
    )


def _geometry(mults: dict) -> SuboffAdGeometry:
    return SuboffAdGeometry(
        SuboffGrid.big(4.0),
        mults,
        epsilon=0.5,
        device="cpu",
        dtype=torch.float64,
    )


@pytest.mark.parametrize(
    "name,mults",
    INVALID_CASES,
    ids=[name for name, _ in INVALID_CASES],
)
def test_config_rejects_invalid_geometry_multipliers(name: str, mults: dict) -> None:
    del name
    with pytest.raises(ValueError):
        _config(mults)


@pytest.mark.parametrize(
    "name,mults",
    INVALID_CASES,
    ids=[name for name, _ in INVALID_CASES],
)
def test_geometry_rejects_invalid_geometry_multipliers(name: str, mults: dict) -> None:
    del name
    with pytest.raises(ValueError):
        _geometry(mults)


def test_invalid_inventory_is_unique_and_covers_the_contract() -> None:
    names = [name for name, _ in INVALID_CASES]
    assert len(names) == len(set(names))
    assert len(names) >= 24
    assert "unknown_key" in names
    assert "collapsed_segment_layout" in names
    assert "sail_off_deck" in names


def test_unknown_key_is_not_silently_ignored() -> None:
    with pytest.raises(ValueError, match="unknown"):
        _config({"l_over_d_mul": 1.05})
    with pytest.raises(ValueError, match="unknown"):
        _geometry({"l_over_d_mul": 1.05})


def test_invalid_config_fails_before_grid_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_grid(*args, **kwargs):
        del args, kwargs
        raise AssertionError("grid allocation must not be reached")

    monkeypatch.setattr(suboff_ad.SuboffGrid, "big", fail_grid)
    with pytest.raises(ValueError):
        _config({"l_over_d_mult": 0.0})


def test_config_copies_the_validated_mapping() -> None:
    mults = {"l_over_d_mult": 1.05}
    cfg = _config(mults)
    mults["l_over_d_mult"] = 0.0
    assert cfg.mults == {"l_over_d_mult": 1.05}


def test_geometry_copies_the_validated_mapping() -> None:
    mults = {"l_over_d_mult": 1.05}
    geom = _geometry(mults)
    mults["l_over_d_mult"] = 0.0
    assert float(geom.params.l_over_d_mult.detach()) == pytest.approx(1.05)


def test_valid_float_micro_case_is_bitwise_unchanged() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert _valid_float_case() == baseline["valid_float"]


def test_valid_tensor_multiplier_keeps_full_chain_ad_fd_accuracy() -> None:
    result = run_probe()
    gradient = result["tensor_l_over_d_gradient"]
    assert gradient["finite"] is True
    assert gradient["nonzero_reference"] is True
    assert gradient["relative_error"] <= GRADIENT_RTOL


def test_probe_integration_rejects_every_invalid_case() -> None:
    result = run_probe()
    assert result["summary"] == {
        "invalid_case_count": 50,
        "config_accepted": 0,
        "geometry_accepted": 0,
        "config_value_error_rejected": 50,
        "geometry_value_error_rejected": 50,
        "valid_float_finite": True,
        "gradient_passed": True,
        "passed": True,
    }

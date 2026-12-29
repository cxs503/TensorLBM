#!/usr/bin/env python3
"""Tests for the X97 wall-law friction delivery map and archive inversion."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x97_wall_law_delivery_map as x97

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X97_wall_law_delivery_map.json"


@pytest.fixture(scope="module")
def audit() -> dict:
    return x97.run_audit(root=ROOT)


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Conventions and ITTC line
# --------------------------------------------------------------------------- #
def test_re_convention_drift_is_quantified() -> None:
    re_frozen = x97.re_from_water_viscosity(x97.NU_WATER_FROZEN)
    re_default = x97.re_from_water_viscosity(x97.NU_WATER_DEFAULT)
    assert abs(re_frozen - 1.1647265e7) / re_frozen < 1e-5
    drift = (re_default - re_frozen) / re_frozen
    assert 0.134 < drift < 0.135
    assert abs(drift - 0.134462) < 1e-5


def test_ittc_values_and_invalid_rejection() -> None:
    cf_anchor = x97.ittc_cf(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN))
    assert abs(cf_anchor - 0.002922083) < 1e-7
    assert abs(x97.ittc_cf(1.0e6) - 0.0046875) < 1e-12
    for bad in (0.0, -1.0, float("nan"), float("inf"), 1.0):
        with pytest.raises(ValueError):
            x97.ittc_cf(bad)


def test_wall_viscosity_and_invalid_kwargs() -> None:
    nu = x97.wall_lattice_viscosity(1.1647265e7, 120.0)
    assert abs(nu - 0.06 * 120.0 / 1.1647265e7) < 1e-18
    with pytest.raises(ValueError):
        x97.wall_lattice_viscosity(-1.0, 120.0)
    with pytest.raises(ValueError):
        x97.wall_lattice_viscosity(1.0e7, 0.0)
    with pytest.raises(ValueError):
        x97.production_u_tau("unknown", nu, 0.5, 0.054)
    with pytest.raises(ValueError):
        x97.production_u_tau("log", 0.0, 0.5, 0.054)
    with pytest.raises(ValueError):
        x97.production_u_tau("log", nu, -0.5, 0.054)
    with pytest.raises(ValueError):
        x97.production_u_tau("log", nu, 0.5, 0.0)


# --------------------------------------------------------------------------- #
# Production inversion vs independent Decimal solver
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", x97.LAWS)
def test_production_matches_reference_at_anchor(law: str) -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    u_tan = 0.9 * x97.LATTICE_SPEED
    prod = x97.production_u_tau(law, nu, 0.5, u_tan)
    ref = x97.reference_u_tau(law, nu, 0.5, u_tan)
    assert abs(prod - ref) / ref <= 1e-9


@pytest.mark.parametrize("law", ("musker", "reichardt", "gradient"))
def test_production_matches_reference_low_reynolds_branch(law: str) -> None:
    nu = x97.wall_lattice_viscosity(1.0e5, 120.0)
    u_tan = 0.9 * x97.LATTICE_SPEED
    prod = x97.production_u_tau(law, nu, 1.0, u_tan)
    ref = x97.reference_u_tau(law, nu, 1.0, u_tan)
    assert abs(prod - ref) / ref <= 1e-9


def test_log_law_fixed_point_identity() -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    y = 0.5
    u_tan = 0.9 * x97.LATTICE_SPEED
    u_tau = x97.production_u_tau("log", nu, y, u_tan)
    y_plus = y * u_tau / nu
    reconstructed = u_tau * (math.log(y_plus) / x97.KAPPA + x97.B_LOG)
    assert abs(reconstructed - u_tan) / u_tan <= 1e-9


def test_gradient_closed_form_and_hybrid_branch() -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    u_tan = 0.9 * x97.LATTICE_SPEED
    u_tau_gradient = x97.production_u_tau("gradient", nu, 0.5, u_tan)
    assert abs(u_tau_gradient - math.sqrt(nu * u_tan / 0.5)) <= 1e-15
    u_tau_log = x97.production_u_tau("log", nu, 0.5, u_tan)
    u_tau_hybrid = x97.production_u_tau("hybrid", nu, 0.5, u_tan)
    assert u_tau_hybrid == u_tau_log


# --------------------------------------------------------------------------- #
# Map monotonicity, sensitivity and inversion
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", x97.ANCHOR_LAWS)
def test_map_is_monotone_in_velocity_and_distance(law: str) -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    low = x97.production_cf(law, 0.7, nu, 0.5)
    high = x97.production_cf(law, 0.9, nu, 0.5)
    assert high > low
    near = x97.production_cf(law, 0.9, nu, 0.5)
    far = x97.production_cf(law, 0.9, nu, 1.5)
    assert far < near


@pytest.mark.parametrize("law", x97.ANCHOR_LAWS)
def test_u_plus_roundtrip_recovers_sampled_velocity(law: str) -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    y = 0.5
    u_tan = 0.9 * x97.LATTICE_SPEED
    u_tau = x97.production_u_tau(law, nu, y, u_tan)
    y_plus = y * u_tau / nu
    recovered = u_tau * x97.u_plus_from_y_plus(law, y_plus)
    assert abs(recovered - u_tan) / u_tan <= 1e-9


def test_required_velocity_hits_target_friction() -> None:
    re_frozen = x97.re_from_water_viscosity(x97.NU_WATER_FROZEN)
    nu = x97.wall_lattice_viscosity(re_frozen, 120.0)
    cf_target = x97.ittc_cf(re_frozen)
    point = x97.solve_u_tan_for_cf("log", cf_target, nu, 0.5)
    achieved = x97.production_cf("log", point["u_over_U"], nu, 0.5)
    assert abs(achieved - cf_target) / cf_target <= 1e-6
    assert point["y_plus"] > 1500.0
    assert point["in_band_30_1000"] is False


def test_local_exponent_matches_finite_difference() -> None:
    nu = x97.wall_lattice_viscosity(x97.re_from_water_viscosity(x97.NU_WATER_FROZEN), 120.0)
    exponent = x97.local_exponent("log", nu, 0.5, 0.89)
    assert 1.6 < exponent < 2.2
    delta = 1e-3
    ratio = x97.production_cf("log", 0.89 + delta, nu, 0.5) / x97.production_cf(
        "log", 0.89 - delta, nu, 0.5
    )
    numeric = math.log(ratio) / math.log((0.89 + delta) / (0.89 - delta))
    assert abs(exponent - numeric) / abs(numeric) < 0.15


# --------------------------------------------------------------------------- #
# Archive parsing and audit
# --------------------------------------------------------------------------- #
def _synthetic_document() -> dict:
    return {
        "schema": "synthetic",
        "physical_reynolds": 1.0e6,
        "wall_lattice_viscosity": 1.536e-5,
        "finest_hull_length_cells": 256.0,
        "wall_exchange": {
            "u_tau_mean": 0.0028813735116273165,
            "y_plus_mean": 562.7682495117188,
            "wall_distance_mean": 3.0,
            "y_plus_summary": {"in_range_fraction": 1.0, "admitted": True},
        },
    }


def test_parse_wall_exchange_record_accepts_valid_and_rejects_malformed() -> None:
    record = x97.parse_wall_exchange_record(_synthetic_document())
    assert record is not None
    assert record["wall_lattice_viscosity"] == 1.536e-5
    assert record["admitted"] is True
    assert x97.parse_wall_exchange_record({"schema": "empty"}) is None
    legacy = {"wall_exchange": {"samples": 1, "mean_y_plus": 10.0}}
    assert x97.parse_wall_exchange_record(legacy) is None
    for bad in (
        "not a dict",
        {"wall_exchange": {"u_tau_mean": 0.002}},
        {"wall_exchange": {"u_tau_mean": -1.0, "y_plus_mean": 1.0, "wall_distance_mean": 1.0},
         "wall_lattice_viscosity": 1.0},
        {"wall_exchange": {"u_tau_mean": 0.002, "y_plus_mean": 1.0, "wall_distance_mean": 1.0},
         "wall_lattice_viscosity": 0.0},
        {"wall_exchange": {"u_tau_mean": float("nan"), "y_plus_mean": 1.0,
                           "wall_distance_mean": 1.0}, "wall_lattice_viscosity": 1.0},
    ):
        with pytest.raises(ValueError):
            x97.parse_wall_exchange_record(bad)  # type: ignore[arg-type]


def test_scan_inventory_and_re_conventions() -> None:
    inventory = x97.scan_wall_audit_inventory(ROOT)
    assert len(inventory["records"]) >= 6
    assert len(inventory["legacy_documents"]) >= 4
    for record in inventory["records"]:
        assert record["u_tau_mean"] > 0.0
        assert record["wall_lattice_viscosity"] > 0.0
        assert record["source_path"].startswith("docs/evidence/")
    conventions = x97.scan_re_conventions(ROOT)
    assert conventions["n_files_drifted"] >= 8
    assert conventions["n_files_frozen"] >= 10
    assert 13.4 < conventions["relative_drift_pct"] < 13.5
    assert conventions["ittc_cf_shift_pct"] < -2.0
    assert conventions["ittc_cf_shift_pct"] > -2.3


def test_audit_verdicts_and_key_numbers(audit: dict) -> None:
    verdicts = {v["id"]: v for v in audit["verdicts"]}
    assert verdicts["V2_ANCHOR_0P9U_DELIVERS_ITTC"]["pass"] is True
    assert verdicts["V3_SENSITIVITY_EXPONENT"]["pass"] is True
    assert verdicts["V4_WINDOW_HALF_WIDTH"]["pass"] is True
    assert verdicts["V7_YPLUS_REPRODUCTION"]["pass"] is True
    assert verdicts["V8_ARCHIVE_COVERAGE"]["pass"] is True
    assert verdicts["V9_RE_DRIFT_PREVALENCE"]["pass"] is True
    assert verdicts["V10_MONOTONE_VELOCITY"]["pass"] is True
    validation = audit["production_validation"]
    assert validation["max_rel_diff"] <= 2e-7
    assert validation["max_rel_diff_above_y_plus_30"] <= 1e-9
    assert audit["archive_inversion"]["max_y_plus_rel_diff"] <= 0.02
    assert audit["archive_inversion"]["n_records"] >= 6
    for record in audit["archive_inversion"]["records"]:
        musker = record["laws"]["musker"]
        if "cf_error_from_map_pct" in musker:
            assert abs(musker["map_residual_pct"]) <= 0.2


def test_committed_evidence_is_consistent_with_fresh_audit(
    audit: dict, committed: dict
) -> None:
    assert committed["schema"] == audit["schema"]
    assert committed["verdicts"] == audit["verdicts"]
    assert committed["production_validation"]["max_rel_diff"] == pytest.approx(
        audit["production_validation"]["max_rel_diff"], rel=1e-12
    )
    assert committed["archive_inversion"]["n_records"] == audit["archive_inversion"]["n_records"]
    assert committed["re_convention_audit"]["n_files_drifted"] == audit[
        "re_convention_audit"
    ]["n_files_drifted"]


def test_check_mode_detects_mismatch_and_accepts_committed(tmp_path: Path) -> None:
    result = x97.check_against_saved(ROOT, EVIDENCE, tol=1e-9)
    assert result["passed"] is True, result["problems"][:3]
    tampered = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    tampered["ittc"]["cf_at_frozen_re"] += 1e-4
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    bad = x97.check_against_saved(ROOT, bad_path, tol=1e-9)
    assert bad["passed"] is False
    assert any("cf_at_frozen_re" in p for p in bad["problems"])


def test_main_writes_markdown_with_required_sections(tmp_path: Path) -> None:
    json_out = tmp_path / "x97.json"
    md_out = tmp_path / "x97.md"
    code = x97.main(["--json", str(json_out), "--markdown", str(md_out)])
    assert code == 0
    text = md_out.read_text(encoding="utf-8")
    for heading in (
        "## 1. Frozen conventions",
        "## 2. Production vs independent high-precision inversion",
        "## 3. Anchor delivery map",
        "## 4. Archived wall-audit inversion",
        "## 5. Reynolds-convention audit",
        "## 6. Predeclared verdicts",
        "## 7. Scope and limits",
    ):
        assert heading in text
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["resources"]["solver_steps"] == 0

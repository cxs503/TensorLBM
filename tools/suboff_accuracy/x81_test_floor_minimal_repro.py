"""Tests for the X81 viscosity-floor minimal reproduction tool.

Every test either pins a closed-form number, exercises a rejection path of the
stationarity triple, or checks that the independent recomputation detects a
tampered evidence document.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).with_name("x81_floor_minimal_repro.py")
SPEC = importlib.util.spec_from_file_location("x81_floor_minimal_repro", TOOL)
assert SPEC and SPEC.loader
x81 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x81)

REPO_ROOT = TOOL.parents[2]
GRID = x81.GRID
FTT = x81.flow_through_steps(GRID)
BLOCK = int(math.floor(FTT))
WARM = int(GRID["warmup_steps"])
N_SAMPLES = int(GRID["steps"]) - WARM
N_BLOCKS = N_SAMPLES // BLOCK

# exact two-sided 95% Student-t critical values
T_EXACT = {7: 2.3646242516, 8: 2.3060041352, 10: 2.2281388520, 20: 2.0859634473, 30: 2.0422724563, 60: 2.0002978210, 120: 1.9799304076}


def block_series(block_values: list[float], block_steps: int = BLOCK) -> np.ndarray:
    """Per-sample series whose complete blocks have the given means."""
    return np.repeat(np.asarray(block_values, dtype=np.float64), block_steps)


def check(values, total_steps: int, warmup: int = WARM) -> dict:
    return x81.protocol_stationarity(values, total_steps, warmup, FTT)


def test_ittc_cf_exact_points() -> None:
    assert x81.ittc_cf(1.0e3) == pytest.approx(0.075, rel=1e-15)
    assert x81.ittc_cf(1.0e4) == pytest.approx(0.01875, rel=1e-15)
    assert x81.ittc_cf(1.0e6) == pytest.approx(0.0046875, rel=1e-15)
    assert x81.ittc_cf(1.0e8) == pytest.approx(0.075 / 36.0, rel=1e-15)


def test_ittc_cf_matches_in_repo_anchor() -> None:
    anchor = x81.load_anchor(REPO_ROOT)
    data = json.loads((REPO_ROOT / x81.ANCHOR_RELATIVE_PATH).read_text(encoding="utf-8"))
    point = next(p for p in data["anchor_points"] if p["id"] == x81.ANCHOR_ID)
    assert x81.ittc_cf(anchor["reynolds"]) == pytest.approx(float(point["C_F"]["value"]), rel=1e-9)
    # the in-repo anchor is the frozen main anchor of the shared protocol
    assert round(anchor["ct"], 6) == 0.003142
    assert anchor["reynolds"] == pytest.approx(1.1647e7, rel=1e-4)


def test_ittc_cf_rejects_invalid() -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf"), 100.0):
        with pytest.raises(ValueError):
            x81.ittc_cf(bad)


def test_implied_reynolds_inverts_ittc() -> None:
    for reynolds in (1.0e3, 2400.0, 1.0e5, 1.1647e7):
        ct = x81.ONE_PLUS_K * x81.ittc_cf(reynolds)
        assert x81.implied_reynolds(ct) == pytest.approx(reynolds, rel=1e-12)
    for bad in (0.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            x81.implied_reynolds(bad)


def test_t_quantile_is_conservative_and_accurate() -> None:
    for dof, exact in T_EXACT.items():
        value = x81.t_quantile_975(dof)
        assert value >= exact, f"dof={dof} interval would be too narrow"
        assert value == pytest.approx(exact, rel=1e-3)


def test_t_quantile_rejects_invalid() -> None:
    for bad in (0, -3, 1.5, True, "7"):
        with pytest.raises(ValueError):
            x81.t_quantile_975(bad)  # type: ignore[arg-type]


def test_stationary_series_passes() -> None:
    rng = np.random.default_rng(7)
    values = 0.05 + 2e-5 * rng.standard_normal(N_SAMPLES)
    result = check(values, WARM + N_SAMPLES)
    assert result["stationary"] is True
    assert result["valid"] is True
    assert result["failed"] is None
    assert result["n_blocks"] == N_BLOCKS >= 8
    assert result["window_samples"] == N_BLOCKS * BLOCK
    assert result["warmup_ftt"] >= 2.0
    assert result["sample_fraction"] >= 0.20
    assert result["half_window_diff_pct"] <= 2.0
    assert result["trend_pct"] <= 1.0
    assert result["ci95_pct"] <= 1.0


def test_linear_drift_is_rejected() -> None:
    x = np.arange(N_SAMPLES, dtype=np.float64)
    values = 0.05 * (1.0 + 0.02 * x / N_SAMPLES)
    result = check(values, WARM + N_SAMPLES)
    assert result["stationary"] is False
    assert result["failed"] == "trend"
    assert result["trend_pct"] > 1.0


def test_half_window_step_is_rejected() -> None:
    values = block_series([0.050] * 4 + [0.052] * 4)
    result = check(values, WARM + len(values))
    assert result["stationary"] is False
    assert result["failed"] == "half_window"
    assert result["half_window_diff_pct"] > 2.0


def test_large_block_noise_is_rejected() -> None:
    base = 0.05
    values = block_series([base * 1.03, base * 0.97, base * 1.03, base * 0.97, base, base, base, base])
    result = check(values, WARM + len(values))
    assert result["half_window_diff_pct"] <= 2.0
    assert result["trend_pct"] <= 1.0
    assert result["stationary"] is False
    assert result["failed"] == "ci95"
    assert result["ci95_pct"] > 1.0


def test_fewer_than_eight_blocks_is_rejected() -> None:
    values = block_series([0.05] * 7)
    result = check(values, WARM + len(values))
    assert result["stationary"] is False
    assert result["valid"] is False
    assert result["n_blocks"] == 7
    assert "eight" in result["note"]


def test_short_warmup_is_rejected() -> None:
    warmup = 600
    values = block_series([0.05] * 8)
    result = check(values, warmup + len(values), warmup)
    assert result["stationary"] is False
    assert result["failed"] is None
    assert "warmup" in result["note"]
    assert result["warmup_ftt"] < 2.0


def test_small_sample_fraction_is_rejected() -> None:
    warmup = 5 * WARM
    values = block_series([0.05] * 8)
    result = check(values, warmup + len(values), warmup)
    assert result["stationary"] is False
    assert "20%" in result["note"]
    assert result["sample_fraction"] < 0.20


def test_non_finite_samples_are_rejected() -> None:
    values = block_series([0.05] * 8).copy()
    values[100] = float("nan")
    result = check(values, WARM + len(values))
    assert result["stationary"] is False
    assert result["valid"] is False
    assert result["note"] == "non-finite samples"


def test_length_mismatch_is_rejected() -> None:
    values = block_series([0.05] * 8)[:-1]
    result = check(values, WARM + len(values) + 1)
    assert result["stationary"] is False
    assert "length" in result["note"]


def test_incomplete_block_remainder_is_dropped() -> None:
    complete = block_series([0.05] * 8)
    remainder = np.full(300, 0.25)
    full = np.concatenate([complete, remainder])
    result = check(full, WARM + len(full))
    baseline = check(complete, WARM + len(complete))
    assert result["stationary"] is True
    assert result["mean"] == pytest.approx(baseline["mean"], rel=1e-12)
    assert result["half_window_diff_pct"] == pytest.approx(baseline["half_window_diff_pct"], rel=1e-12)
    # a naive implementation that keeps the remainder would see a different mean
    assert abs(float(np.mean(full)) - baseline["mean"]) > 1e-3


def test_reference_implementation_matches_numpy() -> None:
    rng = np.random.default_rng(11)
    x = np.arange(N_SAMPLES, dtype=np.float64)
    values = 0.05 * (1.0 + 0.004 * x / N_SAMPLES) + 3e-4 * rng.standard_normal(N_SAMPLES)
    total = WARM + N_SAMPLES
    fast = x81.protocol_stationarity(values, total, WARM, FTT)
    slow = x81.protocol_stationarity_reference(values.tolist(), total, WARM, FTT)
    for key in ("valid", "stationary", "failed", "n_blocks", "window_samples", "note"):
        assert fast[key] == slow[key], key
    for key in ("warmup_ftt", "sample_fraction", "mean", "half_window_diff_pct", "trend_pct", "trend_half_pct", "ci95_pct"):
        assert fast[key] == pytest.approx(slow[key], rel=1e-9, abs=1e-15), key
    for left, right in zip(fast["block_means"], slow["block_means"]):
        assert left == pytest.approx(right, rel=1e-12)


def test_reference_implementation_rejects_like_numpy() -> None:
    cases = [
        (block_series([0.05] * 7), WARM, "eight"),
        (block_series([0.05] * 8), 600, "warmup"),
    ]
    for values, warmup, fragment in cases:
        total = warmup + len(values)
        fast = x81.protocol_stationarity(values, total, warmup, FTT)
        slow = x81.protocol_stationarity_reference(values.tolist(), total, warmup, FTT)
        assert fast["stationary"] is slow["stationary"] is False
        assert fast["valid"] is slow["valid"] is False
        assert fragment in fast["note"] and fragment in slow["note"]
    inf_values = block_series([0.05] * 8).copy()
    inf_values[5] = float("inf")
    fast = x81.protocol_stationarity(inf_values, WARM + len(inf_values), WARM, FTT)
    slow = x81.protocol_stationarity_reference(inf_values.tolist(), WARM + len(inf_values), WARM, FTT)
    assert fast["note"] == slow["note"] == "non-finite samples"


def synthetic_raw(
    run_id: str,
    *,
    wall_law: str = "musker",
    wall_mode: str = "wall_model_slip",
    resolved_reynolds: float = 2400.0,
    base: float = 0.05,
    noise: float = 2e-5,
    drift: float = 0.0,
    fric: float = 0.0026,
    seed: int = 0,
    grid: dict | None = None,
) -> dict:
    """Raw case with a synthetic but protocol-shaped force history."""
    grid = grid or GRID
    warm = int(grid["warmup_steps"])
    total = int(grid["steps"])
    n = total - warm
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=np.float64)
    cv = base * (1.0 + drift * x / n) + noise * rng.standard_normal(n)
    anchor = x81.load_anchor(REPO_ROOT)
    nu = x81.collision_viscosity(grid, resolved_reynolds)
    return {
        "schema": x81.RAW_SCHEMA,
        "run_id": run_id,
        "wall_law": wall_law,
        "wall_mode": wall_mode,
        "resolved_reynolds": float(resolved_reynolds),
        "collision_nu": nu,
        "wall_nu": float(grid["lattice_speed"]) * float(grid["hull_length"]) / anchor["reynolds"],
        "tau": 0.5 + 3.0 * nu,
        "reference_area_lu2": 126.30594035397053,
        "steps": total,
        "warmup_steps": warm,
        "elapsed_s": 1.0,
        "threads": 1,
        "versions": {"python": "3.12.3", "torch": "2.12.1"},
        "overrides": {},
        "steps_completed": total,
        "diverged_at_step": None,
        "finite": True,
        "maximum_positivity_limited_fraction": 0.0,
        "wall_stress_applicability": {
            "samples": 0,
            "y_plus_min": None,
            "y_plus_mean": None,
            "y_plus_max": None,
            "maximum_rejected_fraction": 0.0,
        },
        "runner_stationarity": None,
        "runner_summary": {
            "Ct_cv": float(np.mean(cv)),
            "Ct_fric": fric,
            "Ct_wall_total": 0.1,
            "observer_difference_pct": 0.0,
        },
        "series": {
            "step": list(range(warm + 1, total + 1)),
            "ct_cv": cv.tolist(),
            "ct_fric": [fric] * n,
            "ct_wall_total": [0.1] * n,
            "ct_cv_import": (cv / 2.0).tolist(),
            "ct_cv_change": (-cv / 2.0).tolist(),
        },
    }


def write_ladder(tmp_path: Path, overrides: dict | None = None, grid: dict | None = None, skip: tuple = ()) -> Path:
    """Write the six raw cases; ``overrides`` maps run_id -> keyword arguments."""
    overrides = overrides or {}
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for index, spec in enumerate(x81.LADDER):
        if spec["run_id"] in skip:
            continue
        kwargs = dict(seed=index)
        kwargs.update(overrides.get(spec["run_id"], {}))
        raw = synthetic_raw(
            spec["run_id"],
            wall_law=spec["wall_law"],
            wall_mode=spec["wall_mode"],
            resolved_reynolds=spec["resolved_reynolds"],
            grid=grid,
            **kwargs,
        )
        (raw_dir / (spec["run_id"] + ".json")).write_text(json.dumps(raw), encoding="utf-8")
    return raw_dir


CONFIRMED = {
    "x81_nu1e-3_musker": {"base": 0.060},
    "x81_nu5e-4_musker": {"base": 0.045},
    "x81_nu2.5e-4_musker": {"base": 0.036},
    "x81_nu5e-4_log": {"base": 0.046},
    "x81_nu1e-3_stationary": {"base": 0.060},
    "x81_nu5e-4_stationary": {"base": 0.045},
}


def confirmed_evidence(tmp_path: Path) -> dict:
    return x81.build_evidence(write_ladder(tmp_path, CONFIRMED), REPO_ROOT, "2026-01-01T00:00:00Z")


def test_period2_amplitude() -> None:
    n = np.arange(400)
    values = 0.3 + 0.05 * ((-1.0) ** n)
    assert x81.period2_amplitude(values) == pytest.approx(0.1, rel=1e-12)
    assert x81.period2_amplitude_reference(values.tolist()) == pytest.approx(0.1, rel=1e-12)
    assert x81.period2_amplitude(np.full(400, 0.3)) == pytest.approx(0.0, abs=1e-15)
    assert x81.period2_amplitude_reference([0.3] * 401) == pytest.approx(0.6 / 401, rel=1e-12)
    assert math.isnan(x81.period2_amplitude([]))
    assert math.isnan(x81.period2_amplitude_reference([]))


def test_period2_diagnostic_in_summary(tmp_path: Path) -> None:
    raw = synthetic_raw("x81_nu5e-4_musker", base=0.045, noise=0.0)
    n = len(raw["series"]["ct_cv"])
    alternating = 0.02 * ((-1.0) ** np.arange(n))
    for key, scale in (("ct_cv", 1.0), ("ct_cv_import", 0.5), ("ct_cv_change", -0.5)):
        raw["series"][key] = (np.asarray(raw["series"][key]) + scale * alternating).tolist()
    summary = x81.summarize_case(raw, GRID)
    assert summary["period2"]["ct_cv"] == pytest.approx([0.04] * 4, rel=1e-9)
    assert summary["period2"]["ct_cv_import"] == pytest.approx([0.02] * 4, rel=1e-9)
    assert summary["period2"]["ct_fric"] == pytest.approx([0.0] * 4, abs=1e-15)
    assert summary["period2_leakage_bound"] == pytest.approx(0.04 / BLOCK, rel=1e-9)
    case = {
        "run_id": raw["run_id"],
        "steps": raw["steps"],
        "warmup_steps": raw["warmup_steps"],
        "resolved_reynolds": raw["resolved_reynolds"],
        "series": raw["series"],
    }
    reference = x81.summarize_case_reference(case, GRID)
    for key in ("ct_cv", "ct_cv_import", "ct_cv_change", "ct_fric"):
        assert summary["period2"][key] == pytest.approx(reference["period2"][key], rel=1e-9, abs=1e-15)


def test_probe_variants_are_valid_runner_options() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    runner = pytest.importorskip("tensorlbm.suboff_wallmodel_les_runner")
    anchor = x81.load_anchor(REPO_ROOT)
    spec = {"run_id": "x81_probe_baseline", "resolved_reynolds": 2400.0, "wall_law": "musker", "wall_mode": "wall_model_slip"}
    names = [variant["name"] for variant in x81.PROBE_VARIANTS]
    assert names[0] == "baseline" and len(set(names)) == len(names) == 8
    assert x81.PROBE_VARIANTS[0]["overrides"] == {}
    for variant in x81.PROBE_VARIANTS:
        config = x81.build_config(spec, GRID, anchor, variant["overrides"])
        assert isinstance(config, runner.SuboffWallModelLesConfig)
        for key, value in variant["overrides"].items():
            assert getattr(config, key) == value
    with pytest.raises(ValueError):
        x81.build_config(spec, GRID, anchor, {"not_a_runner_option": 1})


def test_summarize_probe_applies_candidate_rule() -> None:
    def variant(name, blocks, finite=True, diverged=None):
        return {
            "name": name,
            "overrides": {},
            "p2_cv_blocks": blocks,
            "mean_cv_blocks": [0.05] * len(blocks),
            "steps_completed": 2000,
            "diverged_at_step": diverged,
            "finite": finite,
            "elapsed_s": 1.0,
        }

    probe = {
        "schema": x81.SCHEMA + "/probe/v1",
        "probe_steps": 2000,
        "probe_block": 200,
        "resolved_reynolds": 2400.0,
        "variants": [
            variant("baseline", [0.1, 1.0, 2.0]),
            variant("kernel_cumulant", [0.01, 0.02, 0.05]),
            variant("guo_off", [1.0, 2.0, 3.0]),
            variant("kernel_mrt", [0.1, 0.2, 0.4], finite=False, diverged=1500),
            dict(variant("guo_off", []), crashed=True, finite=False, steps_completed=0),
        ],
    }
    summary = x81.summarize_probe(probe)
    assert summary["baseline_p2_final"] == 2.0
    rows = {row["name"]: row for row in summary["rows"]}
    assert rows["kernel_cumulant"]["candidate"] is True
    assert rows["kernel_cumulant"]["p2_final_over_baseline"] == pytest.approx(0.025)
    assert rows["guo_off"]["candidate"] is False
    assert rows["kernel_mrt"]["candidate"] is False and rows["kernel_mrt"]["finite"] is False
    assert rows["baseline"]["candidate"] is False
    assert rows["baseline"]["status"] == "completed"
    assert rows["kernel_mrt"]["status"] == "diverged at step 1500"
    assert rows["guo_off"]["status"] == "crashed"
    assert rows["guo_off"]["p2_final"] is None
    assert summary["candidates"] == ["kernel_cumulant"]
    text = x81.render_probe_markdown(summary)
    assert "kernel_cumulant" in text and "exploratory" in text
    assert x81.summarize_probe({"variants": []})["candidates"] == []


def test_flow_through_and_grid_protocol() -> None:
    assert FTT == pytest.approx(20.0 / 0.06, rel=1e-15)
    assert WARM / FTT >= 2.0
    assert N_BLOCKS >= 8
    assert (N_BLOCKS * BLOCK) / GRID["steps"] >= 0.20


def test_collision_viscosity_ladder() -> None:
    expected = {
        "x81_nu1e-3_musker": 1.0e-3,
        "x81_nu5e-4_musker": 5.0e-4,
        "x81_nu2.5e-4_musker": 2.5e-4,
        "x81_nu5e-4_log": 5.0e-4,
        "x81_nu1e-3_stationary": 1.0e-3,
        "x81_nu5e-4_stationary": 5.0e-4,
    }
    for spec in x81.LADDER:
        nu = x81.collision_viscosity(GRID, spec["resolved_reynolds"])
        assert nu == pytest.approx(expected[spec["run_id"]], rel=1e-12)
        assert 0.5 + 3.0 * nu > 0.5
    with pytest.raises(ValueError):
        x81.collision_viscosity(GRID, 0.0)


def test_anchor_collision_viscosity_bound(tmp_path: Path) -> None:
    anchor = x81.load_anchor(REPO_ROOT)
    bound = x81.anchor_collision_viscosity(GRID, anchor["reynolds"])
    assert bound == pytest.approx(0.06 * 20.0 / anchor["reynolds"], rel=1e-15)
    assert bound == pytest.approx(1.0303e-7, rel=1e-3)
    # at this viscosity the bulk-flow Reynolds number is the anchor value by definition
    assert x81.collision_viscosity(GRID, 0.06 * 20.0 / bound) == pytest.approx(bound, rel=1e-9)
    with pytest.raises(ValueError):
        x81.anchor_collision_viscosity(GRID, 0.0)
    evidence = confirmed_evidence(tmp_path)
    stored = evidence["anchor_bound"]
    assert stored["collision_nu_at_anchor_re"] == pytest.approx(bound, rel=1e-12)
    assert stored["tau_minus_half_at_anchor_re"] == pytest.approx(3.0 * bound, rel=1e-12)
    assert stored["floor_over_bound"]["x81_nu1e-3_musker"] == pytest.approx(1.0e-3 / bound, rel=1e-9)
    assert stored["floor_over_bound"]["x81_nu1e-3_musker"] > 5.0e3
    assert x81.check_evidence(evidence, REPO_ROOT) == []
    import copy

    tampered = copy.deepcopy(evidence)
    tampered["anchor_bound"]["floor_over_bound"]["x81_nu1e-3_musker"] *= 0.5
    assert any("floor_over_bound" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))


def test_ladder_shape() -> None:
    assert len(x81.LADDER) == 6
    by_id = {spec["run_id"]: spec for spec in x81.LADDER}
    assert len(by_id) == 6
    assert [by_id[run]["wall_law"] for run in x81.MUSKER_RUNS] == ["musker"] * 3
    assert by_id[x81.LOG_RUN]["wall_law"] == "log"
    assert by_id[x81.LOG_RUN]["resolved_reynolds"] == by_id["x81_nu5e-4_musker"]["resolved_reynolds"]
    for control in x81.CONTROL_RUNS:
        assert by_id[control]["wall_mode"] == "stationary"
    assert [by_id[run]["resolved_reynolds"] for run in x81.CONTROL_RUNS] == [
        by_id[run]["resolved_reynolds"] for run in x81.MUSKER_RUNS[:2]
    ]


def test_build_config_uses_bare_hull_anchor_reference() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    runner = pytest.importorskip("tensorlbm.suboff_wallmodel_les_runner")
    anchor = x81.load_anchor(REPO_ROOT)
    default = runner.SuboffWallModelLesConfig()
    config = x81.build_config(x81.LADDER[0], GRID, anchor)
    assert config.hull_type == "BARE_HULL"
    assert config.mesh_source == "suboff"
    assert config.device == "cpu"
    assert config.ct_reference == pytest.approx(anchor["ct"], rel=1e-15)
    assert config.ct_reference != default.ct_reference  # the appended-hull default must not leak in
    assert config.reynolds == pytest.approx(anchor["reynolds"], rel=1e-15)
    assert config.resolved_reynolds == 1200.0
    assert config.tau == pytest.approx(0.5 + 3.0e-3, rel=1e-12)
    assert config.wall_nu == pytest.approx(0.06 * 20.0 / anchor["reynolds"], rel=1e-12)
    assert config.wall_law == "musker" and config.wall_mode == "wall_model_slip"


def test_evaluate_confirms_hypothesis(tmp_path: Path) -> None:
    evidence = confirmed_evidence(tmp_path)
    evaluation = evidence["evaluation"]
    assert evaluation["overall"] == "confirmed"
    assert all(
        item["status"] == "confirmed" for item in evaluation["predictions"] if not item["key"].startswith("D")
    )
    assert evaluation["r_floor"] == pytest.approx(0.060 / 0.045, rel=1e-3)
    assert evaluation["control_ratio"] == pytest.approx(1.0, rel=1e-3)
    assert evaluation["fric_spread_pct"] == pytest.approx(0.0, abs=1e-9)
    assert evaluation["r_bulk"] == pytest.approx((0.060 - 0.0026) / (0.045 - 0.0026), rel=1e-3)
    assert 0.9 < evaluation["bulk_share_min"] <= evaluation["bulk_share_max"] < 1.0
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    assert statuses["D1"] == "consistent"
    assert statuses["D2"] == "informative"
    assert x81.check_evidence(evidence, REPO_ROOT) == []
    assert all(case["summary"]["stationarity"]["stationary"] for case in evidence["cases"])


def test_evaluate_falsifies_on_large_swing(tmp_path: Path) -> None:
    overrides = {
        "x81_nu1e-3_musker": {"base": 0.19},
        "x81_nu5e-4_musker": {"base": 0.010},
        "x81_nu2.5e-4_musker": {"base": 0.008},
        "x81_nu5e-4_log": {"base": 0.0105},
        "x81_nu1e-3_stationary": {"base": 0.19},
        "x81_nu5e-4_stationary": {"base": 0.010},
    }
    evaluation = x81.build_evidence(write_ladder(tmp_path, overrides), REPO_ROOT)["evaluation"]
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    assert statuses["P2"] == "falsified"
    assert evaluation["r_floor"] > 10.0
    assert evaluation["overall"] == "falsified"


def test_evaluate_falsifies_on_friction_spread(tmp_path: Path) -> None:
    overrides = {key: dict(value) for key, value in CONFIRMED.items()}
    overrides["x81_nu1e-3_musker"]["fric"] = 0.0026
    overrides["x81_nu5e-4_musker"]["fric"] = 0.0030
    overrides["x81_nu2.5e-4_musker"]["fric"] = 0.0034
    evaluation = x81.build_evidence(write_ladder(tmp_path, overrides), REPO_ROOT)["evaluation"]
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    assert statuses["P3"] == "falsified"
    assert evaluation["fric_spread_pct"] > 5.0
    assert evaluation["overall"] == "falsified"


def test_evaluate_falsifies_on_control_ratio(tmp_path: Path) -> None:
    overrides = {key: dict(value) for key, value in CONFIRMED.items()}
    overrides["x81_nu5e-4_stationary"]["base"] = 0.015
    evaluation = x81.build_evidence(write_ladder(tmp_path, overrides), REPO_ROOT)["evaluation"]
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    assert statuses["P6"] == "falsified"
    assert statuses["P2"] == "confirmed"
    assert evaluation["control_ratio"] > 2.0
    assert evaluation["overall"] == "falsified"


def test_evaluate_reports_outside_band_without_falsification(tmp_path: Path) -> None:
    overrides = {key: dict(value) for key, value in CONFIRMED.items()}
    overrides["x81_nu5e-4_musker"]["base"] = 0.015
    overrides["x81_nu5e-4_log"]["base"] = 0.0155
    overrides["x81_nu5e-4_stationary"]["base"] = 0.015
    overrides["x81_nu2.5e-4_musker"]["base"] = 0.012
    evaluation = x81.build_evidence(write_ladder(tmp_path, overrides), REPO_ROOT)["evaluation"]
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    assert statuses["P2"] == "outside_band"
    assert 3.0 < evaluation["r_floor"] < 10.0
    assert evaluation["overall"] == "outside_predicted_band"


def test_evaluate_is_inconclusive_without_stationarity(tmp_path: Path) -> None:
    overrides = {run_id: {"drift": 0.05} for run_id in CONFIRMED}
    evidence = x81.build_evidence(write_ladder(tmp_path, overrides), REPO_ROOT)
    evaluation = evidence["evaluation"]
    assert evaluation["all_nonstationary"] is True
    assert evaluation["overall"] == "inconclusive"
    statuses = {item["key"]: item["status"] for item in evaluation["predictions"]}
    for key in ("P1", "P2", "P4", "P5", "P6", "D1"):
        assert statuses[key] == "inconclusive", key
    assert statuses["D2"] == "informative"
    assert evaluation["r_bulk"] is None
    assert evaluation["r_floor"] is None
    assert evaluation["control_ratio"] is None
    assert x81.check_evidence(evidence, REPO_ROOT) == []


def test_missing_cases_are_reported(tmp_path: Path) -> None:
    raw_dir = write_ladder(tmp_path, CONFIRMED, skip=tuple(spec["run_id"] for spec in x81.LADDER[1:]))
    evidence = x81.build_evidence(raw_dir, REPO_ROOT)
    assert sum(1 for case in evidence["cases"] if case["missing"]) == 5
    assert evidence["evaluation"]["overall"] == "inconclusive"
    assert x81.check_evidence(evidence, REPO_ROOT) == []


def test_diverged_case_is_reported(tmp_path: Path) -> None:
    raw_dir = write_ladder(tmp_path, CONFIRMED)
    path = raw_dir / (x81.LADDER[0]["run_id"] + ".json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    keep = 400
    for key in ("step", "ct_cv", "ct_fric", "ct_wall_total", "ct_cv_import", "ct_cv_change"):
        raw["series"][key] = raw["series"][key][:keep]
    raw["steps_completed"] = int(raw["warmup_steps"]) + keep
    raw["diverged_at_step"] = int(raw["warmup_steps"]) + keep
    raw["finite"] = False
    path.write_text(json.dumps(raw), encoding="utf-8")
    evidence = x81.build_evidence(raw_dir, REPO_ROOT)
    case = evidence["cases"][0]
    assert case["diverged_at_step"] == int(raw["warmup_steps"]) + keep
    assert case["summary"]["stationarity"]["valid"] is False
    assert case["summary"]["stationarity"]["stationary"] is False
    assert case["summary"]["ct"] is None
    assert evidence["evaluation"]["overall"] == "inconclusive"
    problems = x81.check_evidence(evidence, REPO_ROOT)
    assert any("dense" in problem for problem in problems)


def test_parse_overrides() -> None:
    assert x81.parse_overrides(["sponge_width=16", "guo_forcing=false", "collision_kernel=bgk"]) == {
        "sponge_width": 16,
        "guo_forcing": False,
        "collision_kernel": "bgk",
    }
    assert x81.parse_overrides([]) == {}
    for bad in ("no_equals", "=1"):
        with pytest.raises(ValueError):
            x81.parse_overrides([bad])


def test_run_overrides_are_recorded_and_checked(tmp_path: Path) -> None:
    import copy

    raw_dir = write_ladder(tmp_path, CONFIRMED)
    for path in raw_dir.glob("x81_*.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["overrides"] = {"collision_kernel": "bgk"}
        path.write_text(json.dumps(raw), encoding="utf-8")
    evidence = x81.build_evidence(raw_dir, REPO_ROOT, "2026-01-01T00:00:00Z", None, "exploratory ladder")
    assert evidence["label"] == "exploratory ladder"
    assert evidence["run_overrides"] == {"collision_kernel": "bgk"}
    assert all(case["overrides"] == {"collision_kernel": "bgk"} for case in evidence["cases"])
    assert x81.check_evidence(evidence, REPO_ROOT) == []
    tampered = copy.deepcopy(evidence)
    tampered["cases"][2]["overrides"] = {"collision_kernel": "cumulant"}
    assert any("overrides" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))


def test_build_rejects_foreign_step_plan(tmp_path: Path) -> None:
    raw_dir = write_ladder(tmp_path)
    path = raw_dir / (x81.LADDER[0]["run_id"] + ".json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["steps"] = 1234
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        x81.build_evidence(raw_dir, REPO_ROOT)


def test_check_evidence_detects_tampering(tmp_path: Path) -> None:
    import copy

    evidence = confirmed_evidence(tmp_path)
    assert x81.check_evidence(evidence, REPO_ROOT) == []

    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["summary"]["ct"] *= 1.01
    assert any("ct" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))

    tampered = copy.deepcopy(evidence)
    tampered["cases"][1]["series"]["ct_cv"][10] += 1e-3
    assert x81.check_evidence(tampered, REPO_ROOT)

    tampered = copy.deepcopy(evidence)
    tampered["cases"][2]["series"]["ct_cv_import"][5] += 1e-4
    assert any("identity" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))

    # a large series amplitude must not turn the rounding of the stored series into a false alarm
    loud = copy.deepcopy(evidence)
    for key, amplitude in (("ct_cv", 3.0), ("ct_cv_import", 1.5), ("ct_cv_change", -1.5)):
        loud["cases"][0]["series"][key] = [
            value + amplitude * ((-1.0) ** index) for index, value in enumerate(loud["cases"][0]["series"][key])
        ]
    loud["cases"][0]["summary"] = x81.summarize_case(dict(loud["cases"][0], series=loud["cases"][0]["series"]), GRID)
    loud["evaluation"] = x81.evaluate(loud["cases"])
    assert loud["cases"][0]["summary"]["cv_identity_scale"] > 3.0
    assert x81.check_evidence(loud, REPO_ROOT) == []

    tampered = copy.deepcopy(evidence)
    tampered["evaluation"]["overall"] = "falsified"
    assert any("overall" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))

    tampered = copy.deepcopy(evidence)
    tampered["reference"]["ct"] = 0.003667
    assert any("reference/ct" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))

    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["series"]["step"][0] = 0
    assert any("dense" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))

    tampered = copy.deepcopy(evidence)
    tampered["cases"][3]["collision_nu"] = 2.0e-3
    assert any("collision viscosity" in problem for problem in x81.check_evidence(tampered, REPO_ROOT))


def test_check_evidence_flags_protocol_violation(tmp_path: Path) -> None:
    grid = dict(GRID)
    grid["steps"] = 400
    grid["warmup_steps"] = 200
    raw_dir = write_ladder(tmp_path, CONFIRMED, grid=grid)
    evidence = x81.build_evidence(raw_dir, REPO_ROOT, grid=grid)
    problems = x81.check_evidence(evidence, REPO_ROOT)
    assert any("warm-up" in problem for problem in problems)
    assert any("eight complete blocks" in problem for problem in problems)
    assert evidence["evaluation"]["overall"] == "inconclusive"


def test_summarize_case_matches_reference(tmp_path: Path) -> None:
    raw = synthetic_raw("x81_nu5e-4_musker", base=0.045, drift=0.002, seed=3)
    summary = x81.summarize_case(raw, GRID)
    case = {
        "run_id": raw["run_id"],
        "steps": raw["steps"],
        "warmup_steps": raw["warmup_steps"],
        "resolved_reynolds": raw["resolved_reynolds"],
        "series": raw["series"],
    }
    reference = x81.summarize_case_reference(case, GRID)
    for key in ("ct", "ct_fric", "ct_wall_total", "ct_cv_import", "ct_cv_change", "fric_share", "re_implied", "ittc_ct_at_re_res"):
        assert summary[key] == pytest.approx(reference[key], rel=1e-9, abs=1e-15), key
    assert summary["stationarity"]["stationary"] == reference["stationarity"]["stationary"]
    assert summary["dense_steps"] is True
    assert summary["cv_identity_max_abs"] <= 1e-15
    assert summary["cv_identity_scale"] == pytest.approx(0.05, rel=0.1)


def test_versions_are_recorded(tmp_path: Path) -> None:
    raw_dir = write_ladder(tmp_path, CONFIRMED)
    path = raw_dir / (x81.LADDER[1]["run_id"] + ".json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["versions"]  # a run revision without version recording
    path.write_text(json.dumps(raw), encoding="utf-8")
    evidence = x81.build_evidence(raw_dir, REPO_ROOT, "2026-01-01T00:00:00Z")
    assert evidence["analysis_versions"]["python"]
    assert evidence["analysis_versions"]["numpy"]
    assert evidence["cases"][0]["run_versions"] == {"python": "3.12.3", "torch": "2.12.1"}
    assert evidence["cases"][1]["run_versions"] is None
    assert x81.check_evidence(evidence, REPO_ROOT) == []


def test_render_markdown_injects_numbers(tmp_path: Path) -> None:
    evidence = confirmed_evidence(tmp_path)
    text = x81.render_markdown(evidence)
    assert "X81" in text
    assert "confirmed" in text
    assert format(evidence["cases"][0]["summary"]["ct"], ".6f") in text
    assert "x81_nu5e-4_log" in text
    assert "collision_nu" in text

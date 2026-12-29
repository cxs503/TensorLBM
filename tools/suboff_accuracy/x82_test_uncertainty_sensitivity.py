"""Tests for the X82 uncertainty-aware sensitivity audit."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools.suboff_accuracy import x82_uncertainty_sensitivity as x82  # noqa: E402


def test_window_indices_match_x56_convention():
    assert x82.window_indices(60, "last1") == slice(59, 60)
    assert x82.window_indices(60, "tail20") == slice(48, 60)
    assert x82.window_indices(60, "tail50") == slice(30, 60)
    with pytest.raises(ValueError):
        x82.window_indices(0, "tail20")
    with pytest.raises(ValueError):
        x82.window_indices(60, "unknown")


def test_circular_block_indices_wrap_and_are_paired():
    class FixedStarts:
        def integers(self, low, high, size):
            assert low == 0 and high == 5
            return np.full(size, 4, dtype=np.int64)

    indices = x82.circular_block_index_matrix(5, 3, 2, FixedStarts())
    assert indices.shape == (2, 5)
    assert indices[0].tolist() == [4, 0, 1, 4, 0]
    assert np.array_equal(indices[0], indices[1])


def test_circular_block_indices_reject_invalid():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        x82.circular_block_index_matrix(0, 1, 2, rng)
    with pytest.raises(ValueError):
        x82.circular_block_index_matrix(5, 6, 2, rng)
    with pytest.raises(ValueError):
        x82.circular_block_index_matrix(5, 2, 0, rng)


def test_elasticity_recovers_exponential():
    h = 0.05
    elasticity = 1.75
    base = 2.0
    plus = base * math.exp(elasticity * h)
    minus = base * math.exp(-elasticity * h)
    out = x82.elasticity(plus, minus, base, h)
    assert out["log_central"] == pytest.approx(elasticity, rel=1e-14)
    assert out["linear_central"] == pytest.approx((plus - minus) / (2.0 * h * base), rel=1e-14)
    assert out["one_sided_plus"] == pytest.approx((plus / base - 1.0) / h, rel=1e-14)
    assert out["one_sided_minus"] == pytest.approx((minus / base - 1.0) / (-h), rel=1e-14)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_elasticity_rejects_invalid_coefficients(value):
    with pytest.raises(ValueError):
        x82.elasticity(value, 1.0, 1.0, 0.05)


def test_load_source_contract():
    source = x82.load_source()
    assert source["schema"] == x82.SOURCE_SCHEMA
    assert len(source["runs"]) == 100
    assert len(source["elasticities"]) == 126
    assert source["design"]["params"] == list(x82.PARAMS)


def test_point_reproduction_and_raw_lineage():
    source = x82.load_source()
    out = x82.recompute_point_elasticities(source)
    assert out["row_count"] == 126
    assert out["max_relative_difference"] == 0.0
    assert out["raw_history_max_relative_difference"] < 1.0e-12
    assert out["raw_history_pass"] is True
    assert out["pass"] is True


def test_point_reproduction_detects_published_mutation():
    source = copy.deepcopy(x82.load_source())
    source["elasticities"][0]["log_central"] += 1.0e-6
    out = x82.recompute_point_elasticities(source)
    assert out["max_relative_difference"] > 1.0e-12
    assert out["pass"] is False


def test_ct_history_rejects_non_dense_steps():
    run = copy.deepcopy(x82.load_source()["runs"]["L12_base_start"])
    run["fx_history"][3][0] = 99
    with pytest.raises(ValueError, match="dense"):
        x82.ct_history(run)


def test_infer_ct_scale_rejects_inconsistent_windows():
    run = copy.deepcopy(x82.load_source()["runs"]["L12_base_start"])
    run["ct_window_means"]["tail20"] *= 1.000001
    with pytest.raises(ValueError, match="inconsistent"):
        x82.infer_ct_scale(run)


def _constant_sensitivity_series():
    base = [1.0] * 30
    target = {
        "u_in": -1.0,
        "re": -0.02,
        "eps": 2.0,
        "r_over_l": -0.8,
        "l_over_d_mult": 0.4,
        "nose_len_mult": 0.04,
        "stern_len_mult": 0.1,
    }
    h = 0.05
    plus = {param: [math.exp(value * h)] * 30 for param, value in target.items()}
    minus = {param: [math.exp(-value * h)] * 30 for param, value in target.items()}
    return base, plus, minus, target


def test_bootstrap_synthetic_dominant_eps():
    base, plus, minus, target = _constant_sensitivity_series()
    group = x82.bootstrap_group(
        base,
        plus,
        minus,
        length=12,
        h_rel=0.05,
        window="tail50",
        block_length=5,
        replicates=64,
        point_values=target,
    )
    ranking = {row["param"]: row for row in group["ranking"]}
    rows = {row["param"]: row for row in group["rows"]}
    assert group["replicates_valid"] == 64
    assert ranking["eps"]["top1_probability"] == 1.0
    assert ranking["u_in"]["rank_probabilities"][1] == 1.0
    assert rows["eps"]["point_log_central"] == pytest.approx(2.0, rel=1e-14)
    assert rows["eps"]["ci95_low"] == pytest.approx(2.0, rel=1e-14)
    assert rows["eps"]["ci95_high"] == pytest.approx(2.0, rel=1e-14)
    assert rows["u_in"]["sign_stability"] == 1.0


def test_bootstrap_requires_multi_sample_window():
    base, plus, minus, target = _constant_sensitivity_series()
    with pytest.raises(ValueError, match="multi-sample"):
        x82.bootstrap_group(
            base,
            plus,
            minus,
            length=12,
            h_rel=0.05,
            window="last1",
            block_length=5,
            replicates=8,
            point_values=target,
        )


def test_bootstrap_rejects_unpaired_histories():
    base, plus, minus, target = _constant_sensitivity_series()
    plus["eps"] = plus["eps"][:-1]
    with pytest.raises(ValueError, match="equal length"):
        x82.bootstrap_group(
            base,
            plus,
            minus,
            length=12,
            h_rel=0.05,
            window="tail50",
            block_length=5,
            replicates=8,
            point_values=target,
        )


def _synthetic_group(zero_param: str | None = None, zero: bool = False):
    rows = []
    ranking = []
    remaining = [param for param in x82.PARAMS if param not in ("eps", "u_in")]
    for index, param in enumerate(x82.PARAMS):
        value = 2.0 if param == "eps" else (-1.0 if param == "u_in" else 0.1 * (index + 1))
        includes_zero = param == zero_param and zero
        rows.append(
            {
                "param": param,
                "point_log_central": value,
                "ci95_low": -0.1 if includes_zero else abs(value) * 0.9,
                "ci95_high": 0.1 if includes_zero else abs(value) * 1.1,
                "ci95_half_width": 0.1 if includes_zero else abs(value) * 0.1,
                "sign_stability": 0.5 if includes_zero else 1.0,
                "ci95_includes_zero": includes_zero,
            }
        )
        rank = 1 if param == "eps" else (2 if param == "u_in" else 3 + remaining.index(param))
        probabilities = [0.0] * len(x82.PARAMS)
        probabilities[rank - 1] = 1.0
        ranking.append(
            {
                "param": param,
                "rank_probabilities": probabilities,
                "top1_probability": probabilities[0],
                "mean_rank": float(rank),
                "median_rank": float(rank),
            }
        )
    return {"block_length": 5, "rows": rows, "ranking": ranking}


def test_summarize_groups_detects_zero_crossing():
    groups = [_synthetic_group("re", zero=index < 6) for index in range(12)]
    summary = x82.summarize_groups(groups)
    assert summary["zero_crossing_groups_by_param"]["re"] == 6
    assert summary["zero_crossing_params_ge_6"] == ["re"]
    assert summary["eps_top1_all_primary_pass"] is True
    assert summary["u_in_rank2_all_primary_pass"] is True
    assert summary["decision_table"][0]["param"] == "eps"
    assert summary["decision_table"][1]["param"] == "u_in"


def test_build_evidence_smoke():
    evidence = x82.build_evidence(replicates=32, block_lengths=(3, 5, 10))
    assert evidence["schema"] == x82.SCHEMA
    assert evidence["reproduction"]["pass"] is True
    assert len(evidence["groups"]) == 36
    assert evidence["summary"]["primary_group_count"] == 12
    assert evidence["scope"]["solver_steps"] == 0
    assert evidence["scope"]["remote_jobs"] == 0
    assert evidence["scope"]["valid_C_T_claim"] is False
    assert evidence["scope"]["C_T"] is None
    assert set(evidence["hypothesis_checks"]) == {"H1_reproduction", "H2_eps_rank", "H3_inflow_rank", "H4_zero_crossing", "H5_block_length"}


def test_render_markdown_contains_numbers_and_limits():
    evidence = x82.build_evidence(replicates=16, block_lengths=(5,))
    text = x82.render_markdown(evidence)
    assert "126/126" in text
    assert "No solver step or remote job" in text
    assert "does not measure physical, geometric, or model-form uncertainty" in text
    assert "pending independent review" in text


def test_stable_payload_excludes_only_nondeterministic_metadata():
    evidence = {"generated_at": "a", "wall_s": 1.0, "schema": "s", "value": 2}
    assert x82._stable_payload(evidence) == {"schema": "s", "value": 2}



def test_raw_force_mutation_is_detected():
    source = copy.deepcopy(x82.load_source())
    source["runs"]["L12_base_start"]["fx_history"][40][1] *= 1.000001
    with pytest.raises(ValueError, match="raw force histories"):
        x82.recompute_point_elasticities(source)


def test_check_evidence_detects_stable_mutation(tmp_path, monkeypatch):
    evidence = x82.build_evidence(replicates=16, block_lengths=(5,))
    path = tmp_path / "evidence.json"
    import json

    path.write_text(json.dumps(evidence), encoding="utf-8")
    evidence["summary"]["eps_top1_min_primary"] = 0.0
    monkeypatch.setattr(x82, "build_evidence", lambda source_path: evidence)
    result = x82.check_evidence(path)
    assert result["pass"] is False
    assert "summary" in result["problems"]


def test_build_evidence_binds_source_and_nonstationary_scope():
    evidence = x82.build_evidence(replicates=16, block_lengths=(5,))
    assert len(evidence["source"]["sha256"]) == 64
    assert evidence["source"]["nonstationary_run_count"] == 100
    assert evidence["scope"]["stationarity"] == "not_stationary"

def test_default_paths_are_repo_relative():
    assert x82.DEFAULT_SOURCE.is_absolute()
    assert x82.DEFAULT_OUT.parent == x82.DEFAULT_SOURCE.parent
    assert x82.DEFAULT_MD.suffix == ".md"

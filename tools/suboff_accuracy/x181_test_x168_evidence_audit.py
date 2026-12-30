from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x181_x168_evidence_audit as x181  # noqa: E402


@pytest.fixture(scope="module")
def canonical() -> dict:
    return x181.load_canonical()


@pytest.fixture(scope="module")
def recorded() -> dict:
    return x181._strict_load(x181.ROOT / x181.EVIDENCE_REL)


def test_canonical_strict_gate_accepts(canonical):
    result = x181.validate_strict(canonical, canonical)
    assert result["status"] == "PASS"
    assert result["cases"] == 6
    assert result["force_rows"] == 3000


def test_canonical_value_is_frozen(canonical):
    assert x181._value_sha256(canonical) == x181.EXPECTED_CANONICAL_VALUE_SHA256


def test_independent_recomputation_matches_all_numerical_fields(canonical):
    result = x181.independent_check(canonical)
    assert result["max_rel_diff"] <= 1e-12


def test_source_commit_is_bound_to_target(canonical):
    assert canonical["source_commit"] == x181.TARGET_COMMIT
    assert x181.subprocess.check_output(
        ["git", "cat-file", "-e", x181.TARGET_COMMIT], cwd=x181.ROOT, text=True
    ) == ""


@pytest.mark.parametrize("mutation", x181.MUTATIONS)
def test_x168_false_accepts_and_x181_rejects_each_mutation(canonical, mutation):
    mutated = x181.mutate_evidence(canonical, mutation)
    assert x181.x168_check_accepts(mutated) is True
    with pytest.raises((ValueError, KeyError, TypeError)):
        x181.validate_strict(mutated, canonical)


@pytest.mark.parametrize("control", ["canonical", "canonical_sorted_keys", "canonical_roundtrip"])
def test_legal_controls_are_accepted(canonical, control):
    if control == "canonical":
        value = copy.deepcopy(canonical)
    elif control == "canonical_sorted_keys":
        value = json.loads(json.dumps(canonical, sort_keys=True))
    else:
        value = json.loads(json.dumps(canonical, indent=2))
    assert x181.validate_strict(value, canonical)["status"] == "PASS"


def test_consistent_force_scaling_is_rejected_by_frozen_binding(canonical):
    mutated = x181.mutate_evidence(canonical, "force_scale_consistent")
    assert x181.x168_check_accepts(mutated) is True
    with pytest.raises(ValueError, match="frozen canonical"):
        x181.validate_strict(mutated, canonical)


def test_consistent_geometry_normalization_change_is_rejected(canonical):
    mutated = x181.mutate_evidence(canonical, "r_over_l_consistent")
    assert x181.x168_check_accepts(mutated) is True
    with pytest.raises(ValueError, match="r_over_l"):
        x181.validate_strict(mutated, canonical)


def test_solver_finite_flag_is_checked(canonical):
    mutated = x181.mutate_evidence(canonical, "solver_finite_false")
    with pytest.raises(ValueError, match="finite flag"):
        x181.validate_strict(mutated, canonical)


def test_force_sign_summary_is_checked(canonical):
    mutated = x181.mutate_evidence(canonical, "force_sign_negative_count")
    with pytest.raises(ValueError, match="force-sign"):
        x181.validate_strict(mutated, canonical)


def test_grid_x_and_y_are_bound(canonical):
    for mutation in ("grid_x_plus1", "grid_y_plus1"):
        mutated = x181.mutate_evidence(canonical, mutation)
        with pytest.raises(ValueError, match="grid"):
            x181.validate_strict(mutated, canonical)


def test_default_reproduction_is_frozen(canonical):
    mutated = x181.mutate_evidence(canonical, "default_ct_consistent")
    assert x181.x168_check_accepts(mutated) is True
    with pytest.raises(ValueError, match="frozen canonical"):
        x181.validate_strict(mutated, canonical)


def test_mutation_audit_rows_are_semantically_checked(canonical):
    for mutation in ("mutation_rows_drop", "mutation_row_semantics"):
        mutated = x181.mutate_evidence(canonical, mutation)
        with pytest.raises(ValueError):
            x181.validate_strict(mutated, canonical)


def test_analysis_fields_ignored_by_x168_are_checked(canonical):
    for mutation in ("analysis_hard_ct_x2", "analysis_leave_one_out_x2", "analysis_max_dense_change_x2"):
        mutated = x181.mutate_evidence(canonical, mutation)
        with pytest.raises(ValueError):
            x181.validate_strict(mutated, canonical)


def test_resource_node_hours_is_bound(canonical):
    mutated = x181.mutate_evidence(canonical, "node_hours_999")
    with pytest.raises(ValueError, match="resource accounting"):
        x181.validate_strict(mutated, canonical)


def test_strict_loader_rejects_duplicate_keys(tmp_path: Path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"lane":"X181","lane":"X168"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        x181._strict_load(path)


def test_strict_loader_rejects_nonfinite_constants(tmp_path: Path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x181._strict_load(path)


def test_recorded_evidence_matches_fresh_recomputation(recorded):
    recomputed = x181.build_evidence()
    assert x181._max_rel_diff(recorded, recomputed) <= 1e-12
    assert all(recomputed["checks"].values())


def test_summary_counts_are_exact(recorded):
    summary = recorded["summary"]
    assert summary["mutations"] == 26
    assert summary["x168_false_accepts"] == 26
    assert summary["x181_strict_rejections"] == 26
    assert summary["legal_controls_accepted"] == 3
    assert summary["max_independent_rel_diff"] <= 1e-12


def test_markdown_contains_disposition_and_key_numbers(recorded):
    text = (x181.ROOT / x181.NOTE_REL).read_text(encoding="utf-8")
    assert "request changes to the X168 evidence gate" in text
    assert "26/26" in text
    assert "3/3" in text
    assert "pending independent review" in text


def test_check_cli_accepts_recorded_evidence(capsys):
    rc = x181.main(["--check"])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"check": "PASS"' in out

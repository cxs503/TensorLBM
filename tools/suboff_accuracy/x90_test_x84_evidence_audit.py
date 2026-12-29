"""Tests for the independent X90 audit of X84 conservation evidence."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x90_x84_evidence_audit as x90  # noqa: E402


@pytest.fixture(scope="module")
def artifact() -> dict:
    return x90.load_artifact(REPO / x90.ARTIFACT)


@pytest.fixture(scope="module")
def recomputed_pair() -> tuple[dict, dict]:
    return x90.recompute_reference()


@pytest.fixture(scope="module")
def recomputed(recomputed_pair: tuple[dict, dict]) -> dict:
    return recomputed_pair[1]


def test_tool_imports_the_worktree_runtime() -> None:
    import tensorlbm.static_block_amr as runtime

    assert Path(runtime.__file__).resolve() == REPO / "src/tensorlbm/static_block_amr.py"


def test_untouched_artifact_is_valid_and_exactly_reproduced(
    artifact: dict, recomputed: dict
) -> None:
    assert x90.validate_artifact(artifact, recomputed) == []
    assert x90._first_difference(artifact, recomputed) is None
    assert x90._canonical_sha256(artifact) == x90._canonical_sha256(recomputed)


def test_serial_recomputation_normalizes_only_worker_metadata(
    recomputed_pair: tuple[dict, dict], artifact: dict
) -> None:
    raw, normalized = recomputed_pair
    assert raw["parameters"]["workers"] == 1
    assert normalized["parameters"]["workers"] == 4
    assert x90._first_difference(raw, normalized) == "$.parameters.workers: 1 != 4"
    assert x90._first_difference(normalized, artifact) is None


def test_mutation_campaign_has_the_predeclared_24_classes() -> None:
    assert len(x90.mutation_specs()) == 24
    assert len({name for name, _ in x90.mutation_specs()}) == 24


@pytest.mark.parametrize("mutation_name", [name for name, _ in x90.mutation_specs()])
def test_each_predeclared_mutation_is_changed_and_rejected(
    mutation_name: str, artifact: dict, recomputed: dict
) -> None:
    specs = dict(x90.mutation_specs())
    mutated = copy.deepcopy(artifact)
    specs[mutation_name](mutated)
    assert mutated != artifact
    errors = x90.validate_artifact(mutated, recomputed)
    assert errors, f"mutation {mutation_name} was falsely accepted"


def test_mutation_audit_rejects_24_of_24_without_crashes(
    artifact: dict, recomputed: dict
) -> None:
    results = x90.run_mutation_audit(artifact, recomputed)
    assert len(results) == 24
    assert sum(item["changed"] for item in results) == 24
    assert sum(item["rejected"] for item in results) == 24
    assert sum(item["crashed"] for item in results) == 0
    assert sum(item["pass"] for item in results) == 24


def test_missing_top_level_key_is_rejected_without_crash(
    artifact: dict, recomputed: dict
) -> None:
    mutated = copy.deepcopy(artifact)
    del mutated["summary"]
    errors = x90.validate_artifact(mutated, recomputed)
    assert errors
    assert any("top-level keys" in error for error in errors)


def test_nonfinite_float_is_rejected_without_crash(
    artifact: dict, recomputed: dict
) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["cases"][0]["per_step"][0]["moments"]["mass"] = math.nan
    errors = x90.validate_artifact(mutated, recomputed)
    assert any("non-finite" in error for error in errors)


def test_extra_top_level_key_is_rejected(artifact: dict, recomputed: dict) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["unexpected"] = True
    assert any("top-level keys" in error for error in x90.validate_artifact(mutated, recomputed))


def test_non_object_root_is_rejected_without_crash(recomputed: dict) -> None:
    errors = x90.validate_artifact([], recomputed)
    assert errors == ["$: artifact root must be an object"]


def test_malformed_case_numeric_fields_do_not_crash_validator(
    artifact: dict, recomputed: dict
) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["cases"][0]["max_relative_drift_all"] = "not-a-number"
    mutated["cases"][1]["minimum_population"] = None
    errors = x90.validate_artifact(mutated, recomputed)
    assert errors


def test_summary_is_checked_independently_of_exact_recomputation(
    artifact: dict,
) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["summary"]["n_pass"] = 7
    errors = x90.validate_artifact(mutated, recomputed=None)
    assert any("$.summary" in error for error in errors)


def test_negative_control_is_checked_independently(artifact: dict) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["negative_control"]["momentum"][0] = 0.0
    errors = x90.validate_artifact(mutated, recomputed=None)
    assert any("negative_control" in error for error in errors)


def test_case_pass_flag_is_checked_against_its_own_gate(artifact: dict) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["cases"][0]["finite"] = False
    errors = x90.validate_artifact(mutated, recomputed=None)
    assert any("$.cases[0].pass" in error for error in errors)


def test_per_step_minimum_population_is_checked_independently(artifact: dict) -> None:
    mutated = copy.deepcopy(artifact)
    mutated["cases"][0]["minimum_population"] = -1.0
    errors = x90.validate_artifact(mutated, recomputed=None)
    assert any("minimum_population" in error for error in errors)


def test_markdown_contains_mutation_and_reproduction_counts(
    artifact: dict, recomputed: dict
) -> None:
    mutations = x90.run_mutation_audit(artifact, recomputed)
    report = {
        "summary": {
            "n_cases": 8,
            "steps_per_case": 20,
            "n_mutations": 24,
            "n_rejected": 24,
            "n_accepted": 0,
            "n_crashes": 0,
            "overall_pass": True,
        },
        "baseline": {"valid": True, "exact_match": True},
        "mutations": mutations,
        "artifact": {"sha256": "a" * 64, "canonical_sha256": "b" * 64},
        "recomputed": {"canonical_sha256": "b" * 64},
        "independence_limitations": ["No physical accuracy claim."],
    }
    text = x90._markdown(report)
    assert "24/24" in text
    assert "untouched artifact exact match | True" in text
    assert "No physical accuracy claim." in text


def test_cli_check_uses_overall_pass_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        x90,
        "audit",
        lambda repo_root: {"summary": {"overall_pass": True, "n_rejected": 24}},
    )
    assert x90.main(["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["n_rejected"] == 24


def test_cli_check_returns_one_for_failed_audit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        x90,
        "audit",
        lambda repo_root: {"summary": {"overall_pass": False, "n_rejected": 23}},
    )
    assert x90.main(["--check"]) == 1
    assert json.loads(capsys.readouterr().out)["n_rejected"] == 23

"""Tests for the X255 protocol-compliant archive stationarity review."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x255_archive_stationarity_review as x255


@pytest.fixture(scope="module")
def bundle() -> dict:
    return x255.build_review()


def test_canonical_summary(bundle: dict) -> None:
    assert bundle["summary"] == {
        "n_archives": 4,
        "n_stationary": 0,
        "n_can_save": 0,
        "legacy_total_additional_steps": 40001,
        "protocol_minimum_total_additional_steps": 45202,
        "total_correction_steps": 5201,
        "physical_C_T_claim": False,
        "statistical_success_guaranteed": False,
    }


def test_expected_run_ids_and_source_hashes(bundle: dict) -> None:
    assert [row["run_id"] for row in bundle["runs"]] == [
        "S0-A1-G0",
        "S0-A1",
        "S0-A3",
        "S0-A5",
    ]
    assert {row["path"]: row["sha256"] for row in bundle["sources"]} == {
        path.as_posix(): digest for _, path, digest in x255.ARCHIVE_SPECS
    }


def test_all_archives_are_nonstationary_and_cannot_be_saved(bundle: dict) -> None:
    assert all(run["stationary"] is False for run in bundle["runs"])
    assert all(run["can_save"] is False for run in bundle["runs"])
    assert all(run["n_complete_ftt_blocks"] == 0 for run in bundle["runs"])
    assert all(run["ci95_pct_ftt_blocks"] is None for run in bundle["runs"])


@pytest.mark.parametrize("run_id", ["S0-A1-G0", "S0-A1", "S0-A3", "S0-A5"])
def test_protocol_structural_minima(bundle: dict, run_id: str) -> None:
    run = next(row for row in bundle["runs"] if row["run_id"] == run_id)
    assert run["extension"]["min_additional_steps"] == x255.EXPECTED_STRUCTURAL_MINIMA[run_id]


@pytest.mark.parametrize("run_id", ["S0-A1-G0", "S0-A1", "S0-A3", "S0-A5"])
def test_legacy_x200_estimates(bundle: dict, run_id: str) -> None:
    run = next(row for row in bundle["runs"] if row["run_id"] == run_id)
    assert run["legacy_x200_estimate_steps"] == x255.EXPECTED_LEGACY_ESTIMATES[run_id]


@pytest.mark.parametrize(
    ("run_id", "expected"), [("S0-A1-G0", 800), ("S0-A1", 1467), ("S0-A3", 1467), ("S0-A5", 1467)]
)
def test_correction_steps(bundle: dict, run_id: str, expected: int) -> None:
    run = next(row for row in bundle["runs"] if row["run_id"] == run_id)
    assert run["correction_steps"] == expected


@pytest.mark.parametrize("run_id", ["S0-A1-G0", "S0-A1", "S0-A3", "S0-A5"])
def test_extension_plan_closes_step_budget(bundle: dict, run_id: str) -> None:
    run = next(row for row in bundle["runs"] if row["run_id"] == run_id)
    extension = run["extension"]
    assert extension["target_total_steps"] == run["total_steps"] + extension["min_additional_steps"]
    assert extension["target_warmup_steps"] / run["flow_through_steps"] >= 2.0
    assert extension["target_post_warmup_steps"] / run["flow_through_steps"] >= 8.0
    assert extension["target_post_warmup_steps"] / extension["target_total_steps"] >= 0.20
    assert extension["statistical_success_guaranteed"] is False


@pytest.mark.parametrize("run_id", ["S0-A1-G0", "S0-A1", "S0-A3", "S0-A5"])
def test_stationarity_reasons_are_explicit(bundle: dict, run_id: str) -> None:
    run = next(row for row in bundle["runs"] if row["run_id"] == run_id)
    assert run["stationarity_reasons"] == [
        "warmup_lt_2_ftt",
        "split_or_trend_exceeds_threshold",
        "fewer_than_required_complete_ftt_blocks",
    ]


def test_validate_canonical_bundle(bundle: dict) -> None:
    assert x255.validate_bundle(copy.deepcopy(bundle), bundle) == []


def test_mutation_campaign_summary(bundle: dict) -> None:
    campaign = x255.run_mutation_campaign(bundle)
    assert campaign["summary"] == {
        "n_mutations": 22,
        "n_rejected": 22,
        "n_legal_controls": 4,
        "n_accepted_controls": 4,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "schema_alias",
        "source_sha256_flip",
        "source_path_alias",
        "source_drop",
        "source_duplicate",
        "run_id_alias",
        "run_drop",
        "run_duplicate",
        "total_steps_bool",
        "warmup_steps_string",
        "flow_through_zero",
        "n_blocks_inflated",
        "stationary_true",
        "can_save_true",
        "extension_understated",
        "statistical_guarantee_true",
        "extra_run_key",
        "ci95_string",
        "window_fraction_inflated",
        "correction_zero",
        "summary_count_alias",
        "reasons_drop",
    ],
)
def test_predeclared_mutations_are_rejected(bundle: dict, mutation: str) -> None:
    campaign = x255.run_mutation_campaign(bundle)
    row = next(item for item in campaign["mutations"] if item["mutation"] == mutation)
    assert row["rejected"] is True
    assert row["errors"]


@pytest.mark.parametrize("control", ["canonical", "runs_reversed", "sources_reversed", "both_reversed"])
def test_legal_ordering_controls_are_accepted(bundle: dict, control: str) -> None:
    campaign = x255.run_mutation_campaign(bundle)
    row = next(item for item in campaign["legal_controls"] if item["control"] == control)
    assert row["accepted"] is True
    assert row["errors"] == []


def _canonical_archive() -> dict:
    path = x255.REPO_ROOT / x255.ARCHIVE_SPECS[0][1]
    return json.loads(path.read_text(encoding="utf-8"))


def _write_archive(tmp_path: Path, blob: dict) -> Path:
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(blob), encoding="utf-8")
    return path


def test_loader_rejects_swapped_step_labels(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["ct_time_series"][0]["step"], blob["ct_time_series"][1]["step"] = 2, 1
    with pytest.raises(ValueError, match="step labels"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_duplicate_step_labels(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["ct_time_series"][1]["step"] = 1
    with pytest.raises(ValueError, match="step labels"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_nonfinite_sample(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["ct_time_series"][0]["ct_cv"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_boolean_total_steps(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["benchmark_meta"]["total_steps"] = True
    with pytest.raises(ValueError, match="total_steps"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_string_warmup(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["benchmark_meta"]["window_start_steps"] = "600"
    with pytest.raises(ValueError, match="warmup_steps"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_zero_lattice_speed(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["configuration"]["lattice_speed"] = 0.0
    with pytest.raises(ValueError, match="lattice_speed"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_history_length_mismatch(tmp_path: Path) -> None:
    blob = _canonical_archive()
    blob["ct_time_series"].pop()
    with pytest.raises(ValueError, match="dense history length"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_missing_run_id(tmp_path: Path) -> None:
    blob = _canonical_archive()
    del blob["benchmark_meta"]["run_id"]
    with pytest.raises(ValueError, match="run_id"):
        x255.load_archive(_write_archive(tmp_path, blob))


def test_loader_rejects_source_hash_mismatch(tmp_path: Path) -> None:
    path = _write_archive(tmp_path, _canonical_archive())
    with pytest.raises(ValueError, match="source hash mismatch"):
        x255.load_archive(path, "0" * 64)


def test_loader_rejects_non_regular_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="regular file"):
        x255.load_archive(tmp_path)


def test_legacy_estimate_reproduces_x200_arithmetic() -> None:
    assert x255.legacy_x200_estimate(0, 1000.0) == 8000
    assert x255.legacy_x200_estimate(0, 1333.3333333333335) == 10667
    assert x255.legacy_x200_estimate(8, 1000.0) == 0
    assert x255.legacy_x200_estimate(10, 1000.0) == 0


def test_validate_bundle_rejects_summary_mutation(bundle: dict) -> None:
    mutated = copy.deepcopy(bundle)
    mutated["summary"]["n_stationary"] = 4
    assert "summary content mismatch" in x255.validate_bundle(mutated, bundle)


def test_render_markdown_contains_key_numbers(bundle: dict) -> None:
    campaign = x255.run_mutation_campaign(bundle)
    text = x255.render_markdown(bundle, campaign)
    for token in ("8800", "12134", "5201", "22/22", "4/4", "pending independent review"):
        assert token in text


def test_cli_check_passes(bundle: dict, capsys: pytest.CaptureFixture[str]) -> None:
    assert x255.main(["--check"]) == 0
    assert "CHECK OK" in capsys.readouterr().out


def test_cli_writes_reproducible_artifacts(tmp_path: Path, bundle: dict) -> None:
    out = tmp_path / "review.json"
    markdown = tmp_path / "review.md"
    mutations = tmp_path / "mutations.json"
    assert x255.main(["--out", str(out), "--markdown", str(markdown), "--mutations-out", str(mutations)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == bundle
    assert "X255" in markdown.read_text(encoding="utf-8")
    assert json.loads(mutations.read_text(encoding="utf-8"))["summary"]["n_rejected"] == 22

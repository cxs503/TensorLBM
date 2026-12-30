from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x262_x255_residual_audit as x262


@pytest.fixture(scope="module")
def audit() -> dict:
    return x262.build_audit()


def test_target_is_bound() -> None:
    target = x262.x255.REPO_ROOT / x262.TARGET_PATH
    assert x262._sha256(target) == x262.TARGET_SHA256


def test_campaign_summary(audit: dict) -> None:
    assert audit["summary"] == {
        "n_mutations": 11,
        "x255_false_accepts": 8,
        "x255_crashes": 3,
        "x255_correct_rejections": 0,
        "x262_rejections": 11,
        "x262_crashes": 0,
        "n_legal_controls": 8,
        "x262_legal_accepts": 8,
        "x255_legal_accepts": 8,
    }


@pytest.mark.parametrize("name", x262.MUTATIONS)
def test_predeclared_mutations_are_rejected(audit: dict, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["case"] == name)
    assert row["x262"]["accepted"] is False
    assert row["x262"]["crashed"] is False
    assert row["x262"]["error"]


@pytest.mark.parametrize("name", x262.CONTROLS)
def test_legal_controls_are_accepted(audit: dict, name: str) -> None:
    row = next(item for item in audit["legal_controls"] if item["case"] == name)
    assert row["x262"]["accepted"] is True
    assert row["x262"]["crashed"] is False
    assert row["x262"]["error"] is None


@pytest.mark.parametrize(
    "name",
    [
        "duplicate_meta_run_id",
        "duplicate_history_step",
        "duplicate_history_ct_cv",
        "duplicate_config_lattice_speed",
        "total_steps_alias_conflict",
        "nonfinite_extra_meta_nan",
        "nonfinite_extra_config_inf",
        "symlink_source",
    ],
)
def test_x255_false_accepts_archive_mutations(audit: dict, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["case"] == name)
    assert row["x255"]["accepted"] is True
    assert row["x255"]["crashed"] is False


@pytest.mark.parametrize(
    "name",
    ["summary_extra_int_key", "summary_extra_tuple_key", "summary_extra_none_key"],
)
def test_x255_crashes_on_mixed_summary_keys(audit: dict, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["case"] == name)
    assert row["x255"]["accepted"] is False
    assert row["x255"]["crashed"] is True
    assert row["x255"]["error_type"] == "TypeError"


def test_strict_loader_accepts_canonical_archive() -> None:
    path = x262.x255.REPO_ROOT / x262.ARCHIVE_PATH
    loaded = x262.strict_load_archive(path)
    assert loaded["run_id"] == "S0-A1-G0"
    assert loaded["total_steps"] == 1200
    assert loaded["warmup_steps"] == 600
    assert len(loaded["values"]) == 1200


def test_strict_loader_rejects_duplicate_key(tmp_path: Path) -> None:
    source = x262.x255.REPO_ROOT / x262.ARCHIVE_PATH
    raw = source.read_text(encoding="utf-8")
    blob = json.loads(raw)
    mutated = x262.mutate_archive_text("duplicate_history_ct_cv", raw, blob)
    path = tmp_path / "archive.json"
    path.write_text(mutated, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: ct_cv"):
        x262.strict_load_archive(path)


def test_strict_loader_rejects_alias_conflict(tmp_path: Path) -> None:
    source = x262.x255.REPO_ROOT / x262.ARCHIVE_PATH
    raw = source.read_text(encoding="utf-8")
    blob = json.loads(raw)
    mutated = x262.mutate_archive_text("total_steps_alias_conflict", raw, blob)
    path = tmp_path / "archive.json"
    path.write_text(mutated, encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting total_steps/steps"):
        x262.strict_load_archive(path)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("nonfinite_extra_meta_nan", "non-finite JSON constant: NaN"),
        ("nonfinite_extra_config_inf", "non-finite JSON constant: Infinity"),
    ],
)
def test_strict_loader_rejects_nonfinite_constants(
    tmp_path: Path, name: str, message: str
) -> None:
    source = x262.x255.REPO_ROOT / x262.ARCHIVE_PATH
    raw = source.read_text(encoding="utf-8")
    blob = json.loads(raw)
    mutated = x262.mutate_archive_text(name, raw, blob)
    path = tmp_path / "archive.json"
    path.write_text(mutated, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        x262.strict_load_archive(path)


def test_strict_loader_rejects_symlink(tmp_path: Path) -> None:
    source = x262.x255.REPO_ROOT / x262.ARCHIVE_PATH
    path = tmp_path / "archive.json"
    path.symlink_to(source)
    with pytest.raises(ValueError, match="regular non-symlink"):
        x262.strict_load_archive(path)


@pytest.mark.parametrize("key", [7, ("ambiguous",), None])
def test_strict_validator_returns_error_for_mixed_summary_keys(key: object) -> None:
    bundle = x262.x255.build_review()
    mutated = copy.deepcopy(bundle)
    mutated["summary"][key] = "ambiguous"
    errors = x262.strict_validate_bundle(mutated, bundle)
    assert errors == ["summary keys must be strings"]


def test_strict_validator_accepts_canonical_bundle() -> None:
    bundle = x262.x255.build_review()
    assert x262.strict_validate_bundle(copy.deepcopy(bundle), bundle) == []


def test_markdown_contains_key_numbers(audit: dict) -> None:
    text = x262.render_markdown(audit)
    for token in ("8/11", "3/11", "11/11", "8/8", "pending independent review"):
        assert token in text


def test_cli_check_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x262.main(["--check"]) == 0
    assert "CHECK OK" in capsys.readouterr().out


def test_cli_writes_reproducible_artifacts(tmp_path: Path, audit: dict) -> None:
    out = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    assert x262.main(["--out", str(out), "--markdown", str(markdown)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == audit
    assert "X262" in markdown.read_text(encoding="utf-8")

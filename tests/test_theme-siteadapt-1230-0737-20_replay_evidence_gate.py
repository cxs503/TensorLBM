from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0737-20_replay_evidence_audit.py"
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0737-20_replay_evidence_gate.py"
RESULTS_PATH = ROOT / "docs" / "theme-siteadapt-1230-0737-20" / "results.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load("theme_siteadapt_1230_0737_20_test_audit", AUDIT_PATH)
GATE = AUDIT.GATE
RESULTS = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
BASELINE = RESULTS["baseline_evidence"]


@pytest.fixture()
def evidence():
    return copy.deepcopy(BASELINE)


def _write(path: Path, evidence: dict) -> None:
    path.write_text(AUDIT._serialize(evidence), encoding="utf-8")


def _strict_accepts_text(path: Path, text: str, fresh: dict) -> tuple[bool, str | None]:
    path.write_text(text, encoding="utf-8")
    try:
        saved = GATE.load_evidence_strict(path)
        mismatches = GATE.compare_evidence(saved, fresh)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return not mismatches, None if not mismatches else "ValueError: evidence mismatch"


def _cli_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return environment


def test_audit_result_schema_and_summary():
    AUDIT.validate_evidence(RESULTS)
    assert RESULTS["summary"]["mutation_count"] == 18
    assert RESULTS["summary"]["control_count"] == 4


def test_old_checker_accepted_every_predeclared_mutation():
    assert RESULTS["summary"]["old_check_accepted_count"] == 18
    assert RESULTS["summary"]["old_check_crash_count"] == 0
    assert all(row["old_check_accepted"] is True for row in RESULTS["mutations"])


def test_real_old_cli_reproduced_four_false_accepts():
    assert RESULTS["summary"]["actual_old_cli_count"] == 4
    assert RESULTS["summary"]["actual_old_cli_accepted_count"] == 4
    assert all(row["returncode"] == 0 for row in RESULTS["actual_old_cli"])


def test_strict_gate_rejected_every_predeclared_mutation():
    assert RESULTS["summary"]["strict_rejected_count"] == 18
    assert all(row["strict_accepted"] is False for row in RESULTS["mutations"])


def test_strict_gate_accepted_every_positive_control():
    assert RESULTS["summary"]["strict_control_accepted_count"] == 4
    assert all(row["accepted"] is True for row in RESULTS["controls"])


def test_strict_cli_return_codes_are_bound():
    assert RESULTS["strict_cli"]["real"]["returncode"] == 0
    assert RESULTS["strict_cli"]["representative_mutation"]["returncode"] == 1


def test_root_schema_is_exact(evidence):
    GATE.validate_evidence_strict(evidence)
    evidence["extra"] = True
    with pytest.raises(ValueError, match="evidence fields"):
        GATE.validate_evidence_strict(evidence)


def test_subject_schema_is_bound(evidence):
    subject = evidence["subject"]
    assert set(subject) == GATE.SUBJECT_KEYS
    assert set(subject["files"]) == GATE.SUBJECT_FILES
    subject["commit"] = "0" * 39
    with pytest.raises(ValueError, match="subject.commit"):
        GATE.validate_evidence_strict(evidence)


def test_baseline_report_is_strictly_valid(evidence):
    GATE.STRICT.validate_report_strict(evidence["baseline"])
    evidence["baseline"]["checks"][0]["metrics"]["public_api_ok"] = False
    with pytest.raises(ValueError):
        GATE.validate_evidence_strict(evidence)


def test_cli_hashes_are_recomputed_from_baseline(evidence):
    GATE.validate_evidence_strict(evidence)
    evidence["cli"]["stdout_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stdout_sha256"):
        GATE.validate_evidence_strict(evidence)


def test_cli_returncode_type_is_not_coerced(evidence):
    evidence["cli"]["returncode"] = False
    with pytest.raises(ValueError, match="returncode"):
        GATE.validate_evidence_strict(evidence)


def test_cli_stderr_count_type_is_not_coerced(evidence):
    evidence["cli"]["stderr_bytes"] = 0.0
    with pytest.raises(ValueError, match="stderr_bytes"):
        GATE.validate_evidence_strict(evidence)


def test_baseline_replay_error_must_be_null(evidence):
    evidence["baseline_replay"]["error"] = "ValueError: forged"
    with pytest.raises(ValueError, match="baseline_replay.error"):
        GATE.validate_evidence_strict(evidence)


def test_mutation_row_schema_is_exact(evidence):
    evidence["mutations"][0]["extra"] = True
    with pytest.raises(ValueError, match="mutations\\[0\\] fields"):
        GATE.validate_evidence_strict(evidence)


def test_mutation_severity_is_bound(evidence):
    evidence["mutations"][0]["severity"] = "critical"
    with pytest.raises(ValueError, match="severity"):
        GATE.validate_evidence_strict(evidence)


def test_mutation_description_is_bound(evidence):
    evidence["mutations"][0]["description"] = "forged"
    with pytest.raises(ValueError, match="description"):
        GATE.validate_evidence_strict(evidence)


def test_mutation_strict_error_must_be_null(evidence):
    evidence["mutations"][0]["strict_validator_error"] = "ValueError: forged"
    with pytest.raises(ValueError, match="strict_validator_error"):
        GATE.validate_evidence_strict(evidence)


def test_thread_count_is_integer_not_float(evidence):
    evidence["thread_control"]["threads"] = 2.0
    with pytest.raises(ValueError, match="threads"):
        GATE.validate_evidence_strict(evidence)


def test_summary_count_is_integer_not_float(evidence):
    evidence["summary"]["mutation_count"] = 12.0
    with pytest.raises(ValueError, match="type int != float"):
        GATE.validate_evidence_strict(evidence)


def test_summary_zero_is_integer_not_bool(evidence):
    evidence["summary"]["baseline_mismatch_count"] = False
    with pytest.raises(ValueError, match="type int != bool"):
        GATE.validate_evidence_strict(evidence)


def test_typed_equal_distinguishes_bool_and_int():
    assert GATE._typed_equal({"x": 0}, {"x": False})
    assert GATE._typed_equal({"x": 1}, {"x": True})


def test_typed_equal_distinguishes_int_and_float():
    assert GATE._typed_equal({"x": 2}, {"x": 2.0})


def test_stable_baseline_ignores_only_clock_fields(evidence):
    changed = copy.deepcopy(evidence)
    changed["baseline"]["started_at"] = "2000-01-01T00:00:00+00:00"
    changed["baseline"]["finished_at"] = "2000-01-01T00:00:10+00:00"
    changed["baseline"]["duration_s"] = 10.0
    for row in changed["baseline"]["checks"]:
        row["duration_s"] = 1.0
    assert GATE.stable_baseline(changed["baseline"]) == GATE.stable_baseline(evidence["baseline"])


def test_compare_detects_cli_semantic_drift(evidence):
    fresh = copy.deepcopy(evidence)
    evidence["cli"]["stderr_bytes"] = 1
    assert "cli.stderr_bytes" in " ".join(GATE.compare_evidence(evidence, fresh))


def test_compare_detects_mutation_error_drift(evidence):
    fresh = copy.deepcopy(evidence)
    evidence["mutations"][0]["replay_error"] = "ValueError: forged"
    assert "mutations[0].replay_error" in " ".join(GATE.compare_evidence(evidence, fresh))


def test_timestamp_control_is_accepted_with_refreshed_hashes(evidence, tmp_path):
    changed = AUDIT._timestamp_control(evidence)
    path = tmp_path / "timestamp.json"
    _write(path, changed)
    saved = GATE.load_evidence_strict(path)
    assert GATE.compare_evidence(saved, evidence) == []


def test_duration_control_is_accepted_with_refreshed_hashes(evidence, tmp_path):
    changed = AUDIT._duration_control(evidence)
    path = tmp_path / "duration.json"
    _write(path, changed)
    saved = GATE.load_evidence_strict(path)
    assert GATE.compare_evidence(saved, evidence) == []


def test_formatting_control_is_accepted(evidence, tmp_path):
    path = tmp_path / "format.json"
    AUDIT._write_object(path, evidence, sort_keys=False, indent=4)
    saved = GATE.load_evidence_strict(path)
    assert GATE.compare_evidence(saved, evidence) == []


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS, ids=[item.identifier for item in AUDIT.MUTATIONS])
def test_every_predeclared_mutation_is_rejected(mutation, tmp_path):
    path = tmp_path / f"{mutation.identifier}.json"
    accepted, error = _strict_accepts_text(path, AUDIT._mutated_text(BASELINE, mutation), BASELINE)
    assert accepted is False
    assert error is not None


def test_loader_rejects_duplicate_root_key(tmp_path):
    path = tmp_path / "duplicate.json"
    text = AUDIT._duplicate_suite_key(AUDIT._serialize(BASELINE))
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_nan(tmp_path):
    path = tmp_path / "nan.json"
    path.write_text(AUDIT._nonfinite_stderr(AUDIT._serialize(BASELINE)), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_infinity(tmp_path):
    path = tmp_path / "infinity.json"
    text = AUDIT._serialize(BASELINE).replace('"stderr_bytes": 0', '"stderr_bytes": Infinity', 1)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_non_object_root(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be an object"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_symbolic_link(tmp_path):
    target = tmp_path / "target.json"
    _write(target, BASELINE)
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symbolic link"):
        GATE.load_evidence_strict(link)


def test_loader_enforces_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "small.json"
    _write(path, BASELINE)
    monkeypatch.setattr(GATE, "MAX_EVIDENCE_BYTES", 32)
    with pytest.raises(ValueError, match="size"):
        GATE.load_evidence_strict(path)


def test_strict_cli_accepts_real_evidence(tmp_path):
    path = tmp_path / "real.json"
    _write(path, BASELINE)
    completed = subprocess.run(
        [sys.executable, str(GATE_PATH), "--check", str(path)],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-500:]
    assert json.loads(completed.stdout)["ok"] is True


def test_strict_cli_rejects_representative_mutation(tmp_path):
    path = tmp_path / "mutated.json"
    mutation = next(item for item in AUDIT.MUTATIONS if item.identifier == "cli_returncode_forged")
    path.write_text(AUDIT._mutated_text(BASELINE, mutation), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(GATE_PATH), "--check", str(path)],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 1
    assert json.loads(completed.stdout)["ok"] is False

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0908-79_replay_audit_adversarial.py"
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0908-79_replay_audit_gate.py"
RESULTS_PATH = ROOT / "docs" / "theme-siteadapt-1230-0908-79" / "results.json"
REAL_EVIDENCE_PATH = ROOT / "docs" / "theme-siteadapt-1230-0908-79" / "real_evidence.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load("theme_siteadapt_1230_0908_79_test_audit", AUDIT_PATH)
GATE = AUDIT.GATE
RESULTS = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
BASELINE = RESULTS["real_evidence"]


@pytest.fixture()
def evidence():
    return copy.deepcopy(BASELINE)


def _write(path: Path, evidence: dict) -> None:
    path.write_text(AUDIT._serialize(evidence), encoding="utf-8")


def _cli_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return environment


def test_result_summary_is_exact():
    AUDIT.validate_results(RESULTS)
    assert RESULTS["summary"] == {
        "mutation_count": 12,
        "old_accepted_count": 12,
        "old_crash_count": 0,
        "strict_rejected_count": 12,
        "control_count": 3,
        "strict_control_accepted_count": 3,
        "all_old_accepted": True,
        "all_strict_rejected": True,
        "all_controls_accepted": True,
    }


def test_real_evidence_passes_strict_gate():
    GATE.validate_evidence_strict(BASELINE)


def test_source_identity_binds_commit_and_five_files():
    identity = GATE.source_identity()
    assert identity["git_available"] is True
    assert len(identity["commit"]) == 40
    assert set(identity["files"]) == set(GATE.SUBJECT_FILES)
    assert BASELINE["subject"] == identity
    for name, digest in identity["files"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS, ids=[item.identifier for item in AUDIT.MUTATIONS])
def test_prior_validator_accepts_every_predeclared_mutation(mutation):
    text = AUDIT._mutated_text(BASELINE, mutation)
    accepted, error = AUDIT._old_accepts_text(text)
    assert accepted is True
    assert error is None


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS, ids=[item.identifier for item in AUDIT.MUTATIONS])
def test_strict_gate_rejects_every_predeclared_mutation(mutation):
    text = AUDIT._mutated_text(BASELINE, mutation)
    accepted, error = AUDIT._strict_accepts_text(text)
    assert accepted is False
    assert error is not None
    assert error.startswith("ValueError:")


def test_all_positive_controls_are_accepted():
    assert [row["id"] for row in RESULTS["controls"]] == [
        "real_evidence",
        "timestamp_shift",
        "duration_rescale",
    ]
    assert all(row["strict_accepted"] is True for row in RESULTS["controls"])
    assert all(row["strict_error"] is None for row in RESULTS["controls"])


def test_timestamp_control_is_accepted():
    changed = AUDIT._timestamp_control(BASELINE)
    GATE.validate_evidence_strict(changed)
    assert GATE.compare_evidence(changed, BASELINE) == []


def test_duration_control_is_accepted():
    changed = AUDIT._duration_control(BASELINE)
    GATE.validate_evidence_strict(changed)
    assert GATE.compare_evidence(changed, BASELINE) == []


def test_formatting_control_is_accepted():
    _payload, text = AUDIT._format_control(BASELINE)
    parsed = GATE.parse_evidence_strict(text.encode("utf-8"))
    GATE.validate_evidence_strict(parsed)
    assert GATE.compare_evidence(parsed, BASELINE) == []


def test_loader_rejects_duplicate_key(tmp_path):
    mutation = next(item for item in AUDIT.MUTATIONS if item.identifier == "duplicate_json_key")
    path = tmp_path / "duplicate.json"
    path.write_text(AUDIT._mutated_text(BASELINE, mutation), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_nonfinite_value(tmp_path):
    mutation = next(item for item in AUDIT.MUTATIONS if item.identifier == "nonfinite_environment")
    path = tmp_path / "nonfinite.json"
    path.write_text(AUDIT._mutated_text(BASELINE, mutation), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_non_object_root(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be an object"):
        GATE.load_evidence_strict(path)


def test_loader_rejects_symbolic_link(tmp_path):
    target = tmp_path / "target.json"
    _write(target, BASELINE)
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular non-symbolic file|symbolic"):
        GATE.load_evidence_strict(link)


def test_loader_rejects_directory(tmp_path):
    with pytest.raises(ValueError, match="regular file"):
        GATE.load_evidence_strict(tmp_path)


def test_loader_enforces_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "small.json"
    _write(path, BASELINE)
    monkeypatch.setattr(GATE, "MAX_EVIDENCE_BYTES", 32)
    with pytest.raises(ValueError, match="size"):
        GATE.load_evidence_strict(path)


def test_loader_returns_exact_bytes_and_hash(tmp_path):
    path = tmp_path / "evidence.json"
    _write(path, BASELINE)
    parsed, raw = GATE.read_evidence_strict(path)
    assert parsed == BASELINE
    assert raw == path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == hashlib.sha256(path.read_bytes()).hexdigest()


def test_root_schema_rejects_extra_field(evidence):
    evidence["forged_root_field"] = True
    with pytest.raises(ValueError, match="evidence fields"):
        GATE.validate_evidence_strict(evidence)


def test_subject_commit_drift_is_rejected(evidence):
    evidence["subject"]["commit"] = "0" * 40
    with pytest.raises(ValueError, match="subject.commit"):
        GATE.validate_evidence_strict(evidence)


def test_subject_file_hash_drift_is_rejected(evidence):
    name = next(iter(evidence["subject"]["files"]))
    evidence["subject"]["files"][name] = "0" * 64
    with pytest.raises(ValueError, match="subject.files"):
        GATE.validate_evidence_strict(evidence)


def test_subject_extra_file_is_rejected(evidence):
    evidence["subject"]["files"]["forged.py"] = "0" * 64
    with pytest.raises(ValueError, match="subject.files"):
        GATE.validate_evidence_strict(evidence)


def test_nested_baseline_forgery_is_rejected(evidence):
    evidence["baseline_evidence"]["baseline"]["checks"][0]["metrics"]["public_api_ok"] = False
    with pytest.raises(ValueError, match="public_api_ok"):
        GATE.validate_evidence_strict(evidence)


def test_old_cli_returncode_forgery_is_rejected(evidence):
    evidence["actual_old_cli"][0]["returncode"] = 1
    evidence["summary"]["actual_old_cli_accepted_count"] -= 1
    with pytest.raises(ValueError, match="actual_old_cli"):
        GATE.validate_evidence_strict(evidence)


def test_strict_cli_returncode_forgery_is_rejected(evidence):
    evidence["strict_cli"]["real"]["returncode"] = 1
    evidence["summary"]["strict_cli_real_returncode"] = 1
    with pytest.raises(ValueError, match="strict_cli.real.returncode"):
        GATE.validate_evidence_strict(evidence)


def test_strict_cli_evidence_hash_is_recomputed(evidence):
    evidence["strict_cli"]["real"]["stdout"]["evidence_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="evidence_sha256"):
        GATE.validate_evidence_strict(evidence)


def test_summary_count_type_is_not_coerced(evidence):
    evidence["summary"]["mutation_count"] = 18.0
    with pytest.raises(ValueError, match="type int != float"):
        GATE.validate_evidence_strict(evidence)


def test_summary_zero_is_not_boolean(evidence):
    evidence["summary"]["old_check_crash_count"] = False
    with pytest.raises(ValueError, match="type int != bool"):
        GATE.validate_evidence_strict(evidence)


def test_stable_evidence_ignores_only_clocks_and_clock_hashes():
    changed = AUDIT._timestamp_control(BASELINE)
    assert GATE.stable_evidence(changed) == GATE.stable_evidence(BASELINE)


def test_compare_detects_semantic_drift(evidence):
    evidence["strict_cli"]["real"]["stderr_tail"] = "forged"
    mismatches = GATE.compare_evidence(evidence, BASELINE)
    assert any("strict_cli.real.stderr_tail" in item for item in mismatches)


def test_check_evidence_hashes_the_exact_validated_bytes(tmp_path):
    path = tmp_path / "evidence.json"
    _write(path, BASELINE)
    original = path.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()

    def replace_after_load():
        mutation = next(item for item in AUDIT.MUTATIONS if item.identifier == "extra_root_field")
        path.write_text(AUDIT._mutated_text(BASELINE, mutation), encoding="utf-8")
        return copy.deepcopy(BASELINE)

    result = GATE.check_evidence(path, fresh_factory=replace_after_load)
    assert result["ok"] is True
    assert result["evidence_sha256"] == original_hash
    assert result["evidence_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()


def test_check_evidence_accepts_real_evidence_without_replay(tmp_path):
    path = tmp_path / "evidence.json"
    _write(path, BASELINE)
    result = GATE.check_evidence(path, fresh_factory=lambda: copy.deepcopy(BASELINE))
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_mutations"] == 18


def test_strict_cli_accepts_real_evidence():
    completed = subprocess.run(
        [sys.executable, str(GATE_PATH), "--check", str(REAL_EVIDENCE_PATH)],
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
    mutation = next(item for item in AUDIT.MUTATIONS if item.identifier == "subject_commit_forged")
    path = tmp_path / "mutated.json"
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

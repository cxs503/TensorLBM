from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "tools" / "theme_siteadapt_1229_2020_69_t07_evidence_audit.py"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "theme_siteadapt_1229_1538_44" / "evidence.json"


def _load_audit():
    spec = importlib.util.spec_from_file_location(
        "theme_siteadapt_1229_2020_69_t07_evidence_audit", AUDIT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load_audit()


@pytest.fixture(scope="module")
def expected() -> dict[str, object]:
    return AUDIT.recompute()


@pytest.fixture(scope="module")
def evidence() -> dict[str, object]:
    _, report = AUDIT.load_evidence(EVIDENCE_PATH)
    return report


def test_published_schema_is_valid(evidence):
    AUDIT.validate_schema(evidence)


def test_published_summaries_recompute_exactly(evidence, expected):
    assert AUDIT.validate_against_recomputed(evidence, expected) == 0.0


def test_all_recomputed_histories_have_200_finite_steps(expected):
    histories = expected["histories"]
    assert set(histories) == {"reference", "plain_fp64acc", "conservative_fp64acc"}
    for name, history in histories.items():
        assert len(history["mass_drift"]) == 200, name
        assert len(history["energy"]) == 200, name
        assert len(history["err_vs_ref"]) == 200, name
        assert all(history["finite"]), name


def test_energy_monotonic_claim_is_falsified_for_all_three_paths(expected):
    check = expected["checks"]["energy_monotonic"]
    assert check["passed"] is False
    assert check["increase_count"]["reference"] == 82
    assert check["increase_count"]["plain_fp64acc"] == 105
    assert check["increase_count"]["conservative_fp64acc"] == 83
    assert check["max_increase"]["conservative_fp64acc"] > 2e-2


def test_conservative_absolute_momentum_drift_exceeds_declared_bound(expected):
    check = expected["checks"]["conservative_momentum_abs"]
    assert check["bound"] == 1e-6
    assert check["actual"] == pytest.approx(2.2351741790771484e-6, rel=0.0, abs=0.0)
    assert check["passed"] is False


def test_conservative_mass_gate_still_passes(expected):
    check = expected["checks"]["conservative_mass"]
    assert check["actual"] == 0.0
    assert check["passed"] is True


def test_final_error_understates_worst_per_step_error(expected):
    check = expected["checks"]["per_step_error"]
    assert check["conservative_final"] == pytest.approx(
        1.8381509351581212e-7, rel=0.0, abs=0.0
    )
    assert check["conservative_max"] == pytest.approx(
        1.0680769226094466e-5, rel=0.0, abs=0.0
    )
    assert check["conservative_max_to_final_ratio"] > 58.0


def test_fp64_accumulation_is_not_worse_than_fp32(expected):
    for lattice in ("D3Q19", "D3Q27"):
        row = expected["single_step"][lattice]
        assert row["fp64acc"] <= row["fp32acc"] * (1.0 + 1e-12)


def test_published_bundle_lacks_raw_history_and_run_identity(evidence, expected):
    findings = AUDIT._claim_findings(evidence, expected)
    finding = next(row for row in findings if row["id"] == "F4")
    assert finding["status"] == "FAIL"
    assert finding["evidence"]["raw_history_present"] is False
    assert finding["evidence"]["run_identity_present"] is False


def test_mutation_catalogue_is_predeclared_and_unique():
    names = [name for name, _ in AUDIT.MUTATIONS]
    assert len(names) == 23
    assert len(names) == len(set(names))
    assert len(names) >= 14


@pytest.mark.parametrize(
    "name,mutator",
    AUDIT.MUTATIONS,
    ids=[name for name, _ in AUDIT.MUTATIONS],
)
def test_every_predeclared_mutation_is_rejected_without_crash(
    evidence, expected, name, mutator
):
    broken = copy.deepcopy(evidence)
    mutator(broken)
    with pytest.raises(AUDIT.EvidenceError) as excinfo:
        AUDIT.validate_against_recomputed(broken, expected)
    assert str(excinfo.value), name


def test_audit_classifies_valid_evidence_but_false_claims(evidence, expected):
    audit = AUDIT.audit_report(
        evidence,
        expected,
        input_sha256="a" * 64,
        run_mutation_catalogue=True,
    )
    assert audit["evidence_status"] == "PASS"
    assert audit["claim_status"] == "FAIL"
    assert audit["claim_failure_count"] == 4
    assert audit["overall"] == "FAIL"
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert audit["mutation_summary"] == {
        "total": 23,
        "caught": 23,
        "survived": 0,
        "crashes": 0,
    }


def test_mutation_runner_records_zero_crashes(evidence, expected):
    result = AUDIT.run_mutations(evidence, expected)
    assert result["caught"] == result["total"] == 23
    assert result["survived"] == 0
    assert result["crashes"] == 0
    assert all(row["caught"] for row in result["rows"])


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"task_key": "a", "task_key": "b"}', encoding="utf-8")
    with pytest.raises(AUDIT.EvidenceError, match="duplicate JSON key"):
        AUDIT.load_evidence(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_json(tmp_path, constant):
    path = tmp_path / "nonfinite.json"
    path.write_text(f'{{"value": {constant}}}', encoding="utf-8")
    with pytest.raises(AUDIT.EvidenceError, match="non-finite JSON constant"):
        AUDIT.load_evidence(path)


def test_markdown_contains_disposition_and_key_numbers(evidence, expected):
    audit = AUDIT.audit_report(
        evidence,
        expected,
        input_sha256="b" * 64,
        run_mutation_catalogue=False,
    )
    markdown = AUDIT.render_markdown(audit)
    assert "REQUEST_CHANGES" in markdown
    assert "Energy increases, conservative BF16 | 0 | 83 | FAIL" in markdown
    assert "2.235174179077e-06" in markdown
    assert "58.106051150667" in markdown  # detailed finding preserves the raw ratio
    assert "F1" in markdown and "F4" in markdown


def test_audit_json_is_serializable_without_nonfinite_values(evidence, expected):
    audit = AUDIT.audit_report(
        evidence,
        expected,
        input_sha256="c" * 64,
        run_mutation_catalogue=False,
    )
    encoded = json.dumps(audit, allow_nan=False, sort_keys=True)
    assert json.loads(encoded)["overall"] == "FAIL"


def test_cli_writes_evidence_and_returns_one_for_false_claims(tmp_path, capsys):
    out = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    rc = AUDIT.main(
        [
            "--evidence",
            str(EVIDENCE_PATH),
            "--out",
            str(out),
            "--markdown",
            str(markdown),
            "--no-mutations",
        ]
    )
    assert rc == 1
    audit = json.loads(out.read_text(encoding="utf-8"))
    assert audit["evidence_status"] == "PASS"
    assert audit["claim_status"] == "FAIL"
    assert audit["recompute_command"].startswith("PYTHONPATH=src python3 tools/")
    assert "REQUEST_CHANGES" in markdown.read_text(encoding="utf-8")
    assert "overall" in json.loads(capsys.readouterr().out)


def test_invalid_evidence_is_not_misclassified_as_passed_claims(evidence, expected):
    broken = copy.deepcopy(evidence)
    AUDIT._mutate_reference_mass(broken)
    audit = AUDIT.audit_report(
        broken,
        expected,
        input_sha256="d" * 64,
        run_mutation_catalogue=False,
    )
    assert audit["evidence_status"] == "INVALID"
    assert audit["claim_status"] == "NOT_EVALUABLE"
    assert audit["overall"] == "FAIL"
    assert audit["disposition"] == "REQUEST_CHANGES"

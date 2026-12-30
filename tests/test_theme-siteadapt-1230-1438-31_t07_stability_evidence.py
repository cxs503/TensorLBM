"""Regression tests for the self-contained T07 stability evidence bundle."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1230-1438-31_t07_stability_evidence.py"
EVIDENCE = ROOT / "docs" / "evidence" / "theme-siteadapt-1230-1438-31" / "results.json"
SPEC = importlib.util.spec_from_file_location("t07_stability_evidence", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


@pytest.fixture(scope="module")
def payload():
    return MOD.load_evidence(EVIDENCE)


def test_canonical_bundle_validates(payload):
    MOD.validate_payload(payload, check_sources=True)


def test_top_level_contract_is_exact(payload):
    assert set(payload) == {
        "schema_version",
        "task_key",
        "measurement",
        "predeclared_bounds",
        "run_identity",
        "cases",
        "observations",
        "engineering_acceptance",
    }
    assert payload["schema_version"] == 1
    assert payload["task_key"] == "theme-siteadapt-1230-1438-31"


def test_engineering_acceptance_remains_not_evaluated(payload):
    assert payload["engineering_acceptance"] == "not_evaluated_pending_independent_verification"


def test_predeclared_bounds_are_not_widened(payload):
    assert payload["predeclared_bounds"] == MOD.BOUNDS
    assert payload["predeclared_bounds"]["single_step_op_rel_err"] == 2.0e-2
    assert payload["predeclared_bounds"]["conservative_mass_drift_rel"] == 1.0e-6


def test_run_identity_binds_script_and_sources(payload):
    run = payload["run_identity"]
    assert run["script_sha256"] == MOD._sha256_file(SCRIPT)
    assert set(run["source_sha256"]) == set(MOD.SOURCE_FILES)
    for rel in MOD.SOURCE_FILES:
        assert run["source_sha256"][rel] == MOD._sha256_file(ROOT / rel)


@pytest.mark.parametrize("case_index", [0, 1])
def test_initial_state_hash_recomputes(payload, case_index):
    case = payload["cases"][case_index]
    f0, _ = MOD._initial_state(case["lattice"], case["n"], case["u0"])
    assert case["initial_state_sha256"] == MOD._sha256_tensor(f0)


@pytest.mark.parametrize("case_index", [0, 1])
@pytest.mark.parametrize("route", MOD.ROUTES)
def test_raw_history_has_every_step(payload, case_index, route):
    case = payload["cases"][case_index]
    history = case["routes"][route]["history"]
    assert len(history) == case["steps"]
    assert [row["step"] for row in history] == list(range(1, case["steps"] + 1))


@pytest.mark.parametrize("case_index", [0, 1])
@pytest.mark.parametrize("route", MOD.ROUTES)
def test_summary_is_recomputed_from_raw_history(payload, case_index, route):
    case = payload["cases"][case_index]
    row = case["routes"][route]
    d = 2 if case["lattice"] == "D2Q9" else 3
    assert row["summary"] == MOD._summarize(row["history"], case, d)


@pytest.mark.parametrize("case_index", [0, 1])
def test_plain_route_energy_increases_are_recorded(payload, case_index):
    case = payload["cases"][case_index]
    history = case["routes"]["mixed_bf16"]["history"]
    energies = [row["kinetic_energy"] for row in history]
    observed = sum(energies[i] - energies[i - 1] > 1.0e-12 for i in range(1, len(energies)))
    assert observed > 0
    assert case["routes"]["mixed_bf16"]["summary"]["energy_increase_count"] == observed
    assert payload["observations"]["energy_increase_count"]["mixed_bf16"][case["lattice"]] == observed


@pytest.mark.parametrize("case_index", [0, 1])
def test_worst_error_is_not_replaced_by_final_error(payload, case_index):
    case = payload["cases"][case_index]
    summary = case["routes"]["mixed_bf16_conservative"]["summary"]
    assert summary["op_rel_err_max"] > summary["op_rel_err_final"]
    assert summary["op_rel_err_max"] == max(
        row["op_rel_err"] for row in case["routes"]["mixed_bf16_conservative"]["history"]
    )


@pytest.mark.parametrize("case_index", [0, 1])
def test_conservative_route_measurements_stay_inside_declared_bounds(payload, case_index):
    case = payload["cases"][case_index]
    summary = case["routes"]["mixed_bf16_conservative"]["summary"]
    ref_amp = case["routes"]["gemm_fp32"]["summary"]["amplitude_final"]
    amp_rel = abs(summary["amplitude_final"] - ref_amp) / abs(ref_amp)
    assert summary["finite_all"]
    assert summary["op_rel_err_max"] <= MOD.BOUNDS["single_step_op_rel_err"]
    assert summary["mass_drift_rel"] <= MOD.BOUNDS["conservative_mass_drift_rel"]
    assert amp_rel <= MOD.BOUNDS["conservative_amplitude_rel_diff_vs_fp32"]
    nu = summary["effective_viscosity"]
    target = (case["tau"] - 0.5) / 3.0
    assert abs(nu - target) / target <= MOD.BOUNDS["effective_viscosity_rel_tol"]


@pytest.mark.parametrize("case_index", [0, 1])
def test_plain_route_negative_result_is_preserved(payload, case_index):
    case = payload["cases"][case_index]
    summary = case["routes"]["mixed_bf16"]["summary"]
    assert summary["finite_all"]
    assert summary["amplitude_final"] > summary["analytic_amplitude"]
    assert summary["effective_viscosity"] < 0.5 * ((case["tau"] - 0.5) / 3.0)


@pytest.mark.parametrize("name,mutator", MOD.MUTATIONS, ids=[name for name, _ in MOD.MUTATIONS])
def test_predeclared_semantic_mutation_is_rejected(payload, name, mutator):
    broken = copy.deepcopy(payload)
    mutator(broken)
    with pytest.raises(MOD.EvidenceError):
        MOD.validate_payload(broken, check_sources=True)


def test_mutation_catalogue_is_complete_and_clean(payload):
    report = MOD.run_mutations(payload)
    assert report["total"] == 12
    assert report["caught"] == 12
    assert report["survived"] == 0
    assert report["crashes"] == 0


def test_missing_raw_history_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["cases"][0]["routes"]["reference_fp64"].pop("history")
    with pytest.raises(MOD.EvidenceError):
        MOD.validate_payload(broken, check_sources=True)


def test_nonfinite_history_value_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["cases"][0]["routes"]["reference_fp64"]["history"][0]["mass"] = math.nan
    with pytest.raises(MOD.EvidenceError):
        MOD.validate_payload(broken, check_sources=True)


def test_command_rebinding_is_rejected(payload):
    broken = copy.deepcopy(payload)
    broken["run_identity"]["command"] = "python3 other.py"
    with pytest.raises(MOD.EvidenceError):
        MOD.validate_payload(broken, check_sources=True)


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(MOD.EvidenceError, match="duplicate JSON key"):
        MOD.load_evidence(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_json(tmp_path, constant):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": %s}' % constant, encoding="utf-8")
    with pytest.raises(MOD.EvidenceError, match="non-finite JSON constant"):
        MOD.load_evidence(path)


def test_cli_check_accepts_canonical_bundle(capsys):
    assert MOD.main(["--check", str(EVIDENCE)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["engineering_acceptance"] == MOD.ENGINEERING_ACCEPTANCE


def test_cli_check_rejects_mutated_bundle(tmp_path, payload, capsys):
    broken = copy.deepcopy(payload)
    MOD._claim_engineering_pass(broken)
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    assert MOD.main(["--check", str(path)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error"


def test_bundle_is_strict_json_serializable(payload):
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    assert json.loads(encoded)["task_key"] == MOD.TASK_KEY

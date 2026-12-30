"""Contract tests for the production GEMM actual-backend provenance audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "theme_siteadapt_1230_0044_44_production_gemm_provenance.py"
EVIDENCE = (
    REPO
    / "docs"
    / "theme_siteadapt_1230_0044_44_production_gemm_provenance_evidence.json"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_0044_44_probe", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    return _load_tool()


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_evidence_contract_passes(probe, evidence) -> None:
    assert probe.validate_evidence(evidence) == []
    assert evidence["verdict"] == "PASS"


@pytest.mark.parametrize(
    "name",
    [
        "missing_cpu_smallk_arm",
        "swapped_smallk_request",
        "zero_native_calls",
        "inflate_torch_native",
        "native_failure_hidden",
        "worker_pid_missing",
        "nonfinite_force",
        "short_force_history",
        "final_error_over_tol",
        "force_error_over_tol",
        "disabled_claim_accepted",
        "disabled_native_inflated",
        "wrong_task_key",
        "wrong_steps",
        "missing_mutation_result",
        "false_pass_with_errors",
        "state_hash_changed",
        "dispatch_count_wrong",
        "raw_native_event_removed",
    ],
)
def test_predeclared_mutation_is_rejected(probe, evidence, name: str) -> None:
    mutated = probe.apply_mutation(evidence, name)
    assert probe.validate_evidence(mutated), name


def test_torch_arms_have_no_native_calls(evidence) -> None:
    for name in ("cpu_torch", "dist_torch"):
        arm = evidence["arms"][name]
        assert arm["actual_backend"] == "torch"
        assert arm["dispatch_attempts"] == 0
        assert arm["native_launch_calls"] == 0
        assert arm["fallback_dispatches"] == 0


def test_smallk_arms_use_native_kernel_with_alias_fallback(probe, evidence) -> None:
    for solver, workers in (("cpu", 1), ("dist", 2)):
        arm = evidence["arms"][f"{solver}_smallk"]
        assert arm["actual_backend"] == "smallk+torch"
        assert arm["dispatch_attempts"] == 2 * (probe.WARM + probe.STEPS) * workers
        assert arm["native_launch_calls"] == (probe.WARM + probe.STEPS) * workers
        assert arm["fallback_dispatches"] == (probe.WARM + probe.STEPS) * workers
        assert arm["native_successes"] == arm["native_launch_calls"]
        assert arm["native_failures"] == 0
        assert {(row["R"], row["K"]) for row in arm["native_shape_counts"]} == {(19, 29)}


def test_disabled_kernel_false_provenance_is_reproduced(probe, evidence) -> None:
    arm = evidence["disabled_smallk"]
    assert arm["requested_backend"] == "smallk"
    assert arm["sres_gemm_backend"] == "smallk"
    assert arm["dispatch_attempts"] == 2 * (probe.WARM + probe.STEPS)
    assert arm["native_launch_calls"] == 0
    assert arm["actual_backend"] == "torch_fallback"
    assert arm["backend_claim_errors"]
    assert arm["strict_gate_rejected"] is True


def test_numerical_parity_is_bitwise(evidence) -> None:
    for solver in ("cpu", "dist"):
        row = evidence["comparisons"][solver]
        assert row["final_state_max_rel"] == 0.0
        assert row["force_history_max_rel"] == 0.0
        assert row["final_state_bitwise"] is True
        assert row["force_history_bitwise"] is True


def test_force_history_matches_sres(evidence) -> None:
    for arm in evidence["arms"].values():
        assert arm["force_last_matches_sres"] is True
        assert arm["sres_finite"] is True


def test_state_and_force_commitments_recompute(probe, evidence) -> None:
    for arm in evidence["arms"].values():
        state_commitment = probe._sha256_json(
            {
                "shape": arm["final_state_shape"],
                "dtype": arm["final_state_dtype"],
                "sha256": arm["final_state_sha256"],
                "min": arm["final_state_min"],
                "max": arm["final_state_max"],
            }
        )
        assert arm["final_state_commitment"] == state_commitment
        force_commitment = probe._sha256_json(
            {
                "shape": [len(arm["force_history"]), 4],
                "sha256": arm["force_history_sha256"],
            }
        )
        assert arm["force_history_commitment"] == force_commitment


def test_provenance_binds_source_tool_and_subject(probe, evidence) -> None:
    provenance = evidence["provenance"]
    assert len(provenance["source_commit"]) == 40
    assert provenance["tool_sha256"] == probe._sha256_file(TOOL)
    assert provenance["subject_sha256"] == probe._subject_hashes()
    assert provenance["run_id"] == probe._run_id(
        provenance["source_commit"], provenance["tool_sha256"], evidence["config"]
    )


def test_cli_check_passes(probe, capsys) -> None:
    assert probe.main(["--check", "--evidence", str(EVIDENCE)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "PASS"
    assert payload["validation_errors"] == []
    assert payload["mutations_rejected"] == payload["mutations_total"] == len(probe.MUTATION_NAMES)

"""Regression tests for the strict segment-checkpoint evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARK = _REPO_ROOT / "benchmarks" / "theme_adapp_1230_2032_49_ckpt_evidence.py"
_EVIDENCE_DIR = _REPO_ROOT / "docs" / "evidence" / "theme_adapp_1230_2032_49"
_spec = importlib.util.spec_from_file_location("theme_adapp_1230_2032_49_benchmark", _BENCHMARK)
benchmark = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(benchmark)


def _results() -> dict:
    return json.loads((_EVIDENCE_DIR / "results.json").read_text(encoding="utf-8"))


def _baseline() -> dict:
    return json.loads((_EVIDENCE_DIR / "baseline.json").read_text(encoding="utf-8"))


def test_committed_results_pass_strict_check() -> None:
    assert benchmark.verify(_results()) == []


def test_committed_baseline_pins_pre_fix_defects() -> None:
    payload = _baseline()
    assert benchmark.verify_baseline(payload) == []
    assert payload["closure"]["observed_probe_counts"] == [2, 2, 2]
    assert payload["mutation_audit"]["old_false_accepts"] == 6
    assert payload["mutation_audit"]["strict_false_accepts"] == 0


def test_norm_preserving_mutations_expose_old_gate() -> None:
    audit = benchmark.run_mutation_audit()
    assert audit["old_false_accepts"] == 6
    assert audit["strict_false_accepts"] == 0
    assert len(audit["rows"]) == 6
    for row in audit["rows"]:
        assert row["norm_relative_error"] <= 1.0e-12
        assert row["old_norm_only_accepted"] is True
        assert row["strict_full_vector_accepted"] is False


def test_full_gradient_matrix_matches_plain_autograd() -> None:
    rows = benchmark.run_gradient_matrix()
    assert len(rows) == 12
    assert {(row["K"], row["probe_start"]) for row in rows} == {
        (k, probe_start) for k in (1, 2, 3, 4) for probe_start in (0, 1, 4)
    }
    for row in rows:
        assert row["probe_count"] == row["expected_probe_count"] == 7 - row["probe_start"]
        assert row["loss_relative_error"] <= 1.0e-12
        assert row["grad_f0_relative_l2"] <= 1.0e-12
        assert row["grad_tau_relative_error"] <= 1.0e-12


def test_segment_replay_uses_each_bound_start() -> None:
    assert benchmark.capture_segment_probe_counts() == [0, 0, 2]


def test_old_norm_gate_accepts_global_sign_error() -> None:
    reference = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float64)
    assert benchmark._norm_only_accepts(-reference, reference, 1.0e-6) is True
    assert benchmark._strict_accepts(-reference, reference, 1.0e-12) is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.update(schema="wrong"),
        lambda data: data.update(phase="pre-fix"),
        lambda data: data.update(implementation_sha256="0" * 64),
        lambda data: data["closure"].update(observed_probe_counts=[2, 2, 2]),
        lambda data: data["closure"].update(early_segment_drift_count=3),
        lambda data: data["gradient_rows"].pop(),
        lambda data: data["gradient_rows"][0].update(probe_count=0),
        lambda data: data["gradient_rows"][0].update(grad_f0_relative_l2=1.0e-3),
        lambda data: data["gradient_rows"][0].update(grad_tau_relative_error=float("nan")),
        lambda data: data["mutation_audit"].update(old_false_accepts=5),
        lambda data: data["mutation_audit"].update(strict_false_accepts=1),
        lambda data: data["mutation_audit"]["rows"][0].update(strict_full_vector_accepted=True),
        lambda data: data["summary"].update(gradient_cases=11),
        lambda data: data["summary"].update(max_grad_f0_relative_l2=1.0e-3),
        lambda data: (data["gradient_rows"][0].update(grad_f0_relative_l2=1.0e-13), data["summary"].update(max_grad_f0_relative_l2=0.0)),
    ],
)
def test_verifier_rejects_semantic_mutations(mutate) -> None:
    payload = copy.deepcopy(_results())
    mutate(payload)
    assert benchmark.verify(payload)



def test_baseline_verifier_rejects_semantic_mutations() -> None:
    payload = copy.deepcopy(_baseline())
    payload["mutation_audit"]["rows"][0]["old_norm_only_accepted"] = False
    assert benchmark.verify_baseline(payload)

    payload = copy.deepcopy(_baseline())
    payload["implementation_sha256"] = benchmark._sha256(benchmark._EXAMPLE)
    assert benchmark.verify_baseline(payload)


def test_strict_gate_rejects_shape_and_nonfinite_errors() -> None:
    reference = torch.ones(4, dtype=torch.float64)
    assert benchmark._strict_accepts(torch.ones(3, dtype=torch.float64), reference, 1.0e-12) is False
    assert benchmark._strict_accepts(torch.full((4,), float("nan")), reference, 1.0e-12) is False


def test_check_cli_returns_zero_for_committed_evidence() -> None:
    proc = subprocess.run(
        [sys.executable, str(_BENCHMARK), "--check"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status"] == "evidence-consistent"
    assert payload["errors"] == []

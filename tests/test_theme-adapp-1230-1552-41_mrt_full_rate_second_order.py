"""Regression and tamper-detection tests for the full-rate MRT second-order gate."""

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
TOOL = ROOT / "tools" / "theme-adapp-1230-1552-41_mrt_full_rate_second_order.py"
EVIDENCE = ROOT / "docs" / "theme-adapp-1230-1552-41" / "results.json"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1552_41", TOOL)
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gate
SPEC.loader.exec_module(gate)


@pytest.fixture(scope="module")
def payload() -> dict:
    return gate.run_all()


def test_schema_config_and_provenance(payload: dict) -> None:
    assert payload["schema"] == gate.SCHEMA
    assert payload["task_key"] == gate.TASK_KEY
    assert payload["config"] == {
        "shape_nzyx": [4, 5, 6],
        "steps": 2,
        "seed": 155241,
        "fd_h": 1.0e-5,
        "d2_h": 1.0e-3,
        "scopes": ["periodic", "soft-geometry", "boundaries"],
        "directions": ["s_q", "s_pi", "tau", "tau+s_q"],
        "base_rates": {
            "tau": 0.8,
            "s_e": 1.19,
            "s_eps": 1.4,
            "s_q": 1.2,
            "s_pi": 1.7,
        },
    }
    assert payload["provenance"]["device"] == "cpu"
    assert payload["provenance"]["dtype"] == "float64"
    assert payload["provenance"]["torch_version"]
    assert len(payload["provenance"]["harness_sha256"]) == 64
    assert len(payload["provenance"]["input_state_sha256"]) == 64
    assert len(payload["provenance"]["probe_sha256"]) == 64
    assert set(payload["provenance"]["source_sha256"]) == {
        "autograd_path.py",
        "gemm_step.py",
        "gemm_collision.py",
        "solver3d.py",
        "soft_geometry.py",
        "theme_adapp_1230_1443_33_mrt_rate_order_audit.py",
    }


@pytest.mark.parametrize("scope", gate.SCOPES)
@pytest.mark.parametrize("direction", gate.DIRECTIONS)
def test_every_full_rate_case_meets_predeclared_gates(
    payload: dict, scope: str, direction: str
) -> None:
    row = next(
        row
        for row in payload["rows"]
        if row["scope"] == scope and row["direction"] == direction
    )
    assert row["finite"] is True
    assert row["pass"] is True
    assert row["legacy_detected"] is True
    for metric, threshold in gate.THRESHOLDS.items():
        assert row["metrics"][metric] <= threshold
    assert row["metrics"]["hvp_fd_relative_error"] > 0.0
    assert row["metrics"]["scalar_second_relative_error"] > 0.0


def test_negative_control_is_nonvacuous(payload: dict) -> None:
    assert payload["summary"]["case_count"] == 12
    assert payload["summary"]["legacy_detected"] == 12
    assert payload["summary"]["negative_control_passed"] is True
    assert max(
        row["legacy_metrics"]["gradient_relative_error"] for row in payload["rows"]
    ) > 1.0e-3


def test_summary_and_verdict_are_complete(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["passed"] == 12
    assert summary["failed"] == 0
    assert summary["all_passed"] is True
    assert summary["max_forward_relative_error"] <= 1.0e-12
    assert summary["max_gradient_relative_error"] <= 1.0e-9
    assert summary["max_hvp_eager_relative_error"] <= 1.0e-9
    assert summary["max_hvp_fd_relative_error"] <= 1.0e-6
    assert summary["max_scalar_second_relative_error"] <= 1.0e-4
    assert payload["verdict"]["pass"] is True
    assert payload["verdict"]["review_status"] == "pending_independent_review"
    json.dumps(payload, allow_nan=False)


def test_archived_evidence_is_accepted(payload: dict) -> None:
    archived = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    archived_summary = gate.verify_payload(archived)
    for key in (
        "case_count",
        "passed",
        "failed",
        "legacy_detected",
        "all_passed",
        "negative_control_passed",
    ):
        assert archived_summary[key] == payload["summary"][key]
    # Floating-point reduction order may differ between compatible CPU runners;
    # the archived raw records must be internally consistent, not bit-identical
    # to a fresh run on another machine.
    assert archived_summary["max_hvp_fd_relative_error"] <= 1.0e-6
    assert archived_summary["max_scalar_second_relative_error"] <= 1.0e-4


def test_verifier_does_not_mutate_input(payload: dict) -> None:
    original = copy.deepcopy(payload)
    gate.verify_payload(payload)
    assert payload == original


@pytest.mark.parametrize(
    "mutation",
    [
        "metric",
        "raw_difference",
        "scalar_raw",
        "summary",
        "threshold",
        "row_order",
        "source_hash",
        "input_hash",
        "pass_flag",
        "legacy_flag",
        "tensor_hash",
        "config",
    ],
)
def test_verifier_rejects_semantic_mutations(payload: dict, mutation: str) -> None:
    tampered = copy.deepcopy(payload)
    row = tampered["rows"][0]
    if mutation == "metric":
        row["metrics"]["hvp_fd_relative_error"] = 1.0
    elif mutation == "raw_difference":
        row["raw"]["hvp_fd"]["difference_l2"] *= 2.0
    elif mutation == "scalar_raw":
        row["raw"]["scalar_second"]["difference_l2"] *= 2.0
    elif mutation == "summary":
        tampered["summary"]["passed"] -= 1
    elif mutation == "threshold":
        tampered["thresholds"]["hvp_fd_relative_error"] = 1.0
    elif mutation == "row_order":
        tampered["rows"][0], tampered["rows"][1] = (
            tampered["rows"][1],
            tampered["rows"][0],
        )
    elif mutation == "source_hash":
        tampered["provenance"]["source_sha256"]["gemm_step.py"] = "0" * 64
    elif mutation == "input_hash":
        tampered["provenance"]["input_state_sha256"] = "0" * 64
    elif mutation == "pass_flag":
        row["pass"] = False
    elif mutation == "legacy_flag":
        row["legacy_detected"] = False
    elif mutation == "tensor_hash":
        row["fixed_output_sha256"] = "not-a-hash"
    elif mutation == "config":
        tampered["config"]["steps"] = 3
    with pytest.raises(ValueError):
        gate.verify_payload(tampered)


def test_verifier_rejects_deleted_row_even_with_summary_rewritten(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"].pop()
    tampered["summary"]["case_count"] = 11
    tampered["summary"]["passed"] = 11
    tampered["summary"]["failed"] = 0
    with pytest.raises(ValueError, match="row coverage"):
        gate.verify_payload(tampered)


def test_verifier_rejects_nonfinite_metric(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["rows"][0]["metrics"]["hvp_fd_relative_error"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        gate.verify_payload(tampered)


def test_cli_check_accepts_archived_evidence(capsys: pytest.CaptureFixture[str]) -> None:
    assert gate.main(["--check", str(EVIDENCE)]) == 0
    output = capsys.readouterr().out
    assert '"verified"' in output
    assert '"all_passed": true' in output


def test_cli_check_rejects_tampered_report(
    payload: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["max_hvp_fd_relative_error"] = 1.0
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert gate.main(["--check", str(path)]) == 1
    assert "summary does not match" in capsys.readouterr().out


def test_subprocess_entrypoint_uses_src_import_path(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--output",
            str(output),
            "--markdown",
            str(tmp_path / "report.md"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert gate.verify_payload(generated)["all_passed"] is True
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith(
        "# Full-rate MRT GEMM second-order AD gate"
    )


def test_report_is_generated_from_evidence_and_stays_bounded(payload: dict) -> None:
    markdown = gate.render_markdown(payload)
    assert "Cases: 12; passed: 12; failed: 0" in markdown
    assert "Legacy negative control detected: 12/12" in markdown
    assert "Independent engineering review remains pending" in markdown
    assert markdown.count("| periodic |") == 4
    assert markdown.count("| soft-geometry |") == 4
    assert markdown.count("| boundaries |") == 4
    assert len(markdown.encode("utf-8")) < 5_000_000

"""Contract and tamper-detection tests for the archived AD evidence audit."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.theme_adapp_1229_1630_86_evidence_audit import (
    RTOL,
    SCHEMA,
    SOURCE_FILES,
    render_markdown,
    run_audit,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result() -> dict:
    return run_audit(ROOT)


def _failed_ids(result: dict) -> set[str]:
    return {row["id"] for row in result["checks"] if not row["pass"]}


def _copy_sources(tmp_path: Path) -> Path:
    for relative in SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return tmp_path


def _mutate(root: Path, relative: str, mutation) -> None:
    path = root / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutation(payload)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_schema_source_coverage_and_hashes(result: dict) -> None:
    assert result["schema"] == SCHEMA
    assert result["summary"]["source_files"] == 8
    assert [row["path"] for row in result["sources"]] == list(SOURCE_FILES)
    for row in result["sources"]:
        payload = (ROOT / row["path"]).read_bytes()
        assert row["bytes"] == len(payload)
        assert row["sha256"] == hashlib.sha256(payload).hexdigest()


def test_all_reconstructed_checks_pass(result: dict) -> None:
    assert result["summary"]["checks"] >= 300
    assert result["summary"]["passed"] == result["summary"]["checks"]
    assert result["summary"]["failed"] == 0
    assert result["summary"]["all_checks_pass"] is True
    assert result["summary"]["max_relative_difference"] <= RTOL
    assert result["recommended_disposition"] == "approve_with_notes"
    assert result["review_status"] == "pending_independent_review"


def test_finite_difference_reconstruction(result: dict) -> None:
    audit = result["derived"]["audit"]
    assert audit["windows"] == 1
    assert audit["fd_checks"] == 9
    assert audit["fd_max_rel_err"] == pytest.approx(0.051841297413637924, rel=0.0, abs=1e-15)
    assert audit["fd_max_rel_err"] > 0.03
    assert audit["fd_max_rel_err"] < 0.15


def test_loop_reconstruction(result: dict) -> None:
    loop = result["derived"]["loop"]
    assert loop["history_rows"] == 9
    assert loop["accepted"] == {"armijo": 8, "final evaluation": 1}
    assert loop["final_J"] < loop["initial_J"]
    assert loop["final_J"] == pytest.approx(0.09202888607978821, rel=0.0, abs=1e-15)


def test_l120_drag_reconstruction(result: dict) -> None:
    row = result["derived"]["eval_L120"]
    assert row["baseline_mean_cd"] == pytest.approx(0.30986770326711227, rel=0.0, abs=1e-15)
    assert row["optimized_mean_cd"] == pytest.approx(0.3089135294106741, rel=0.0, abs=1e-15)
    assert row["delta_cd"] == pytest.approx(0.0009541738564381452, rel=0.0, abs=1e-15)
    assert row["improvement_rel"] == pytest.approx(0.0030792943129527377, rel=0.0, abs=1e-15)


def test_l120_repeats_are_numerically_identical_but_timing_differs(result: dict) -> None:
    row = result["derived"]["eval_L120"]
    assert row["repeat_numeric_identical"] is True
    assert row["repeat_timing_distinct"] is True
    repeat_checks = [check for check in result["checks"] if "repeat_numeric" in check["id"]]
    assert len(repeat_checks) == 10
    assert all(check["pass"] for check in repeat_checks)


def test_l240_remains_blocked(result: dict) -> None:
    row = result["derived"]["eval_L240"]
    assert row["status"] == "blocked"
    assert row["completed_baseline_repeats"] == 2
    assert row["completed_optimized_repeats"] == 0
    assert "No L=240 comparison is claimed" in row["reason"]


def test_node_hour_split_and_invalid_exit_codes(result: dict) -> None:
    row = result["derived"]["opt120_jobs"]
    assert row["jobs"] == 22
    assert row["run_node_hours"] == pytest.approx(9.901564, rel=0.0, abs=1e-12)
    assert row["cancelled_estimated_node_hours"] == pytest.approx(2.5, rel=0.0, abs=1e-12)
    assert row["noncancelled_node_hours"] == pytest.approx(7.401564, rel=0.0, abs=1e-12)
    assert row["noncancelled_node_hours"] < row["budget_node_hours"] < row["run_node_hours"]
    assert row["invalid_empty_command_zero_rc"] == 6


def test_container_sharded_equivalence(result: dict) -> None:
    row = result["derived"]["shard_equivalence"]
    assert row["world_sizes"] == [2, 4]
    assert row["max_rel_loss"] <= 1e-12
    assert row["max_rel_fx"] <= 1e-12
    assert row["max_rel_grad"] <= 1e-12


def test_remote_claims_remain_unmeasured(result: dict) -> None:
    row = result["derived"]["shard_remote"]
    assert row["status"] == "blocked"
    assert row["remote_jobs"] == 2
    assert row["measurements"] == {
        "remote_equivalence": False,
        "scaling_n1_n2_n4": False,
        "l240_multinode_ad": False,
    }


def test_findings_are_severity_ranked(result: dict) -> None:
    findings = result["findings"]
    assert [row["id"] for row in findings] == [f"F{index}" for index in range(1, 8)]
    assert [row["severity"] for row in findings[:2]] == ["high", "high"]
    assert sum(row["severity"] == "medium" for row in findings) == 3
    assert findings[4]["evidence"]["invalid_empty_command_zero_rc"] == 6


def test_markdown_contains_required_judgments(result: dict) -> None:
    text = render_markdown(result)
    assert "330 / 330" in text
    assert "not <3%" in text
    assert "<15%" in text
    assert "No figure is included" in text
    assert "pending_independent_review" in text


def test_cli_reproduces_machine_readable_evidence(tmp_path: Path, result: dict) -> None:
    output = tmp_path / "results.json"
    markdown = tmp_path / "report.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "theme_adapp_1229_1630_86_evidence_audit.py"),
            "--repo-root",
            str(ROOT),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(completed.stdout)["summary"] == result["summary"]
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert markdown.read_text(encoding="utf-8") == render_markdown(result)


def test_tamper_fd_primitives_are_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root,
        SOURCE_FILES[0],
        lambda payload: payload["audit"]["audit"]["windows"][0]["fd"]["nose_len_mult"][
            "0.001"
        ].__setitem__(
            "J_plus",
            payload["audit"]["audit"]["windows"][0]["fd"]["nose_len_mult"]["0.001"]["J_plus"]
            + 1e-5,
        ),
    )
    failed = _failed_ids(run_audit(root))
    assert "audit.0.fd.nose_len_mult.0.001.gradient" in failed


def test_tamper_fd_summary_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root,
        SOURCE_FILES[0],
        lambda payload: payload["audit_summary"]["rows"][0].__setitem__("fd_max_rel_err", 0.01),
    )
    failed = _failed_ids(run_audit(root))
    assert "audit.summary.0.fd_max" in failed


def test_tamper_loop_final_state_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root, SOURCE_FILES[1], lambda payload: payload["x_final"].__setitem__("nose_len_mult", 1.0)
    )
    failed = _failed_ids(run_audit(root))
    assert "loop.x_final" in failed


def test_tamper_l120_delta_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root,
        SOURCE_FILES[2],
        lambda payload: payload.__setitem__("delta_cd", payload["delta_cd"] + 1e-6),
    )
    failed = _failed_ids(run_audit(root))
    assert "eval120.delta" in failed


def test_tamper_repeat_force_history_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)

    def mutate(payload: dict) -> None:
        payload["parts"][3]["fx"][-1]["fx"] += 1e-3

    _mutate(root, SOURCE_FILES[2], mutate)
    failed = _failed_ids(run_audit(root))
    assert "eval120.optimized.repeat_numeric.fx" in failed


def test_tamper_node_hour_total_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root,
        SOURCE_FILES[4],
        lambda payload: payload.__setitem__("run_node_hours", payload["run_node_hours"] + 1e-3),
    )
    failed = _failed_ids(run_audit(root))
    assert "optjobs.total" in failed


def test_tamper_container_equivalence_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root, SOURCE_FILES[5], lambda payload: payload["rows"][0].__setitem__("rel_fx_max", 1e-6)
    )
    failed = _failed_ids(run_audit(root))
    assert "shard_eq.0.fx_max" in failed


def test_tamper_remote_measurement_flag_is_detected(tmp_path: Path) -> None:
    root = _copy_sources(tmp_path)
    _mutate(
        root,
        SOURCE_FILES[7],
        lambda payload: payload["measurements"].__setitem__("remote_equivalence", True),
    )
    failed = _failed_ids(run_audit(root))
    assert "shard_remote.measurement.remote_equivalence" in failed

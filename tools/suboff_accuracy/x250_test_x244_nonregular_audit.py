from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = Path(__file__).with_name("x250_x244_nonregular_audit.py")


def _load_tool():
    spec = importlib.util.spec_from_file_location("_x250_focused_tests", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x250 = _load_tool()


@pytest.fixture(scope="session")
def payload():
    return x250.run_audit(ROOT)


def _invalid(payload, case_id):
    return next(item for item in payload["results"] if item["id"] == case_id)


def _honest(payload, case_id):
    return next(item for item in payload["honest_results"] if item["id"] == case_id)


def test_schema_and_scope(payload):
    assert payload["schema"] == "suboff-accuracy-x250-x244-nonregular-audit/v1"
    assert payload["scope"]["n_invalid_cases"] == 6
    assert payload["scope"]["n_honest_controls"] == 4
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0


def test_summary_thresholds(payload):
    summary = payload["summary"]
    assert summary["n_x244_fifo_timeout"] == 3
    assert summary["n_x244_other_reject"] == 3
    assert summary["n_x250_invalid_reject"] == 6
    assert summary["n_x250_within_timeout"] == 6
    assert summary["n_x244_honest_accept"] == 4
    assert summary["n_x250_honest_accept"] == 4
    assert summary["n_crashes"] == 0
    assert summary["thresholds_passed"] is True
    assert summary["target_gate_pass"] is False


@pytest.mark.parametrize("case_id", ["fifo_manifest", "fifo_report", "fifo_markdown"])
def test_x244_blocks_on_each_fifo(payload, case_id):
    result = _invalid(payload, case_id)
    assert result["kind"] == "fifo"
    assert result["x244"]["status"] == "timeout"
    assert result["x244"]["wall_s"] >= x250.TIMEOUT_S * 0.9
    assert result["x244_timeout"] is True


@pytest.mark.parametrize("case_id", ["directory_manifest", "symlink_report", "hardlink_markdown"])
def test_x244_rejects_other_non_regular_controls(payload, case_id):
    result = _invalid(payload, case_id)
    assert result["x244"]["status"] == "returned"
    assert result["x244"]["result"]["ok"] is False
    assert result["x244_rejected"] is True


@pytest.mark.parametrize("case", x250.INVALID_CASES, ids=lambda case: case["id"])
def test_x250_rejects_every_non_regular_case(payload, case):
    result = _invalid(payload, case["id"])
    assert result["x250"]["status"] == "returned"
    assert result["x250"]["result"]["ok"] is False
    assert result["x250_rejected"] is True
    assert result["x250_within_timeout"] is True
    assert result["x250"]["wall_s"] < x250.TIMEOUT_S
    assert result["x250"]["result"]["errors"]


@pytest.mark.parametrize("case", x250.HONEST_CASES, ids=lambda case: case["id"])
def test_honest_controls_are_accepted(payload, case):
    result = _honest(payload, case["id"])
    assert result["x244"]["status"] == "returned"
    assert result["x244"]["result"]["ok"] is True
    assert result["x250"]["status"] == "returned"
    assert result["x250"]["result"]["ok"] is True
    assert result["x244_accepted"] is True
    assert result["x250_accepted"] is True


def test_fifo_metadata_is_real():
    for case in x250.INVALID_CASES:
        if case["kind"] == "fifo":
            assert case["path"] in {x250.X62_MANIFEST, x250.X07_REPORT, x250.X07_MARKDOWN}


def test_safe_reader_accepts_regular_file(tmp_path):
    path = tmp_path / "regular.txt"
    path.write_text("ok", encoding="utf-8")
    snapshot = x250.read_regular_single_link(tmp_path, "regular.txt")
    assert snapshot["data"] == b"ok"
    assert snapshot["bytes"] == 2
    assert snapshot["identity"][3] == 1


def test_safe_reader_rejects_fifo_without_blocking(tmp_path):
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(ValueError, match="not a regular file before open"):
        x250.read_regular_single_link(tmp_path, "fifo")


def test_safe_reader_rejects_directory(tmp_path):
    (tmp_path / "directory").mkdir()
    with pytest.raises(ValueError, match="not a regular file before open"):
        x250.read_regular_single_link(tmp_path, "directory")


def test_safe_reader_rejects_symlink(tmp_path):
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    (tmp_path / "linked.txt").symlink_to(external)
    with pytest.raises(ValueError, match="not a regular file before open"):
        x250.read_regular_single_link(tmp_path, "linked.txt")


def test_safe_reader_rejects_hardlink(tmp_path):
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    os.link(external, tmp_path / "linked.txt")
    with pytest.raises(ValueError, match="hard-linked file"):
        x250.read_regular_single_link(tmp_path, "linked.txt")


def test_safe_reader_rejects_unsafe_relative_path(tmp_path):
    with pytest.raises(ValueError, match="unsafe relative path"):
        x250.read_regular_single_link(tmp_path, "../outside")


def test_safe_reader_rejects_absolute_path(tmp_path):
    with pytest.raises(ValueError, match="unsafe relative path"):
        x250.read_regular_single_link(tmp_path, str(tmp_path / "absolute"))


def test_cli_check_returns_zero_for_completed_audit():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--source-repo", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x244_fifo_timeout"] == 3
    assert summary["n_x250_invalid_reject"] == 6
    assert summary["thresholds_passed"] is True


def test_audit_has_no_remote_or_solver_work(payload):
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0
    assert payload["resource"]["solver_steps"] == 0


def test_markdown_render_is_deterministic(payload):
    rendered = x250.render_markdown(payload)
    assert rendered == x250.render_markdown(payload)
    assert "3/3" in rendered
    assert "6/6" in rendered
    assert "request changes" in rendered


def test_reviewed_artifact_hashes_are_present(payload):
    assert set(payload["reviewed_artifacts"]) == {
        x250.X244_TOOL,
        x250.X154_TOOL,
        x250.X240_TOOL,
        x250.X127_TOOL,
    }
    for digest in payload["reviewed_artifacts"].values():
        assert len(digest) == 64


def test_payload_does_not_leak_temporary_paths(payload):
    rendered = json.dumps(payload, ensure_ascii=False)
    assert str(ROOT) not in rendered
    assert "x250_fixture_" not in rendered
    assert "x154_archive_" not in rendered
    assert "external_X07" not in rendered


def test_fifo_cases_are_marked_non_regular(payload):
    for case_id in ("fifo_manifest", "fifo_report", "fifo_markdown"):
        metadata = _invalid(payload, case_id)["metadata"]
        assert metadata["is_fifo"] is True
        assert metadata["is_regular"] is False
        assert metadata["is_directory"] is False
        assert metadata["is_symlink"] is False


def test_non_fifo_metadata_matches_case(payload):
    directory = _invalid(payload, "directory_manifest")["metadata"]
    symlink = _invalid(payload, "symlink_report")["metadata"]
    hardlink = _invalid(payload, "hardlink_markdown")["metadata"]
    assert directory["is_directory"] is True
    assert symlink["is_symlink"] is True
    assert hardlink["nlink"] == 2
    assert hardlink["is_regular"] is True

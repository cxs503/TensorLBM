from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py"
SPEC = importlib.util.spec_from_file_location("x240_under_test", TOOL)
x240 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(x240)


@pytest.fixture(scope="module")
def payload():
    return x240.run_audit(ROOT)


def _case(payload, case_id):
    return next(item for item in payload["results"] if item["id"] == case_id)


def test_summary_matches_predeclared_thresholds(payload):
    summary = payload["summary"]
    assert summary == {
        "baseline_x154_reproduced": True,
        "n_crashes": 0,
        "n_honest_controls": 4,
        "n_invalid_cases": 12,
        "n_x154_correct_reject": 1,
        "n_x154_false_accept": 11,
        "n_x240_honest_accept": 4,
        "n_x240_invalid_reject": 12,
        "target_gate_pass": False,
        "thresholds_passed": True,
    }


def test_x154_baseline_is_reproduced(payload):
    assert payload["x154_baseline"]["reproduced"] is True
    summary = payload["x154_baseline"]["summary"]
    assert summary["n_x127_false_accept"] == 10
    assert summary["n_x154_invalid_reject"] == 10
    assert summary["n_x154_honest_accept"] == 4


@pytest.mark.parametrize("case", x240.INVALID_CASES, ids=lambda case: case["id"])
def test_each_invalid_case_is_rejected_by_x240(payload, case):
    result = _case(payload, case["id"])
    assert result["x240"]["ok"] is False
    assert result["x240"]["errors"]
    assert result["x240_false_accept"] is False
    assert result["crashes"] == 0


@pytest.mark.parametrize(
    "case_id",
    [
        "manifest_hardlink",
        "report_hardlink",
        "markdown_hardlink",
        "input_hardlink",
        "x127_tool_hardlink",
        "x62_tool_hardlink",
        "x07_tool_hardlink",
    ],
)
def test_hardlinks_are_false_accepted_by_x154(payload, case_id):
    result = _case(payload, case_id)
    assert result["x154"]["ok"] is True
    assert result["x154_false_accept"] is True
    assert result["metadata"]["is_symlink"] is False
    assert result["metadata"]["nlink"] == 2
    assert result["metadata"]["same_inode_as_external"] is True
    assert result["metadata"]["external_is_outside_archive"] is True
    assert any("hard-linked file is not allowed" in error for error in result["x240"]["errors"])


@pytest.mark.parametrize("case_id", ["x127_tool_symlink_exact", "x62_tool_symlink_exact"])
def test_exact_tool_symlinks_are_false_accepted_by_x154(payload, case_id):
    result = _case(payload, case_id)
    assert result["x154"]["ok"] is True
    assert result["metadata"]["is_symlink"] is True
    assert result["metadata"]["target_is_outside_archive"] is True
    assert any("symbolic link is not allowed" in error for error in result["x240"]["errors"])


def test_x07_tool_symlink_is_the_one_correct_x154_rejection(payload):
    result = _case(payload, "x07_tool_symlink_exact")
    assert result["x154"]["ok"] is False
    assert result["x154_correct_reject"] is True
    assert result["x154_false_accept"] is False
    assert result["x240"]["ok"] is False


def test_malicious_x127_symlink_bypasses_stale_hash_check(payload):
    result = _case(payload, "x127_tool_symlink_malicious_stale_hashes")
    assert result["x154"]["ok"] is True
    assert result["metadata"]["manifest_report_hash_stale"] is True
    assert result["metadata"]["report_physical_validation"] is True
    assert result["metadata"]["malicious_tool"] == x240.X127_TOOL
    assert result["x240"]["ok"] is False


def test_malicious_x62_symlink_rewrites_x07_during_target_check(payload):
    result = _case(payload, "x62_tool_symlink_malicious_stale_hashes")
    assert result["x154"]["ok"] is True
    assert result["metadata"]["manifest_report_hash_stale"] is True
    assert result["metadata"]["x07_tool_rewritten_by_target_gate"] is True
    assert result["metadata"]["malicious_tool"] == x240.X62_TOOL
    assert result["x240"]["ok"] is False


@pytest.mark.parametrize("case", x240.HONEST_CASES, ids=lambda case: case["id"])
def test_each_honest_case_is_accepted_by_both_gates(payload, case):
    result = _case(payload, case["id"])
    assert result["x154"]["ok"] is True
    assert result["x240"]["ok"] is True
    assert result["x240_false_reject"] is False
    assert result["crashes"] == 0


def test_single_link_checker_accepts_regular_file(tmp_path):
    path = tmp_path / "regular.txt"
    path.write_text("ok", encoding="utf-8")
    assert x240._single_link_errors(tmp_path, "regular.txt") == []


def test_single_link_checker_rejects_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    (root / "linked.txt").symlink_to(external)
    errors = x240._single_link_errors(root, "linked.txt")
    assert any("symbolic link" in error for error in errors)


def test_single_link_checker_rejects_hardlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    os.link(external, root / "linked.txt")
    errors = x240._single_link_errors(root, "linked.txt")
    assert any("hard-linked file" in error for error in errors)


def test_single_link_checker_rejects_symlinked_parent(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external_dir = tmp_path / "external_dir"
    external_dir.mkdir()
    (external_dir / "data.txt").write_text("ok", encoding="utf-8")
    (root / "docs").symlink_to(external_dir, target_is_directory=True)
    errors = x240._single_link_errors(root, "docs/data.txt")
    assert any("symbolic link" in error for error in errors)


def test_strict_gate_does_not_call_x154_after_boundary_failure(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for relative in (x240.X62_MANIFEST, x240.X07_REPORT, x240.X07_MARKDOWN, *x240.EXECUTED_TOOLS):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    external = tmp_path / "external_x127.py"
    external.write_text("raise RuntimeError('must not load')\n", encoding="utf-8")
    (root / x240.X127_TOOL).unlink()
    (root / x240.X127_TOOL).symlink_to(external)

    class MustNotLoad:
        def validate_strict(self, *args, **kwargs):
            raise AssertionError("X154 must not be called after boundary failure")

    result = x240.validate_strict(
        root,
        expected_generated_utc="2026-12-29T16:26:29.906949+00:00",
        x154_module=MustNotLoad(),
    )
    assert result["ok"] is False
    assert any("symbolic link" in error for error in result["errors"])


def test_cli_check_returns_one_for_real_target_defect():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--source-repo", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x154_false_accept"] == 11
    assert summary["n_x240_invalid_reject"] == 12
    assert summary["target_gate_pass"] is False


def test_audit_has_no_remote_or_solver_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0


def test_markdown_render_is_deterministic(payload):
    assert x240.render_markdown(payload) == x240.render_markdown(payload)
    assert "11/12" in x240.render_markdown(payload)
    assert "request changes" in x240.render_markdown(payload)


def test_reviewed_artifact_hashes_are_present(payload):
    artifacts = payload["fixture"]["reviewed_artifacts"]
    assert set(artifacts) == {
        x240.X127_TOOL,
        "docs/suboff_accuracy/X113_x87_provenance_audit.json",
        x240.X62_MANIFEST,
        x240.X07_REPORT,
        x240.X07_MARKDOWN,
    }
    for artifact in artifacts.values():
        assert len(artifact["pinned_sha256"]) == 64
        assert len(artifact["fixture_sha256"]) == 64


def test_target_hashes_match_preregistration():
    expected = {
        x240.X154_TOOL: "b64bacdad26efd48de4f4196d0001d657bd4856777a54522387781da62889e3e",
        "tools/suboff_accuracy/x154_test_x127_adversarial_audit.py": "4748af174383ca25faf122f279c02ad07fc6f303b1b1d68567fbe0ff1eafae77",
        "docs/suboff_accuracy/X154_x127_adversarial_audit.json": "7966efa6dc11281e12c186621189ae440f084a363cc63b38ab1bc79e31a2d8b8",
        "docs/suboff_accuracy/X154_x127_adversarial_audit.md": "256b67e78a3cdd4e7a40eea02013921b1c21da55754c0903885c86e5a469afb9",
        x240.PINNED_BUNDLE: "fbbd58016a2ff26dc4965e2ce849f89ee717d1ce4842f5fa31d9454a396772ee",
    }
    for relative, digest in expected.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest


def test_payload_does_not_leak_temporary_paths(payload):
    rendered = json.dumps(payload, ensure_ascii=False)
    assert "/tmp/" not in rendered
    assert str(ROOT) not in rendered

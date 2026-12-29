from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "theme-siteadapt-1229-1651-07_multinode_request_audit.py"
SPEC = importlib.util.spec_from_file_location("multinode_request_audit", MODULE_PATH)
assert SPEC and SPEC.loader
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def _write(tmp_path: Path, name: str, value: object) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _real_inputs() -> list[Path]:
    ladder = ROOT / "docs" / "evidence" / "suboff_multinode_ladder_2026-12"
    scaling = ROOT / "docs" / "evidence" / "suboff_multinode_scaling_2026-12"
    return [
        ladder / "ladder_summary.json",
        ladder / "submission_ledger.json",
        ladder / "attempt_mnsc3_1n_queue_timeout.json",
        ladder / "attempt_mnsc3_2n_queue_timeout.json",
        ladder / "attempt_mnsc3_4n_queue_timeout.json",
        scaling / "attempt_1n_mnsc2_1n.json",
        scaling / "rung_1n_fast_mnr3a4.json",
        scaling / "rung_2n_slow_mnr3a17.json",
    ]


def test_real_evidence_classifies_three_queue_timeouts_and_one_placement_failure() -> None:
    report = audit.build_report(_real_inputs(), full_node_cpus=592)
    counts = report["summary"]["classification_counts"]
    assert counts["queue_timeout"] == 3
    assert counts["placement_failure"] == 1
    assert counts["measured"] == 1
    assert counts["execution_failure"] == 1
    assert report["summary"]["n_unique_jobs"] == 6


def test_real_evidence_recomputes_queue_node_hours_within_ledger_rounding() -> None:
    report = audit.build_report(_real_inputs(), full_node_cpus=592)
    queue = [record for record in report["records"] if record["classification"] == "queue_timeout"]
    assert len(queue) == 3
    for record in queue:
        assert record["node_hours_delta"] is not None
        assert abs(record["node_hours_delta"]) <= 1e-4


def test_real_evidence_request_comparisons_are_exact() -> None:
    report = audit.build_report(_real_inputs(), full_node_cpus=592)
    assert report["summary"]["requested_cpus_per_node"] == [592]
    assert report["summary"]["observed_cpus_per_node"] == [256, 296]
    ratios = {row["observed_cpus_per_node"]: row["ratio"] for row in report["request_comparisons"]}
    assert ratios == {256: 2.3125, 296: 2.0}


def test_whole_node_one_scheduler_rank_is_low_risk() -> None:
    result = audit.assess_request(2, 592, 1, 592)
    assert result["request_class"] == "whole_node"
    assert result["placement_risk"] == "low"


def test_partial_node_multiple_scheduler_ranks_is_high_risk() -> None:
    result = audit.assess_request(1, 256, 16, 592)
    assert result["request_class"] == "partial_node"
    assert result["placement_risk"] == "high"


@pytest.mark.parametrize(
    "args",
    [
        (0, 592, 1, 592),
        (1, 0, 1, 592),
        (1, 592, 0, 592),
        (1, 592, 1, 0),
        (True, 592, 1, 592),
    ],
)
def test_assess_request_rejects_invalid_values(args: tuple) -> None:
    with pytest.raises(ValueError):
        audit.assess_request(*args)


def test_conflicting_duplicate_records_are_rejected(tmp_path: Path) -> None:
    first = _write(tmp_path, "first.json", {"job_id": "j1", "nodes": 1, "rc": 0})
    second = _write(tmp_path, "second.json", {"job_id": "j1", "nodes": 2, "rc": 0})
    with pytest.raises(ValueError, match="conflicting values"):
        audit.load_records([first, second])


def test_unknown_record_is_not_promoted_to_pass() -> None:
    record = audit.normalise_record({"job_id": "j-unknown", "sources": []})
    assert record["classification"] == "unknown"
    assert record["rc"] is None


def test_queue_alias_and_placement_error_are_classified() -> None:
    queue = audit.normalise_record(
        {
            "job_id": "q",
            "sources": [],
            "nodes": 2,
            "wait_budget_s": 60.0,
            "outcome": "queue_timeout_no_measurement",
        }
    )
    placement = audit.normalise_record(
        {
            "job_id": "p",
            "sources": [],
            "error": "fail to schedule resource, required count: 16, total count: 1",
            "rc": 255,
        }
    )
    assert queue["classification"] == "queue_timeout"
    assert queue["waited_s"] == 60.0
    assert queue["recomputed_node_hours"] == pytest.approx(2 * 60.0 / 3600.0)
    assert placement["classification"] == "placement_failure"


def test_cli_writes_deterministic_json(tmp_path: Path) -> None:
    source = _write(
        tmp_path,
        "input.json",
        {
            "machine_ledger": [
                {"job_id": "j1", "nodes": 1, "cpus_per_node": 592, "rc": 0, "steps_done": 2}
            ]
        },
    )
    out1 = tmp_path / "one.json"
    out2 = tmp_path / "two.json"
    assert audit.main(["--input", str(source), "--out", str(out1), "--full-node-cpus", "592"]) == 0
    assert audit.main(["--input", str(source), "--out", str(out2), "--full-node-cpus", "592"]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    payload = json.loads(out1.read_text(encoding="utf-8"))
    assert payload["schema"] == audit.SCHEMA_VERSION
    assert payload["summary"]["classification_counts"] == {"measured": 1}

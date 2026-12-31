"""Exercise the SP1-D1 acceptance analysis on archived solver output."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs" / "suboff_accuracy"
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))

import sp1_d1_analysis as analysis  # noqa: E402


def test_sp1_d1_continuity_rejects_archived_false_pass() -> None:
    audit = analysis.load_json(ARCHIVE / "X310_sp1_d1_gate_audit_series.json")
    published = analysis.load_json(ARCHIVE / "SP1_D1_results.json")
    for record in audit["sources"]:
        path = ARCHIVE / "SP1_data" / record["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path.name

    expected_failures = {"B0": (20, 22), "A1": (18, 14), "B2": (23, 24)}
    arms = {}
    for name, (odd_even_failures, nyquist_failures) in expected_failures.items():
        archived_arm = audit["arms"][name]
        jobs = [
            analysis.load_json(ARCHIVE / "SP1_data" / job["source_file"])
            for job in archived_arm["jobs"]
        ]
        arm = analysis.analyse_run(jobs, expected_steps=archived_arm["expected_steps"])
        arms[name] = arm
        gate = arm["gate"]
        continuity = gate["continuity"]
        assert published["arms"][name]["gate"]["pass"] == (name == "B0")
        assert arm["steps_ok"] and gate["sustained_two_flow_throughs"]
        assert continuity["n_windows"] == 40
        assert (continuity["odd_even_failures"], continuity["nyquist_failures"]) == (
            odd_even_failures,
            nyquist_failures,
        )
        assert not continuity["pass"] and not gate["pass"]
    assert arms["B0"]["gate"]["full_window"]["tool_gate_pass"]
    assert arms["B0"]["gate"]["late_half"]["tool_gate_pass"]
    assert not analysis.decide(arms)["d3_may_be_dispatched"]


def test_sp1_d1_continuity_covers_tail_and_rejects_incomplete_coverage() -> None:
    audit = analysis.load_json(ARCHIVE / "X310_sp1_d1_gate_audit_series.json")
    samples = audit["arms"]["B0"]["series"]["ke_roi"][:101]
    gate = analysis.stability_gate(samples, stitched_steps=101, flow_through_steps=50)
    assert gate["continuity"]["n_windows"] == 2
    assert gate["continuity"]["pass"]
    assert not analysis.stability_gate(samples, stitched_steps=102, flow_through_steps=50)["pass"]
    assert not analysis.stability_gate(samples, stitched_steps=101, flow_through_steps=51)["pass"]

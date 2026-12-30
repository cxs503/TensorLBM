"""Tests for the T04 multi-node fast-path request-form diagnosis tool.

Covers: evidence parsing, diagnosis-table completeness, root-cause detection,
corrected request-form feasibility, the dequeued predicate, and fail-closed
behaviour on malformed input.  The in-repo evidence cases run against the real
``docs/evidence`` tree; the fail-closed and synthetic cases build their own
fixtures in a temporary directory.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "theme-siteadapt-1230-1136-47_multinode_diag.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("mn_diag", TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mn = _load_tool()


# ---------------------------------------------------------------------------
# In-repo evidence
# ---------------------------------------------------------------------------

def test_collect_jobs_covers_all_five():
    jobs = mn.collect_jobs(REPO_ROOT)
    ids = sorted(j["job_id"] for j in jobs)
    assert ids == sorted([
        "mnsc3_1n", "mnsc3_2n", "mnsc3_4n", "mnr3a_4", "mnr3a_17",
    ])
    assert len(jobs) == 5


def test_table_completeness_and_columns():
    result = mn.diagnose(REPO_ROOT)
    assert result["n_jobs"] == 5
    cols = {
        "job_id", "campaign", "nodes", "cpus_per_node", "total_cores",
        "waited_s", "wall_s", "rc", "outcome", "node_hours", "dequeued",
        "source_file",
    }
    for row in result["table"]:
        assert cols.issubset(row.keys())
    # total_cores is always nodes * cpus_per_node
    for row in result["table"]:
        assert row["total_cores"] == row["nodes"] * row["cpus_per_node"]


def test_dequeued_flags():
    jobs = {j["job_id"]: j for j in mn.collect_jobs(REPO_ROOT)}
    # never dequeued: rc null, steps_done 0, wall == waited
    for jid in ("mnsc3_1n", "mnsc3_2n", "mnsc3_4n"):
        assert jobs[jid]["dequeued"] is False
        assert jobs[jid]["rc"] is None
    # dequeued: rc present (0 or 255)
    assert jobs["mnr3a_17"]["dequeued"] is True
    assert jobs["mnr3a_17"]["rc"] == 0
    assert jobs["mnr3a_4"]["dequeued"] is True
    assert jobs["mnr3a_4"]["rc"] == 255


def test_root_cause_supported():
    result = mn.diagnose(REPO_ROOT)
    root = result["root_cause"]
    assert root["supported"] is True
    assert root["cause"] == "total-core-count placed in the per-node field"
    assert root["max_dequeued_per_node"] == 296
    matched = {m["job_id"] for m in root["matches"]}
    assert matched == {"mnsc3_1n", "mnsc3_2n", "mnsc3_4n"}
    for m in root["matches"]:
        assert m["cpus_per_node"] == 592
        assert m["equals_total_of"] == "mnr3a_17"
        assert m["exceeds_max_dequeued_per_node"] == 296


def test_corrected_forms_preserve_total_592():
    result = mn.diagnose(REPO_ROOT)
    forms = {c["target_nodes"]: c for c in result["corrected_request_forms"]}
    assert set(forms) == {1, 2, 4}
    # 2 nodes: 592//2 = 296, feasible (== the successful mnr3a_17 form)
    assert forms[2]["cpus_per_node"] == 296
    assert forms[2]["total_cores"] == 592
    assert forms[2]["feasible"] is True
    # 4 nodes: 592//4 = 148, feasible
    assert forms[4]["cpus_per_node"] == 148
    assert forms[4]["total_cores"] == 592
    assert forms[4]["feasible"] is True
    # 1 node: 592//1 = 592 > capacity 296, infeasible
    assert forms[1]["cpus_per_node"] == 592
    assert forms[1]["feasible"] is False
    for c in result["corrected_request_forms"]:
        assert c["capacity_per_node"] == 296


def test_markdown_renders():
    result = mn.diagnose(REPO_ROOT)
    md = mn.render_markdown(result)
    assert "jobs covered: 5" in md
    assert "Supported" in md
    assert "mnsc3_2n" in md
    assert "feasible" in md


# ---------------------------------------------------------------------------
# dequeued predicate (unit)
# ---------------------------------------------------------------------------

def test_dequeued_predicate_unit():
    d = mn._dequeued
    assert d(None, 0, 100.0, 100.0) is False      # pending, wall==waited
    assert d(None, 0, 100.0, 150.0) is True       # ran longer than waited
    assert d(0, None, 100.0, 100.0) is True       # rc present
    assert d(None, 5, 100.0, 100.0) is True       # steps_done > 0
    assert d(None, None, None, None) is False     # no evidence of running


# ---------------------------------------------------------------------------
# Synthetic scenarios
# ---------------------------------------------------------------------------

def _job(job_id, nodes, cpus, rc, waited, wall, steps=None, nh=None):
    return {
        "job_id": job_id, "campaign": "syn", "source_file": "syn",
        "nodes": nodes, "cpus_per_node": cpus, "total_cores": nodes * cpus,
        "waited_s": waited, "wall_s": wall, "rc": rc, "outcome": "o",
        "node_hours": nh, "steps_done": steps,
        "dequeued": mn._dequeued(rc, steps, waited, wall),
    }


def test_root_cause_requires_both_sides():
    # only never-dequeued jobs -> not supported
    jobs = [_job("a", 2, 592, None, 100.0, 100.0, 0)]
    root = mn.identify_root_cause(jobs)
    assert root["supported"] is False
    # only dequeued jobs -> not supported
    jobs = [_job("b", 2, 296, 0, 10.0, 20.0, 100)]
    root = mn.identify_root_cause(jobs)
    assert root["supported"] is False


def test_root_cause_positive_synthetic():
    ran = _job("ran", 2, 296, 0, 10.0, 20.0, 100)   # total 592
    never = _job("never", 2, 592, None, 100.0, 100.0, 0)  # per-node 592
    root = mn.identify_root_cause([ran, never])
    assert root["supported"] is True
    assert root["max_dequeued_per_node"] == 296
    assert root["matches"][0]["equals_total_of"] == "ran"


def test_root_cause_negative_when_within_capacity():
    # never-dequeued per-node (100) does NOT exceed max dequeued (296)
    ran = _job("ran", 2, 296, 0, 10.0, 20.0, 100)
    never = _job("never", 2, 100, None, 100.0, 100.0, 0)
    root = mn.identify_root_cause([ran, never])
    assert root["supported"] is False


def test_corrected_form_non_integer_split():
    ran = _job("ran", 2, 296, 0, 10.0, 20.0, 100)   # total 592
    never = _job("never", 3, 592, None, 100.0, 100.0, 0)
    form = mn.corrected_request_form([ran, never], 3)
    # 592 // 3 = 197, not an integer split of 592
    assert form["integer_split"] is False
    assert form["feasible"] is False


# ---------------------------------------------------------------------------
# Fail-closed on malformed input
# ---------------------------------------------------------------------------

def _write_evidence(tmp: Path, ledger_subs, summaries=None):
    mn_dir = tmp / "docs" / "evidence" / "suboff_multinode_ladder_2026-12"
    mn_dir.mkdir(parents=True, exist_ok=True)
    (mn_dir / "submission_ledger.json").write_text(json.dumps({
        "campaign": "syn", "submissions": ledger_subs,
    }), encoding="utf-8")
    r3 = tmp / "docs" / "evidence" / "mn_r3"
    r3.mkdir(parents=True, exist_ok=True)
    for name, obj in (summaries or {}).items():
        (r3 / name).write_text(json.dumps(obj), encoding="utf-8")
    return tmp


def test_missing_file_fails_closed(tmp_path):
    # no evidence tree at all
    with pytest.raises(mn.InputError):
        mn.collect_jobs(tmp_path)


def test_malformed_json_fails_closed(tmp_path):
    mn_dir = tmp_path / "docs" / "evidence" / "suboff_multinode_ladder_2026-12"
    mn_dir.mkdir(parents=True)
    (mn_dir / "submission_ledger.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(mn.InputError):
        mn.collect_mnsc3(tmp_path)


def test_non_numeric_field_fails_closed(tmp_path):
    _write_evidence(tmp_path, [
        {"job_id": "x", "nodes": "two", "cpus_per_node": 592,
         "waited_s": 1.0, "wall_s": 1.0, "rc": None,
         "measurement": "m", "node_hours_requested": 1.0},
    ], summaries={
        "summary_mnr3a_4.json": {"job_id": "mnr3a_4", "nodes": 2,
                                 "cpus_per_node": 256, "waited_s": 1.0,
                                 "wall_s": 2.0, "rc": 255, "arm": "p",
                                 "node_hours": 0.1},
        "summary_mnr3a_17.json": {"job_id": "mnr3a_17", "nodes": 2,
                                  "cpus_per_node": 296, "waited_s": 1.0,
                                  "wall_s": 2.0, "rc": 0, "arm": "p",
                                  "node_hours": 0.1},
    })
    with pytest.raises(mn.InputError):
        mn.collect_jobs(tmp_path)


def test_empty_submissions_fails_closed(tmp_path):
    _write_evidence(tmp_path, [], summaries={
        "summary_mnr3a_4.json": {"job_id": "mnr3a_4", "nodes": 2,
                                 "cpus_per_node": 256, "waited_s": 1.0,
                                 "wall_s": 2.0, "rc": 255, "arm": "p",
                                 "node_hours": 0.1},
        "summary_mnr3a_17.json": {"job_id": "mnr3a_17", "nodes": 2,
                                  "cpus_per_node": 296, "waited_s": 1.0,
                                  "wall_s": 2.0, "rc": 0, "arm": "p",
                                  "node_hours": 0.1},
    })
    with pytest.raises(mn.InputError):
        mn.collect_mnsc3(tmp_path)


def test_main_exit_code_on_bad_root(tmp_path, capsys):
    rc = mn.main(["--repo-root", str(tmp_path)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "INPUT_ERROR" in err

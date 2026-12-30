"""Regression tests for the SUBOFF fast-CPU thread-budget fail-closed gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FAST = _load("theme_siteadapt_thread_budget_fast", SRC / "tensorlbm" / "suboff_fast_cpu.py")
AUDIT = _load(
    "theme_siteadapt_thread_budget_audit",
    ROOT / "tools" / "theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py",
)
EVIDENCE = (
    ROOT
    / "docs"
    / "theme-siteadapt-1230-0727-15_suboff_thread_budget"
    / "theme-siteadapt-1230-0727-15_post_fix.json"
)
PRE_FIX = (
    ROOT
    / "docs"
    / "theme-siteadapt-1230-0727-15_suboff_thread_budget"
    / "theme-siteadapt-1230-0727-15_pre_fix.json"
)


def _config(*, P: int, threads: int, pin: str = "none") -> FAST.SuboffFastConfig:
    return FAST.SuboffFastConfig(L=4, steps=1, P=P, threads=threads, pin=pin)


@pytest.mark.parametrize(
    "P,threads,pin,affinity,node_cpus,message",
    [
        (1, 3, "none", {0, 1}, None, "exceeds per-rank CPU budget=2"),
        (1, 3, "numa", {0, 1}, [[0, 1]], "exceeds per-rank CPU budget=2"),
        (2, 2, "none", {0, 1}, None, "exceeds per-rank CPU budget=1"),
        (2, 2, "numa", {0, 1}, [[0, 1], None], "exceeds per-rank CPU budget=1"),
        (3, 1, "none", {0, 1}, None, "at least one CPU per rank"),
        (3, 1, "numa", {0, 1}, [[0, 1], None, None], "at least one CPU per rank"),
        (1, 4, "none", {0, 1}, None, "exceeds per-rank CPU budget=2"),
        (2, 3, "none", {0, 1}, None, "exceeds per-rank CPU budget=1"),
    ],
)
def test_invalid_thread_budgets_fail_closed(
    monkeypatch, P, threads, pin, affinity, node_cpus, message
):
    monkeypatch.setattr(FAST.os, "sched_getaffinity", lambda _pid: set(affinity))
    if node_cpus is not None:
        monkeypatch.setattr(FAST, "numa_cpus", lambda rank, values=node_cpus: values[rank])
    with pytest.raises(ValueError, match=message):
        FAST._resolve_thread_budget(_config(P=P, threads=threads, pin=pin))


@pytest.mark.parametrize(
    "P,threads,pin,affinity,node_cpus,expected",
    [
        (1, 1, "none", {0, 1}, None, (2, 1, "affinity", 2)),
        (1, 2, "none", {0, 1}, None, (2, 2, "affinity", 2)),
        (2, 1, "none", {0, 1}, None, (1, 1, "affinity", 2)),
        (2, 0, "none", {0, 1, 2, 3}, None, (2, 2, "affinity", 4)),
        (2, 2, "numa", {0, 1, 2, 3}, [[0, 1], [2, 3]], (2, 2, "numa", 4)),
        (1, 0, "numa", {0, 1, 2, 3}, [[0, 1, 2, 3]], (4, 2, "numa", 4)),
    ],
)
def test_valid_thread_budgets_record_effective_policy(
    monkeypatch, P, threads, pin, affinity, node_cpus, expected
):
    monkeypatch.setattr(FAST.os, "sched_getaffinity", lambda _pid: set(affinity))
    if node_cpus is not None:
        monkeypatch.setattr(FAST, "numa_cpus", lambda rank, values=node_cpus: values[rank])
    budget = FAST._resolve_thread_budget(_config(P=P, threads=threads, pin=pin))
    assert (
        budget["allowed_per_rank"],
        budget["effective"],
        budget["placement"],
        budget["total_allowed_cpus"],
    ) == expected
    assert budget["requested"] == threads
    assert budget["ranks"] == P
    assert budget["affinity_cpus"] == len(affinity)


@pytest.mark.parametrize("P,threads", [(1, 3), (2, 2), (3, 1)])
def test_invalid_budget_precedes_shared_memory_and_worker_start(monkeypatch, P, threads):
    monkeypatch.setattr(FAST.os, "sched_getaffinity", lambda _pid: {0, 1})
    monkeypatch.setattr(FAST, "numa_cpus", lambda _rank: None)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("allocation or worker start reached before thread-budget rejection")

    monkeypatch.setattr(FAST.shared_memory, "SharedMemory", forbidden)
    monkeypatch.setattr(FAST.multiprocessing, "get_context", forbidden)
    with pytest.raises(ValueError):
        FAST.run_suboff_fast(_config(P=P, threads=threads, pin="none"))


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _valid_result(doc: dict) -> dict:
    return next(result for result in doc["results"] if result["id"] == "p1_none_t2")


def test_post_fix_evidence_passes_strict_gate():
    assert AUDIT.check_audit(EVIDENCE) == []


def test_pre_fix_evidence_is_not_accepted_as_a_pass():
    errors = AUDIT.check_audit(PRE_FIX)
    assert errors
    assert any("invalid case was not rejected" in error for error in errors)


@pytest.mark.parametrize(
    "mutation",
    [
        "invalid_accepted",
        "fx_drift",
        "missing_budget",
        "effective_mismatch",
        "source_commit",
    ],
)
def test_gate_rejects_material_evidence_mutations(mutation):
    doc = copy.deepcopy(_evidence())
    if mutation == "invalid_accepted":
        doc["results"][0]["accepted"] = True
        doc["results"][0]["rejected_value_error"] = False
    elif mutation == "fx_drift":
        doc["summary"]["valid_max_fx_rel_delta"] = 2.0e-12
    elif mutation == "missing_budget":
        del _valid_result(doc)["worker"]["record"]["thread_budget"]
    elif mutation == "effective_mismatch":
        _valid_result(doc)["worker"]["record"]["thread_budget"]["effective"] = 1
    elif mutation == "source_commit":
        doc["source_commit"] = "not-a-sha"
    # check_audit reads from disk, so exercise the same predicate on a temp file.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mutated.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        errors = AUDIT.check_audit(path)
    assert errors, mutation

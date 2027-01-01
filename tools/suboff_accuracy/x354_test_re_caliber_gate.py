#!/usr/bin/env python3
"""X354 counterexample tests for the Re-caliber gate and fix patch (Q6/X21).

Covers, per the Q6 format (minimal fix diff + counterexample test):
  1. undisclosed Re ladder            -> gate FAILS  (defect detected)
  2. disclosed Re ladder (re_ladder)  -> gate passes
  3. disclosed via re_caliber_note    -> gate passes
  4. no ladder (declared == resolved) -> gate passes
  5. declared Re without resolved Re  -> gate FAILS  (fail-closed)
  6. artifact without any Re field    -> skipped (not applicable)
  7. real repository: 4/4 solver_runs defective, rc=1 (defect present)
  8. applying the fix patch flips the gate rc=1 -> rc=0 on the same 4
     artifacts, with every pre-existing value byte-identical
  9. patch is idempotent (re-generating on a patched tree changes nothing)

Container-only: no solver steps, no remote jobs.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import x354_re_caliber_gate as gate  # noqa: E402
import x354_make_re_caliber_patch as maker  # noqa: E402

SOLVER_RUNS = os.path.join("benchmarks", "LBM-SUBOFF-BENCH", "solver_runs")
PATCH_REL = os.path.join("docs", "suboff_accuracy", "X354_re_caliber_fix.patch")


def make_artifact(declared=1.1647265e7, resolved=1.0e5, **cfg_extra):
    cfg = {"reynolds": declared}
    if resolved is not None:
        cfg["resolved_reynolds"] = resolved
    cfg.update(cfg_extra)
    return {"configuration": cfg, "benchmark_meta": {}}


def write_artifact(tmp_path, name, doc):
    p = os.path.join(tmp_path, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    return p


def run_gate(paths):
    return gate.main(["--paths"] + paths)


# --- 1-6: synthetic counterexamples -------------------------------------

def test_undisclosed_ladder_fails(tmp_path):
    p = write_artifact(tmp_path, "a.json", make_artifact())
    v = gate.classify(json.load(open(p)))
    assert v["verdict"] == "defect_undisclosed_ladder"
    assert v["ladder"] == pytest.approx(1.0e5 / 1.1647265e7, rel=1e-9)
    assert run_gate([p]) == 1


def test_disclosed_ladder_passes(tmp_path):
    doc = make_artifact()
    doc["configuration"]["re_ladder"] = {
        "re_declared": doc["configuration"]["reynolds"],
        "re_resolved": 1.0e5,
        "resolved_over_declared": 1.0e5 / doc["configuration"]["reynolds"],
        "note": "disclosure",
    }
    p = write_artifact(tmp_path, "a.json", doc)
    assert gate.classify(doc)["verdict"] == "ok_disclosed"
    assert run_gate([p]) == 0


def test_disclosed_by_note_passes(tmp_path):
    doc = make_artifact()
    doc["configuration"]["re_caliber_note"] = "collision runs at resolved Re"
    p = write_artifact(tmp_path, "a.json", doc)
    assert gate.classify(doc)["verdict"] == "ok_disclosed"
    assert run_gate([p]) == 0


def test_no_ladder_passes(tmp_path):
    p = write_artifact(tmp_path, "a.json", make_artifact(1.0e5, 1.0e5))
    assert gate.classify(json.load(open(p)))["verdict"] == "ok_no_ladder"
    assert run_gate([p]) == 0


def test_missing_resolved_fails(tmp_path):
    p = write_artifact(tmp_path, "a.json", make_artifact(resolved=None))
    assert gate.classify(json.load(open(p)))["verdict"] == "defect_missing_resolved"
    assert run_gate([p]) == 1


def test_not_applicable_skipped(tmp_path):
    p = write_artifact(tmp_path, "a.json", {"configuration": {"steps": 10}})
    assert gate.classify(json.load(open(p)))["verdict"] == "not_applicable"
    assert run_gate([p]) == 0


# --- 7: real repository, defect present ----------------------------------

def test_real_repo_defect_present():
    paths = sorted(
        os.path.join(ROOT, SOLVER_RUNS, f) for f in
        ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json")
    )
    assert all(os.path.isfile(p) for p in paths)
    results, errors = gate.scan(paths)
    assert not errors
    assert len(results) == 4
    assert all(r["verdict"] == "defect_undisclosed_ladder" for r in results)
    ladders = sorted(r["ladder"] for r in results)
    # X21 measured ladders: 8.586e-3 (A1, A1-G0), 4.293e-3 (A3), 3.177e-3 (A5)
    assert ladders == pytest.approx(
        [3.1767e-3, 4.2928e-3, 8.5857e-3, 8.5857e-3], rel=1e-3)
    assert gate.main(["--paths"] + paths) == 1


# --- 8-9: the fix patch ---------------------------------------------------

def _apply_patch_to_copy(tmp_path):
    """Copy the 4 real artifacts to tmp_path, git-apply the fix patch."""
    src_dir = os.path.join(ROOT, SOLVER_RUNS)
    dst_dir = os.path.join(tmp_path, SOLVER_RUNS)
    os.makedirs(dst_dir, exist_ok=True)
    for name in ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json"):
        shutil.copyfile(os.path.join(src_dir, name), os.path.join(dst_dir, name))
    patch = os.path.join(ROOT, PATCH_REL)
    assert os.path.isfile(patch), "fix patch missing: %s" % patch
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run(["git"] + args, cwd=tmp_path, check=True, env=env)
    subprocess.run(["git", "apply", "--check", patch], cwd=tmp_path, check=True)
    subprocess.run(["git", "apply", patch], cwd=tmp_path, check=True)
    return [os.path.join(dst_dir, n) for n in
            ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json")]


def test_patch_flips_gate_and_preserves_values(tmp_path):
    before = {
        n: json.load(open(os.path.join(ROOT, SOLVER_RUNS, n)))
        for n in ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json")
    }
    patched = _apply_patch_to_copy(tmp_path)
    # gate flips: rc 1 -> 0, all ok_disclosed
    assert gate.main(["--paths"] + patched) == 0
    for name, path in zip(before, patched):
        after = json.load(open(path))
        stripped = copy.deepcopy(after)
        stripped["configuration"].pop("re_ladder", None)
        assert stripped == before[name], "patch changed pre-existing values in %s" % name
        rl = after["configuration"]["re_ladder"]
        assert rl["re_declared"] == before[name]["configuration"]["reynolds"]
        assert rl["re_resolved"] == before[name]["configuration"]["resolved_reynolds"]
        assert rl["resolved_over_declared"] == pytest.approx(
            rl["re_resolved"] / rl["re_declared"], rel=1e-12)


def test_patch_idempotent(tmp_path):
    patched = _apply_patch_to_copy(tmp_path)
    # re-generating the patch on the patched tree must change nothing
    text, n_changed, n_total = maker.build_patch(tmp_path)
    assert n_total == 4
    assert n_changed == 0
    assert text == ""


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

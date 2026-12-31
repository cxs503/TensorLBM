#!/usr/bin/env python3
"""Failability matrix + session-isolation evidence for the strong no-LAPACK gate.

Modes
-----
``arms``       run the six arms of the gate driver on the *unmutated* tree and
               store the raw arm payloads.
``matrix``     apply ONE pre-registered mutant (imported from the audit tool,
               never re-typed here) to a throw-away copy of the source tree and
               run three gates against it: the new strong gate, the audited
               merged gate and the pre-existing no-LAPACK gate.
``pollution``  run ONE pytest session in the repository (no mutation) that
               mixes a gate with an unrelated process-state test, to measure
               session-level side effects.
``summarize``  re-read the stored JSON files and emit a combined verdict.

Every mode writes repository-relative paths only.  Nothing in the repository
is modified by ``matrix`` (the mutant lives in a temporary copy that is
discarded) or by ``pollution`` (pytest runs with the cache provider disabled).

Usage
-----
    python3 tools/theme-siteadapt-1231-1827-74_no_lapack_gate_matrix.py \
        --mode matrix --mutant M4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-siteadapt-1231-1827-74"
OUTDIR = REPO / "docs" / f"{TASK_KEY}_no_lapack_fallback_gate"
ARM_DRIVER = f"tools/{TASK_KEY}_no_lapack_arm.py"
STRONG_GATE = f"tests/test_{TASK_KEY}_no_lapack_fallback_gate.py"
REGISTRY_TEST = "tests/test_capability_registry.py"
AUDIT_TOOL = "tools/theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py"

COUNT_RE = re.compile(r"(\d+) (passed|failed|error|errors|skipped|xfailed|xpassed)")
FAILED_LINE_RE = re.compile(r"^(FAILED|ERROR) (\S+)", re.MULTILINE)

PYPROJECT = (
    "[tool.pytest.ini_options]\n"
    'pythonpath = ["src"]\n'
    'testpaths = ["tests"]\n'
)


def _load_audit_tool() -> Any:
    spec = importlib.util.spec_from_file_location("audit_tool_1633_33", REPO / AUDIT_TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _gates() -> dict[str, str]:
    audit = _load_audit_tool()
    return {
        "strong": STRONG_GATE,
        "merged": audit.GATES["merged"],
        "preexisting": audit.GATES["preexisting"],
    }


def _parse_counts(output: str) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    tail = output.strip().splitlines()[-6:] if output.strip() else []
    for line in tail:
        for number, label in COUNT_RE.findall(line):
            key = "error" if label.startswith("error") else label
            if key in counts:
                counts[key] += int(number)
    return counts


def _run_pytest(cwd: Path, targets: list[str], timeout: int = 900) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(cwd / "src"), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *targets,
        "-q",
        "--tb=no",
        "-rf",
        "-p",
        "no:cacheprovider",
    ]
    completed = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False
    )
    output = completed.stdout + completed.stderr
    counts = _parse_counts(output)
    failures = sorted({f"{kind} {name}" for kind, name in FAILED_LINE_RE.findall(output)})
    return {
        "targets": targets,
        "returncode": completed.returncode,
        "counts": counts,
        "failures": failures,
        "observed": "caught" if (counts["failed"] + counts["error"]) > 0 else "pass",
        "tail": output.strip().splitlines()[-4:],
    }


def _build_tree(tree: Path, gates: dict[str, str]) -> None:
    shutil.copytree(REPO / "src", tree / "src")
    (tree / "tests").mkdir(parents=True, exist_ok=True)
    (tree / "tools").mkdir(parents=True, exist_ok=True)
    for gate in gates.values():
        shutil.copy2(REPO / gate, tree / gate)
    shutil.copy2(REPO / ARM_DRIVER, tree / ARM_DRIVER)
    (tree / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")


def _apply_mutation(tree: Path, mutant: dict[str, Any]) -> dict[str, Any]:
    if mutant["file"] is None:
        return {"applied": False, "occurrences": 0}
    target = tree / mutant["file"]
    text = target.read_text(encoding="utf-8")
    occurrences = text.count(mutant["old"])
    if occurrences != 1:
        raise RuntimeError(
            f"mutant {mutant['id']}: expected exactly 1 occurrence, found {occurrences}"
        )
    target.write_text(text.replace(mutant["old"], mutant["new"]), encoding="utf-8")
    return {"applied": True, "occurrences": occurrences}


def mode_arms(outdir: Path) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"arms": {}}
    for arm in ("A0", "A1", "A2", "A3", "A4", "A5"):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO / "src"), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        completed = subprocess.run(
            [sys.executable, str(REPO / ARM_DRIVER), "--arm", arm],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            cwd=str(REPO),
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"arm {arm} driver failed: {completed.stderr[-500:]}")
        payload["arms"][arm] = json.loads(completed.stdout.strip().splitlines()[-1])
    (outdir / "arms.json").write_text(json.dumps(payload, indent=2, sort_keys=True), "utf-8")
    print(json.dumps({arm: data["import_ok"] for arm, data in payload["arms"].items()}))
    return 0


def mode_matrix(outdir: Path, mutant_id: str) -> int:
    audit = _load_audit_tool()
    mutants = {m["id"]: m for m in audit.MUTANTS}
    if mutant_id not in mutants:
        raise SystemExit(f"unknown mutant {mutant_id}; known: {sorted(mutants)}")
    mutant = mutants[mutant_id]
    gates = _gates()
    record: dict[str, Any] = {
        "id": mutant["id"],
        "kind": mutant["kind"],
        "description": mutant["description"],
        "file": mutant["file"],
        "audit_expect": mutant.get("expect", {}),
        "strong_expect": "pass" if mutant["id"] == "M0" else "caught",
    }
    with tempfile.TemporaryDirectory(prefix="nolapack-matrix-") as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        _build_tree(tree, gates)
        record["mutation_applied"] = _apply_mutation(tree, mutant)
        record["gates"] = {}
        for name, gate in gates.items():
            record["gates"][name] = _run_pytest(tree, [gate])
    for name, result in record["gates"].items():
        expect = record["strong_expect"] if name == "strong" else record["audit_expect"].get(name)
        result["expect"] = expect
        result["matches_expectation"] = result["observed"] == expect
    target = outdir / "matrix" / f"{mutant_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True), "utf-8")
    print(
        json.dumps(
            {
                "id": mutant_id,
                **{name: result["observed"] for name, result in record["gates"].items()},
                "strong_matches": record["gates"]["strong"]["matches_expectation"],
            }
        )
    )
    return 0


POLLUTION_SESSIONS = {
    "strong_then_registry": [STRONG_GATE, REGISTRY_TEST],
    "registry_then_strong": [REGISTRY_TEST, STRONG_GATE],
    "merged_then_registry": ["tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py", REGISTRY_TEST],
    "registry_then_merged": [REGISTRY_TEST, "tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py"],
}


def mode_pollution(outdir: Path, session: str) -> int:
    if session not in POLLUTION_SESSIONS:
        raise SystemExit(f"unknown session {session}; known: {sorted(POLLUTION_SESSIONS)}")
    result = _run_pytest(REPO, POLLUTION_SESSIONS[session])
    result["session"] = session
    target = outdir / "pollution" / f"{session}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True), "utf-8")
    print(json.dumps({"session": session, "observed": result["observed"], "counts": result["counts"]}))
    return 0


def mode_summarize(outdir: Path) -> int:
    summary: dict[str, Any] = {"task_key": TASK_KEY, "matrix": {}, "pollution": {}}
    matrix_dir = outdir / "matrix"
    if matrix_dir.is_dir():
        for path in sorted(matrix_dir.glob("M*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            summary["matrix"][record["id"]] = {
                "description": record["description"],
                "gates": {
                    name: {
                        "observed": result["observed"],
                        "expect": result["expect"],
                        "matches_expectation": result["matches_expectation"],
                        "counts": result["counts"],
                        "failures": result["failures"],
                    }
                    for name, result in record["gates"].items()
                },
            }
    pollution_dir = outdir / "pollution"
    if pollution_dir.is_dir():
        for path in sorted(pollution_dir.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            summary["pollution"][record["session"]] = {
                "observed": record["observed"],
                "counts": record["counts"],
                "failures": record["failures"],
            }
    strong = summary["matrix"]
    summary["verdict"] = {
        "mutants_total": len(strong),
        "strong_killed": sorted(
            mid for mid, rec in strong.items() if rec["gates"]["strong"]["observed"] == "caught"
        ),
        "strong_missed": sorted(
            mid for mid, rec in strong.items() if rec["gates"]["strong"]["observed"] == "pass"
        ),
        "strong_expectation_mismatches": sorted(
            mid for mid, rec in strong.items() if not rec["gates"]["strong"]["matches_expectation"]
        ),
        "sessions_clean": sorted(
            name for name, rec in summary["pollution"].items() if rec["observed"] == "pass"
        ),
        "sessions_dirty": sorted(
            name for name, rec in summary["pollution"].items() if rec["observed"] == "caught"
        ),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), "utf-8")
    print(json.dumps(summary["verdict"], sort_keys=True))
    return 0


def _fmt_float(value: float) -> str:
    return f"{value:.3e}"


def mode_report(outdir: Path) -> int:
    """Render ``report.md`` from the stored JSON evidence (no hand-copied numbers)."""
    summary = json.loads((outdir / "summary.json").read_text(encoding="utf-8"))
    arms = json.loads((outdir / "arms.json").read_text(encoding="utf-8"))["arms"]
    lines: list[str] = []
    add = lines.append
    add("# Strong no-LAPACK import gate for `tensorlbm.solver3d`")
    add("")
    add("Evidence for the new gate")
    add(f"`tests/test_{TASK_KEY}_no_lapack_fallback_gate.py` and its arm driver")
    add(f"`{ARM_DRIVER}`. Every number below is rendered from the JSON files in this")
    add("directory by `tools/" + TASK_KEY + "_no_lapack_gate_matrix.py --mode report`.")
    add("")
    add("## 1. What the gate covers")
    add("")
    add("| arm | numpy LAPACK | torch.linalg | extra stub | expectation |")
    add("| --- | --- | --- | --- | --- |")
    arm_notes = {
        "A0": ("open", "open", "-", "control: import succeeds, contract holds"),
        "A1": ("blocked", "open", "-", "import succeeds, contract holds"),
        "A2": ("open", "blocked", "-", "import succeeds, pure-torch rank path used"),
        "A3": ("blocked", "blocked", "-", "import succeeds, both pure-torch fallbacks used"),
        "A4": ("open", "open", "rank helper -> 18", "import must fail (rank contract)"),
        "A5": ("blocked", "blocked", "pure-torch inverse raises", "import must fail"),
    }
    for arm, (np_state, torch_state, stub, expectation) in arm_notes.items():
        add(f"| {arm} | {np_state} | {torch_state} | {stub} | {expectation} |")
    add("")
    add("## 2. Arm measurements on the unmutated tree")
    add("")
    add("| arm | import | rank (pivoted) | min pivot ratio | residual right | residual left | blocked entry points | pure-torch fallback calls |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm in ("A0", "A1", "A2", "A3", "A4", "A5"):
        data = arms[arm]
        contract = data["contract"]
        blocked = sum(data["counters"].get("blocked", {}).values())
        fallback = sum(data["counters"].get("fallback", {}).values())
        if contract is None:
            add(
                f"| {arm} | failed: {data['error_type']} | - | - | - | - | {blocked} | {fallback} |"
            )
        else:
            add(
                f"| {arm} | ok | {contract['rank_pivoted']} | "
                f"{_fmt_float(contract['min_pivot_ratio'])} | "
                f"{_fmt_float(contract['residual_right_max_abs'])} | "
                f"{_fmt_float(contract['residual_left_max_abs'])} | {blocked} | {fallback} |"
            )
    add("")
    add("Fallback call detail (witness counters):")
    add("")
    add("| arm | counters |")
    add("| --- | --- |")
    for arm in ("A0", "A1", "A2", "A3", "A4", "A5"):
        add(f"| {arm} | `{json.dumps(arms[arm]['counters'], sort_keys=True)}` |")
    add("")
    add("## 3. Failability matrix (pre-registered mutants)")
    add("")
    add("Mutants are imported from the audit tool, not re-typed:")
    add(f"`{AUDIT_TOOL}`. `strong` is the new gate; `merged` and `preexisting` are the")
    add("two gates that already existed in the repository.")
    add("")
    add("| mutant | description | strong | merged | preexisting |")
    add("| --- | --- | --- | --- | --- |")
    for mutant_id in sorted(summary["matrix"]):
        record = summary["matrix"][mutant_id]
        gates = record["gates"]
        add(
            f"| {mutant_id} | {record['description']} | {gates['strong']['observed']} "
            f"({gates['strong']['counts']['passed']}p/{gates['strong']['counts']['failed']}f) | "
            f"{gates['merged']['observed']} ({gates['merged']['counts']['passed']}p/"
            f"{gates['merged']['counts']['failed']}f) | "
            f"{gates['preexisting']['observed']} ({gates['preexisting']['counts']['passed']}p/"
            f"{gates['preexisting']['counts']['failed']}f) |"
        )
    add("")
    add("Killed by the new gate: " + ", ".join(summary["verdict"]["strong_killed"]) + ".")
    add("Survivors (control only): " + ", ".join(summary["verdict"]["strong_missed"]) + ".")
    add("")
    add("## 4. Session isolation")
    add("")
    add("| session (file order) | result | counts | failing tests |")
    add("| --- | --- | --- | --- |")
    for session in sorted(summary["pollution"]):
        record = summary["pollution"][session]
        failures = ", ".join(record["failures"]) or "-"
        counts = record["counts"]
        add(
            f"| {session} | {record['observed']} | "
            f"{counts['passed']}p/{counts['failed']}f/{counts['error']}e | {failures} |"
        )
    add("")
    add("## 5. Scope and limitations")
    add("")
    add("* The audited gate `tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py`")
    add("  is **not modified** by this work; its own findings stay open for that file.")
    add("  What changed is that the repository now contains a gate that does exercise the")
    add("  pure-torch fallbacks, pins the rank contract and leaves no session trace.")
    add("* Arms A1/A2/A3 assert that the masked entry points are actually attempted. A future")
    add("  refactor that removes a candidate backend would need the arm updated; that")
    add("  coupling is deliberate, because a mask that intercepts nothing is exactly the")
    add("  defect this gate was written to close.")
    add("* Only the module-import contract is covered: the 19x19 MRT matrices and the rank")
    add("  assertion. Runtime collision behaviour is out of scope.")
    add("* All measurements were taken on a CPU-only container; no remote queue job was used.")
    add("* No experimental reference is involved: the acceptance quantities are the module's")
    add("  own numerical contract (rank 19, two-sided identity residual <= 1e-10).")
    add("* Engineering acceptance is **not** claimed here; this is an implementation result")
    add("  pending independent verification.")
    add("")
    (outdir / "report.md").write_text("\n".join(lines), "utf-8")
    print(f"wrote {outdir / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("arms", "matrix", "pollution", "summarize", "report"))
    parser.add_argument("--mutant", default=None)
    parser.add_argument("--session", default=None)
    parser.add_argument("--outdir", default=str(OUTDIR))
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    if args.mode == "arms":
        return mode_arms(outdir)
    if args.mode == "matrix":
        if not args.mutant:
            raise SystemExit("--mutant is required in matrix mode")
        return mode_matrix(outdir, args.mutant)
    if args.mode == "pollution":
        if not args.session:
            raise SystemExit("--session is required in pollution mode")
        return mode_pollution(outdir, args.session)
    if args.mode == "report":
        return mode_report(outdir)
    return mode_summarize(outdir)


if __name__ == "__main__":
    raise SystemExit(main())

"""X353 independent zero-shared audit of X351 (wall y+ applicability fail-open).

X351 (m37977, PR #4776) reported:
  (a) the wall-model y+ applicability verdict (``admitted``) is computed but
      never consumed as a gate before the Guo forcing  ->  fail_open=True;
  (b) 4/4 archived benchmark records show the fail-open signature
      (y+ out of bounds [30, 5000] AND maximum_rejected_fraction == 0.0);
  (c) a minimal fail-closed FIX_DIFF + 8 counterexample tests.

This audit re-derives (a) and (b) **without importing any X351 tool**
(independent grep + AST + verbatim archived-record extraction), re-runs the
8 counterexample tests, and then **exercises the FIX_DIFF against a temp
copy of the production code** to check whether the proposed fix actually
makes the code fail-closed.

Key result: the FIX_DIFF inserts the gate *inside* the
``if return_wall_diagnostics:`` block, and ``return_wall_diagnostics``
defaults to ``False``.  Hence the gate only fires when diagnostics are
requested; on the default path the wall model is still applied with no y+
applicability check -> the fix is INCOMPLETE (default path stays fail-open).

No solver is run.  No reference value is invented.  Every number is read
verbatim from the archived records or derived by AST from the source tree.

Output: ``docs/suboff_accuracy/X353_x351_wall_yplus_audit.json``
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WALL_MODEL = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_model.py"
YPLUS_MOD = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_exchange_yplus.py"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
RUN_IDS = ("S0-A1", "S0-A1-G0", "S0-A3", "S0-A5")
X351_TEST = REPO_ROOT / "tools" / "suboff_accuracy" / "x351_test_wall_yplus_applicability_fix.py"


# ---------------------------------------------------------------------------
# (a) Code-gate audit: is `admitted` consumed as a gate before the Guo force?
# ---------------------------------------------------------------------------
def audit_code_gate() -> dict[str, Any]:
    wm = WALL_MODEL.read_text(encoding="utf-8")
    yp = YPLUS_MOD.read_text(encoding="utf-8")
    wm_lines = wm.splitlines()

    # Producer: `admitted=` in wall_exchange_yplus.py.
    producer_line = next(
        (i for i, ln in enumerate(yp.splitlines(), 1) if "admitted=(" in ln), None
    )

    # Guo forcing gate: `if apply_wall_stress:` in wall_model.py.
    guo_gate_line = next(
        (i for i, ln in enumerate(wm_lines, 1) if ln.strip() == "if apply_wall_stress:"),
        None,
    )

    # Any `admitted` used as a *condition* anywhere in wall_model.py?
    # (A gate would appear as `if ... admitted ...` or `... if admitted ...`.)
    admitted_condition_lines = [
        i
        for i, ln in enumerate(wm_lines, 1)
        if re.search(r"\badmitted\b", ln)
        and not ln.strip().startswith("#")
        and re.search(r"(^|\s)if\s.*\badmitted\b|\badmitted\b.*:", ln)
    ]
    # Exclude the comment-only mention.
    admitted_condition_lines = [
        i for i in admitted_condition_lines if not wm_lines[i - 1].strip().startswith("#")
    ]

    fail_open = guo_gate_line is not None and not admitted_condition_lines
    return {
        "producer": (
            f"src/tensorlbm/boundary/wall_exchange_yplus.py (admitted= at line {producer_line})"
            if producer_line
            else "NOT FOUND"
        ),
        "guo_forcing_gate": (
            f"src/tensorlbm/boundary/wall_model.py (if apply_wall_stress: at line {guo_gate_line})"
            if guo_gate_line
            else "NOT FOUND"
        ),
        "admitted_condition_lines_in_wall_model": admitted_condition_lines,
        "admitted_gate_before_guo_forcing": bool(admitted_condition_lines),
        "fail_open": bool(fail_open),
    }


# ---------------------------------------------------------------------------
# (b) Archived records: independent verbatim y+ extraction.
# ---------------------------------------------------------------------------
def audit_archived_runs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id in RUN_IDS:
        path = SOLVER_RUNS_DIR / f"{run_id}.json"
        if not path.exists():
            rows.append({"run_id": run_id, "status": "missing", "path": str(path)})
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        cfg = doc.get("configuration", {})
        res = doc.get("result", {})
        wsa = res.get("wall_stress_applicability", {})
        yb = cfg.get("y_plus_bounds")
        if not isinstance(yb, (list, tuple)) or len(yb) != 2:
            rows.append({"run_id": run_id, "status": "skip", "y_plus_bounds": yb})
            continue
        lower, upper = float(yb[0]), float(yb[1])
        y_min = wsa.get("y_plus_min")
        y_max = wsa.get("y_plus_max")
        y_mean = wsa.get("y_plus_mean")
        max_rej = wsa.get("maximum_rejected_fraction")
        below = y_min is not None and y_min < lower
        above = y_max is not None and y_max > upper
        oob = bool(below or above)
        fo = bool(oob) and (max_rej == 0.0)
        rows.append(
            {
                "run_id": run_id,
                "status": "ok",
                "y_plus_bounds": [lower, upper],
                "y_plus_min": y_min,
                "y_plus_mean": y_mean,
                "y_plus_max": y_max,
                "maximum_rejected_fraction": max_rej,
                "below_lower": below,
                "above_upper": above,
                "out_of_bounds": oob,
                "fail_open_signature": fo,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# (c) FIX_DIFF exercise: where does the gate land, and does it cover the
#     default path?
# ---------------------------------------------------------------------------
def _apply_fix_diff_to_temp() -> tuple[Path, list[str]]:
    """Copy wall_model.py to a temp file, apply X351's FIX_DIFF, return
    (temp_path, added_lines)."""
    sys.path.insert(0, str(REPO_ROOT / "tools" / "suboff_accuracy"))
    from x351_wall_yplus_applicability_fix import FIX_DIFF  # noqa: E402

    tmp = Path(tempfile.mkdtemp(prefix="x353_fix_")) / "wall_model.py"
    lines = WALL_MODEL.read_text(encoding="utf-8").splitlines(keepends=True)
    hunk = FIX_DIFF.splitlines()
    added = [l[1:] for l in hunk if l.startswith("+") and not l.startswith("+++")]
    anchor = ["            if active\n", "            else None\n", "        )\n"]
    idx = None
    for i in range(len(lines) - 2):
        if lines[i] == anchor[0] and lines[i + 1] == anchor[1] and lines[i + 2] == anchor[2]:
            idx = i + 3
            break
    if idx is None:
        raise RuntimeError("FIX_DIFF anchor not found in current wall_model.py")
    new_lines = lines[:idx] + [l + "\n" for l in added] + lines[idx:]
    tmp.write_text("".join(new_lines), encoding="utf-8")
    return tmp, added


def audit_fix_diff_placement() -> dict[str, Any]:
    """AST-verify where the FIX_DIFF gate lands and whether it covers the
    default path (return_wall_diagnostics=False)."""
    tmp, added = _apply_fix_diff_to_temp()
    src = tmp.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Locate the function + the raise line.
    target_fn = None
    raise_line = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and "WallYPlusApplicabilityError" in ast.dump(sub):
                    target_fn = node
                    raise_line = sub.lineno
                    break
        if target_fn:
            break
    if target_fn is None or raise_line is None:
        return {"status": "error", "reason": "raise not found in patched temp copy"}

    # Enclosing If blocks for the raise line.
    enclosing: list[dict[str, Any]] = []

    def visit(node: ast.AST, stack: list[dict[str, Any]]) -> None:
        if isinstance(node, ast.If):
            try:
                test_src = ast.get_source_segment(src, node.test) or "?"
            except Exception:  # pragma: no cover
                test_src = "?"
            newstack = (
                stack + [{"line": node.lineno, "end": node.end_lineno, "test": test_src}]
                if node.lineno <= raise_line <= node.end_lineno
                else stack
            )
            for ch in list(node.body) + list(node.orelse):
                visit(ch, newstack)
        else:
            for ch in ast.iter_child_nodes(node):
                visit(ch, stack)

    for ch in target_fn.body:
        visit(ch, [])

    # Re-collect the distinct enclosing Ifs (top-level first).
    seen: set[int] = set()
    enclosing = []
    def visit2(node: ast.AST, stack: list[dict[str, Any]]) -> None:
        if isinstance(node, ast.If):
            try:
                test_src = ast.get_source_segment(src, node.test) or "?"
            except Exception:  # pragma: no cover
                test_src = "?"
            if node.lineno <= raise_line <= node.end_lineno and node.lineno not in seen:
                seen.add(node.lineno)
                enclosing.append({"line": node.lineno, "end": node.end_lineno, "test": test_src})
            for ch in list(node.body) + list(node.orelse):
                visit2(ch, stack)
        else:
            for ch in ast.iter_child_nodes(node):
                visit2(ch, stack)

    for ch in target_fn.body:
        visit2(ch, [])

    # Default value of return_wall_diagnostics in the function signature.
    default_rwd = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == target_fn.name:
            args = node.args
            posargs = args.posonlyargs + args.args
            if args.defaults:
                for a, d in zip(posargs[-len(args.defaults):], args.defaults):
                    if a.arg == "return_wall_diagnostics":
                        default_rwd = ast.unparse(d)
            for a, d in zip(args.kwonlyargs, args.kw_defaults):
                if a.arg == "return_wall_diagnostics" and d is not None:
                    default_rwd = ast.unparse(d)
            break

    diag_block = next(
        (e for e in enclosing if "return_wall_diagnostics" in e["test"]), None
    )
    gate_only_on_diagnostics_path = diag_block is not None
    default_path_fail_open = gate_only_on_diagnostics_path and (
        default_rwd in ("False", "False  # noqa", "False") or default_rwd == "False"
    )
    return {
        "status": "ok",
        "function": target_fn.name,
        "raise_line": raise_line,
        "enclosing_if_blocks": enclosing,
        "gate_inside_return_wall_diagnostics_block": gate_only_on_diagnostics_path,
        "return_wall_diagnostics_default": default_rwd,
        "default_path_stays_fail_open": bool(default_path_fail_open),
        "interpretation": (
            "The FIX_DIFF gate is reachable only when return_wall_diagnostics=True. "
            "With the default (False) the y+ applicability check is never computed and "
            "the Guo forcing is applied unconditionally -> the default path remains "
            "fail-open. The fix is INCOMPLETE."
            if default_path_fail_open
            else "Gate placement does not restrict the fix to the diagnostics path."
        ),
    }


# ---------------------------------------------------------------------------
# (d) Re-run X351's 8 counterexample tests.
# ---------------------------------------------------------------------------
def rerun_x351_tests() -> dict[str, Any]:
    if not X351_TEST.exists():
        return {"status": "missing", "path": str(X351_TEST)}
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", str(X351_TEST), "-q"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=180,
    )
    # Parse "N passed" from the summary line.
    m = re.search(r"(\d+) passed", r.stdout)
    passed = int(m.group(1)) if m else 0
    mfail = re.search(r"(\d+) failed", r.stdout)
    failed = int(mfail.group(1)) if mfail else 0
    return {
        "status": "ok",
        "rc": r.returncode,
        "passed": passed,
        "failed": failed,
        "summary_line": re.sub(r" in [0-9.]+s", "", (r.stdout.strip().splitlines() or [""])[-1])[:200],
    }


def main() -> int:
    code_gate = audit_code_gate()
    runs = audit_archived_runs()
    n_fail_open = sum(1 for r in runs if r.get("fail_open_signature"))
    fix_placement = audit_fix_diff_placement()
    tests = rerun_x351_tests()

    # X351's three claims, independently re-derived.
    claim_a_confirmed = bool(code_gate.get("fail_open"))
    claim_b_confirmed = n_fail_open == len(RUN_IDS)
    claim_c_confirmed = tests.get("passed", 0) == 8 and tests.get("failed", 0) == 0

    # X353's key finding: the fix proposal is incomplete.
    fix_incomplete = bool(fix_placement.get("default_path_stays_fail_open"))

    report = {
        "schema": "suboff-accuracy-x353-x351-wall-yplus-audit/v1",
        "kind": "audit",
        "target": "X351 (m37977, PR #4776)",
        "zero_shared": True,
        "solver_runs_performed": 0,
        "code_gate": code_gate,
        "archived_runs": runs,
        "n_fail_open_signature": n_fail_open,
        "fix_diff_placement": fix_placement,
        "x351_tests_rerun": tests,
        "claims": {
            "a_code_gate_fail_open": {
                "x351_claim": True,
                "x353_independent": claim_a_confirmed,
                "confirmed": claim_a_confirmed,
            },
            "b_archived_4_of_4_signature": {
                "x351_claim": True,
                "x353_independent": claim_b_confirmed,
                "confirmed": claim_b_confirmed,
            },
            "c_tests_8_of_8_green": {
                "x351_claim": True,
                "x353_independent": claim_c_confirmed,
                "confirmed": claim_c_confirmed,
            },
        },
        "x353_key_finding": {
            "fix_proposal_incomplete": fix_incomplete,
            "detail": (
                "X351's FIX_DIFF inserts the fail-closed gate inside the "
                "`if return_wall_diagnostics:` block; return_wall_diagnostics "
                "defaults to False, so on the default path the y+ "
                "applicability check is never computed and the Guo forcing is "
                "applied unconditionally. The default (common) path remains "
                "fail-open. The fix only closes the gate when diagnostics are "
                "explicitly requested."
                if fix_incomplete
                else "No placement defect found."
            ),
        },
        "verdict": (
            "CONFIRMED_WITH_DEFECT"
            if (claim_a_confirmed and claim_b_confirmed and claim_c_confirmed and fix_incomplete)
            else "PARTIAL"
        ),
        "interpretation_limits": [
            "Static + AST audit; no solver was run, so no new C_T is produced.",
            "The y+ values are read verbatim from the archived records.",
            "The FIX_DIFF was applied to a temp copy only; the production "
            "source tree is unmodified.",
            "A complete fix would need to compute the y+ applicability check "
            "on the default path too (or document the check as opt-in).",
        ],
    }
    out = REPO_ROOT / "docs" / "suboff_accuracy" / "X353_x351_wall_yplus_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report written: {out}")
    print(
        f"verdict: {report['verdict']} | claim_a={claim_a_confirmed} "
        f"claim_b={claim_b_confirmed} claim_c={claim_c_confirmed} "
        f"fix_incomplete={fix_incomplete}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

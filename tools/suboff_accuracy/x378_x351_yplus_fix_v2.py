"""X378 — complete (v2) fail-closed fix proposal for the X351 wall y+ applicability defect.

Background
----------
X351 audited the archived SUBOFF benchmark runs and found a fail-open
signature: the wall-model y+ applicability verdict was never enforced
before Guo forcing (4/4 archived runs: y+ out of [30, 5000] with
maximum_rejected_fraction = 0.0).  X351 proposed a minimal diff that
raises ``WallYPlusApplicabilityError`` when the verdict is not admitted.

X353 independently audited that proposal and proved it incomplete: the
raise is nested inside the ``if return_wall_diagnostics:`` block of
``bfl_wall_function_3d`` (``src/tensorlbm/boundary/wall_model.py``), and
``return_wall_diagnostics`` defaults to ``False`` — so the default
production path still never computes the verdict and never raises.

This module (proposal only — it does not modify any existing file)
provides:

* ``WALL_EXCHANGE_YPLUS_DIFF`` — adds ``WallYPlusApplicabilityError`` to
  ``src/tensorlbm/boundary/wall_exchange_yplus.py``.
* ``WALL_MODEL_DIFF`` — hoists the y+ applicability verdict to the
  default path (before ``if return_wall_diagnostics:``) and raises when
  the verdict is not admitted.
* ``apply_fix(source)`` — applies both diffs to in-memory source text
  (exact-context matching, no line numbers).
* ``gate_placement_report(source)`` — AST reachability check: for every
  ``raise WallYPlusApplicabilityError`` site inside
  ``bfl_wall_function_3d``, reports whether it is nested under an
  ``if return_wall_diagnostics:`` condition.  A fix is complete iff at
  least one raise site exists and none is nested.
* ``extract_inserted_gate_code()`` — the verbatim inserted gate lines
  (import statement excluded) for behavioural exec tests.
* CLI ``--check`` — runs the full static audit against the current
  source tree and prints a JSON report.

Usage
-----
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x378_x351_yplus_fix_v2.py --check
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WALL_MODEL_PATH = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_model.py"
WALL_EXCHANGE_PATH = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_exchange_yplus.py"

GATE_EXCEPTION = "WallYPlusApplicabilityError"
FUNCTION_NAME = "bfl_wall_function_3d"
CONDITION_NAME = "return_wall_diagnostics"

# ---------------------------------------------------------------------------
# Diff 1: add the exception class to wall_exchange_yplus.py
# ---------------------------------------------------------------------------

WALL_EXCHANGE_YPLUS_DIFF = '''\
--- a/src/tensorlbm/boundary/wall_exchange_yplus.py
+++ b/src/tensorlbm/boundary/wall_exchange_yplus.py
@@
 context_before:
 if TYPE_CHECKING:
     from collections.abc import Mapping, Sequence


 added_lines:
 class WallYPlusApplicabilityError(RuntimeError):
     """Raised when the wall-model y+ applicability verdict is not admitted.

     Fail-closed gate: the wall model must not be applied when the
     fraction of active wall nodes with y+ inside the declared bounds is
     below the required minimum.
     """


 context_after:
 @dataclass(frozen=True)
 class WallExchangeYPlusSummary:
'''

# ---------------------------------------------------------------------------
# Diff 2: hoist the y+ applicability gate to the default path in wall_model.py
# ---------------------------------------------------------------------------

WALL_MODEL_DIFF = '''\
--- a/src/tensorlbm/boundary/wall_model.py
+++ b/src/tensorlbm/boundary/wall_model.py
@@
 context_before:
     drag_pres = bfl_force[0]

 added_lines:
     # X378 fail-closed y+ applicability gate (v2 of the X351 proposal):
     # the verdict is computed on the default path as well, so
     # return_wall_diagnostics=False (the default) cannot bypass it.
     if int(stress_near.sum().item()):
         from .wall_exchange_yplus import (
             WallYPlusApplicabilityError,
             summarize_wall_exchange_yplus,
         )

         _gate_distance = torch.as_tensor(
             stress_y,
             device=f.device,
             dtype=f.dtype,
         ).expand_as(stress_near)
         _gate_y_plus = _gate_distance[stress_near] * u_tau[stress_near] / nu
         _gate_summary = summarize_wall_exchange_yplus(
             _gate_y_plus,
             lower_bound=y_plus_lower_bound,
             upper_bound=y_plus_upper_bound,
             minimum_in_range_fraction=minimum_y_plus_in_range_fraction,
         )
         if not _gate_summary.admitted:
             raise WallYPlusApplicabilityError(_gate_summary.to_dict())

 context_after:
     if return_wall_diagnostics:
         requested_mask = near
'''


def _parse_diff(spec: str) -> tuple[list[str], list[str], list[str]]:
    """Parse the compact diff spec into (context_before, added, context_after)."""
    lines = spec.splitlines()
    section = None
    context_before: list[str] = []
    added: list[str] = []
    context_after: list[str] = []
    for line in lines:
        if line.startswith(" context_before:"):
            section = "before"
            continue
        if line.startswith(" added_lines:"):
            section = "added"
            continue
        if line.startswith(" context_after:"):
            section = "after"
            continue
        if section == "before":
            context_before.append(line)
        elif section == "added":
            added.append(line)
        elif section == "after":
            context_after.append(line)
    strip = lambda lst: [ln[1:] if ln.startswith(" ") else ln for ln in lst]
    return strip(context_before), strip(added), strip(context_after)


def _apply_hunk(source: str, context_before: list[str], added: list[str], context_after: list[str]) -> str:
    """Insert ``added`` between two exact context blocks (each must occur once)."""
    before = "\n".join(context_before)
    after = "\n".join(context_after)
    if source.count(before) != 1:
        raise ValueError(f"context_before occurs {source.count(before)} times (need exactly 1)")
    if source.count(after) != 1:
        raise ValueError(f"context_after occurs {source.count(after)} times (need exactly 1)")
    idx_before = source.index(before)
    idx_after = source.index(after)
    if idx_after < idx_before:
        raise ValueError("context_after appears before context_before")
    insert_at = idx_before + len(before)
    return source[:insert_at] + "\n" + "\n".join(added) + "\n" + source[insert_at:]


def apply_fix(source: dict[str, str]) -> dict[str, str]:
    """Apply both diffs to in-memory source text.

    ``source`` maps file name ("wall_model.py" / "wall_exchange_yplus.py")
    to its full text.  Returns a new dict with the patched text.
    """
    out = dict(source)
    cb, added, ca = _parse_diff(WALL_EXCHANGE_YPLUS_DIFF)
    out["wall_exchange_yplus.py"] = _apply_hunk(
        out["wall_exchange_yplus.py"], cb, added, ca
    )
    cb, added, ca = _parse_diff(WALL_MODEL_DIFF)
    out["wall_model.py"] = _apply_hunk(out["wall_model.py"], cb, added, ca)
    return out


def _iter_raise_sites(tree: ast.AST):
    """Yield raise nodes whose exception is the gate exception class."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            func = node.exc
            name = None
            if isinstance(func, ast.Call):
                func = func.func
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name == GATE_EXCEPTION:
                yield node


def _ancestors(tree: ast.AST, target: ast.AST) -> list[ast.AST]:
    parent_map = {
        child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
    }
    chain = []
    node = target
    while node in parent_map:
        node = parent_map[node]
        chain.append(node)
    return chain


def _condition_mentions(node: ast.AST, name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == name:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == name:
            return True
    return False


def gate_placement_report(source: str) -> dict:
    """AST reachability check for the fail-closed gate.

    Returns a dict with:
      * ``compiles`` — the source parses;
      * ``raise_sites`` — number of ``raise WallYPlusApplicabilityError``
        sites inside ``bfl_wall_function_3d``;
      * ``nested_sites`` — how many of them are inside an ``if`` whose
        condition mentions ``return_wall_diagnostics``;
      * ``gate_on_default_path`` — True iff at least one raise site
        exists and none is nested (i.e. the default path is fail-closed).
    """
    report: dict = {
        "compiles": False,
        "raise_sites": 0,
        "nested_sites": 0,
        "gate_on_default_path": False,
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        report["error"] = f"syntax error: {exc.msg} at line {exc.lineno}"
        return report
    report["compiles"] = True
    func = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == FUNCTION_NAME:
            func = node
            break
    if func is None:
        report["error"] = f"function {FUNCTION_NAME} not found"
        return report
    nested = 0
    total = 0
    for raise_node in _iter_raise_sites(func):
        total += 1
        for anc in _ancestors(tree, raise_node):
            if isinstance(anc, ast.If) and _condition_mentions(anc.test, CONDITION_NAME):
                nested += 1
                break
    report["raise_sites"] = total
    report["nested_sites"] = nested
    report["gate_on_default_path"] = total >= 1 and nested == 0
    return report


def extract_inserted_gate_code() -> str:
    """Return the verbatim inserted gate lines (import statement excluded).

    The relative import cannot execute outside the package; behavioural
    tests pre-inject the two imported names from the real production
    module and exec the remainder verbatim.
    """
    _, added, _ = _parse_diff(WALL_MODEL_DIFF)
    lines = []
    skip_import = False
    for ln in added:
        if ln.strip() == "from .wall_exchange_yplus import (":
            skip_import = True
            continue
        if skip_import:
            if ln.strip() == ")":
                skip_import = False
            continue
        lines.append(ln)
    dedented = [ln[4:] if ln.startswith("    ") else ln for ln in lines]
    return "\n".join(dedented)


def gate_behavior(
    stress_near,
    stress_y,
    u_tau,
    nu,
    f,
    *,
    y_plus_lower_bound: float = 30.0,
    y_plus_upper_bound: float = 1000.0,
    minimum_y_plus_in_range_fraction: float = 0.9,
    summarize_wall_exchange_yplus,
    WallYPlusApplicabilityError,
    torch,
) -> None:
    """Execute the verbatim inserted gate code (import excluded).

    Raises ``WallYPlusApplicabilityError`` when the verdict is not
    admitted; returns None otherwise.
    """
    code = extract_inserted_gate_code()
    namespace = {
        "stress_near": stress_near,
        "stress_y": stress_y,
        "u_tau": u_tau,
        "nu": nu,
        "f": f,
        "y_plus_lower_bound": y_plus_lower_bound,
        "y_plus_upper_bound": y_plus_upper_bound,
        "minimum_y_plus_in_range_fraction": minimum_y_plus_in_range_fraction,
        "summarize_wall_exchange_yplus": summarize_wall_exchange_yplus,
        "WallYPlusApplicabilityError": WallYPlusApplicabilityError,
        "torch": torch,
    }
    exec(compile(code, "<x378-inserted-gate>", "exec"), namespace)


def archived_replay(
    archived_json_path: Path, bounds: tuple[float, float] = (30.0, 5000.0)
) -> list[dict]:
    """Replay the archived X351 fail-open signatures through the production summarizer.

    For each archived run we reconstruct the most favourable y+
    distribution consistent with the recorded (samples, y_plus_min,
    y_plus_max, below_lower, above_upper): only the min and max samples
    are out of range, all others sit at the recorded mean clamped into
    range.  If even that reconstruction is not admitted, the archived
    run is provably non-admitted.
    """
    import torch

    from tensorlbm.boundary.wall_exchange_yplus import summarize_wall_exchange_yplus

    data = json.loads(archived_json_path.read_text(encoding="utf-8"))
    lower, upper = bounds
    results = []
    for run in data["runs"]:
        n = int(run["samples"])
        y_min = float(run["y_plus_min"])
        y_max = float(run["y_plus_max"])
        y_mean = float(run["y_plus_mean"])
        values = [y_min, y_max]
        if n > 2:
            fill = min(max(y_mean, lower), upper)
            values.extend([fill] * (n - 2))
        tensor = torch.tensor(values, dtype=torch.float64)
        summary = summarize_wall_exchange_yplus(
            tensor,
            lower_bound=lower,
            upper_bound=upper,
            minimum_in_range_fraction=0.9,
        )
        results.append(
            {
                "run_id": run["run_id"],
                "samples": n,
                "y_plus_min": y_min,
                "y_plus_max": y_max,
                "in_range_fraction": summary.in_range_fraction,
                "admitted": summary.admitted,
                "archived_fail_open_signature": bool(run["fail_open_signature"]),
            }
        )
    return results


def _compiles(source: str) -> bool:
    try:
        ast.parse(source)
        return True
    except SyntaxError:
        return False


def _apply_x351_diff(wall_model_src: str) -> str | None:
    """Apply X351's original FIX_DIFF (in-memory) for the negative control."""
    tools_dir = Path(__file__).resolve().parent
    x351 = tools_dir / "x351_wall_yplus_applicability_fix.py"
    if not x351.exists():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("x351_fix", x351)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    diff = mod.FIX_DIFF
    added = [
        ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    ]
    anchor = """            if active
            else None
        )
"""
    if wall_model_src.count(anchor) != 1:
        return None
    idx = wall_model_src.index(anchor) + len(anchor)
    return wall_model_src[:idx] + "\n".join(added) + "\n" + wall_model_src[idx:]


def run_check() -> dict:
    """Full static audit against the current source tree."""
    wall_model_src = WALL_MODEL_PATH.read_text(encoding="utf-8")
    wall_exchange_src = WALL_EXCHANGE_PATH.read_text(encoding="utf-8")
    report: dict = {
        "schema": "suboff-accuracy-x378-x351-yplus-fix-v2/v1",
        "status": "static_audit",
        "solver_runs_performed": 0,
        "remote_jobs": 0,
    }
    report["current_source"] = gate_placement_report(wall_model_src)
    patched = apply_fix(
        {"wall_model.py": wall_model_src, "wall_exchange_yplus.py": wall_exchange_src}
    )
    report["v2_patched"] = gate_placement_report(patched["wall_model.py"])
    report["v2_patched"]["wall_exchange_compiles"] = _compiles(patched["wall_exchange_yplus.py"])
    x351_patched = _apply_x351_diff(wall_model_src)
    report["x351_patched"] = (
        gate_placement_report(x351_patched)
        if x351_patched is not None
        else {"error": "x351 diff did not apply"}
    )
    archived = REPO_ROOT / "docs" / "suboff_accuracy" / "X351_wall_yplus_applicability_audit.json"
    if archived.exists():
        report["archived_replay"] = archived_replay(archived)
    else:
        report["archived_replay"] = None
    v2 = report["v2_patched"]
    x351 = report["x351_patched"]
    report["verdict"] = {
        "v2_gate_on_default_path": bool(v2.get("gate_on_default_path")),
        "x351_gate_on_default_path": bool(x351.get("gate_on_default_path")),
        "discriminates": bool(v2.get("gate_on_default_path"))
        and not bool(x351.get("gate_on_default_path")),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X378 v2 fix proposal audit")
    parser.add_argument("--check", action="store_true", help="run the full static audit and print JSON")
    args = parser.parse_args(argv)
    if args.check:
        report = run_check()
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

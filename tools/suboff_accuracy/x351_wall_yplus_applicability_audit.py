"""X351 static audit: wall-model y+ applicability fail-open check.

Reproduces the X21 side-finding (archived SUBOFF benchmark runs report
``maximum_rejected_fraction == 0.0`` while the measured ``y+`` distribution
lies outside the declared ``y_plus_bounds``) and localises the fail-open
code path.

The audit is static: it reads the four archived benchmark records
(``benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A{1,1-G0,3,5}.json``),
recomputes the y+ out-of-bounds verdict from the stored ``y_plus_min`` /
``y_plus_max`` and the declared ``y_plus_bounds``, and checks whether the
``admitted`` field (computed by
``tensorlbm.boundary.wall_exchange_yplus.summarize_wall_exchange_yplus``)
is consumed as a gate anywhere in the solver path.

No solver is run.  No reference value is invented: every number is read
verbatim from the archived records.

Output: ``docs/suboff_accuracy/X351_wall_yplus_applicability_audit.json``
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
RUN_IDS = ("S0-A1", "S0-A1-G0", "S0-A3", "S0-A5")


def _load_run(run_id: str) -> dict[str, Any]:
    path = SOLVER_RUNS_DIR / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"archived record not found: {path}")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _yplus_out_of_bounds(
    y_plus_min: float | None,
    y_plus_max: float | None,
    lower: float,
    upper: float,
) -> dict[str, Any]:
    """Return the out-of-bounds verdict for a single run."""
    below = y_plus_min is not None and y_plus_min < lower
    above = y_plus_max is not None and y_plus_max > upper
    return {
        "y_plus_min": y_plus_min,
        "y_plus_max": y_plus_max,
        "lower_bound": lower,
        "upper_bound": upper,
        "below_lower": below,
        "above_upper": above,
        "out_of_bounds": bool(below or above),
    }


def audit_runs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id in RUN_IDS:
        doc = _load_run(run_id)
        cfg = doc.get("configuration", {})
        res = doc.get("result", {})
        wsa = res.get("wall_stress_applicability", {})
        yb = cfg.get("y_plus_bounds")
        if not isinstance(yb, (list, tuple)) or len(yb) != 2:
            rows.append(
                {
                    "run_id": run_id,
                    "status": "skip",
                    "reason": "y_plus_bounds missing or malformed",
                    "y_plus_bounds": yb,
                }
            )
            continue
        lower, upper = float(yb[0]), float(yb[1])
        y_min = wsa.get("y_plus_min")
        y_max = wsa.get("y_plus_max")
        y_mean = wsa.get("y_plus_mean")
        max_rej = wsa.get("maximum_rejected_fraction")
        samples = wsa.get("samples")
        verdict = _yplus_out_of_bounds(y_min, y_max, lower, upper)
        # fail-open signature: y+ out of bounds BUT rejected_fraction == 0.0
        fail_open = bool(verdict["out_of_bounds"]) and (max_rej == 0.0)
        rows.append(
            {
                "run_id": run_id,
                "status": "ok",
                "y_plus_bounds": [lower, upper],
                "y_plus_min": y_min,
                "y_plus_mean": y_mean,
                "y_plus_max": y_max,
                "maximum_rejected_fraction": max_rej,
                "samples": samples,
                "out_of_bounds": verdict["out_of_bounds"],
                "below_lower": verdict["below_lower"],
                "above_upper": verdict["above_upper"],
                "fail_open_signature": fail_open,
            }
        )
    return rows


def audit_code_gate() -> dict[str, Any]:
    """Localise the fail-open: ``admitted`` is computed but not consumed.

    The y+ applicability verdict (``admitted``) is produced by
    ``summarize_wall_exchange_yplus`` and stored in
    ``WallStressDiagnostics.y_plus_summary``.  A fail-open check means no
    solver path branches on ``admitted`` to decide whether to apply the wall
    model (Guo forcing).  We verify this by:

    1. Confirming the ``admitted`` field is computed (producer).
    2. Confirming the Guo forcing is gated by ``apply_wall_stress`` /
       ``use_guo``, NOT by ``admitted``.
    3. Confirming no ``if admitted`` / ``if not admitted`` check appears
       between the function entry and the Guo forcing application.
    """
    wall_model = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_model.py"
    yplus_mod = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_exchange_yplus.py"
    if not wall_model.exists() or not yplus_mod.exists():
        return {"status": "error", "reason": "wall_model.py or wall_exchange_yplus.py not found"}
    wm = wall_model.read_text(encoding="utf-8")
    yp = yplus_mod.read_text(encoding="utf-8")

    # 1. Producer: admitted field is computed in summarize_wall_exchange_yplus.
    producer_line = None
    for i, ln in enumerate(yp.splitlines(), 1):
        if "admitted=(" in ln:
            producer_line = i
            break

    # 2. Guo forcing gate: find the "if apply_wall_stress:" line.
    guo_gate_line = None
    for i, ln in enumerate(wm.splitlines(), 1):
        if ln.strip() == "if apply_wall_stress:":
            guo_gate_line = i
            break

    # 3. Check for an "admitted" gate before the Guo forcing.
    #    Scan from the function entry to the Guo forcing application and look
    #    for "if admitted" or "if not admitted" or "admitted)" as a condition.
    admitted_gate_found = False
    if guo_gate_line:
        prefix = wm.splitlines()[: guo_gate_line]
        for ln in prefix:
            s = ln.strip()
            if re.match(r"^if\s+(not\s+)?admitted\b", s) or re.match(r"^if\s+(not\s+)?\w*\.admitted\b", s):
                admitted_gate_found = True
                break

    fail_open = not admitted_gate_found
    return {
        "status": "ok",
        "producer": f"src/tensorlbm/boundary/wall_exchange_yplus.py (admitted= at line {producer_line})",
        "guo_forcing_gate": f"src/tensorlbm/boundary/wall_model.py (if apply_wall_stress: at line {guo_gate_line})",
        "admitted_gate_before_guo_forcing": admitted_gate_found,
        "fail_open": fail_open,
        "note": (
            "fail_open=True means no solver path branches on the y+ "
            "applicability verdict (admitted) before applying the Guo "
            "forcing; the wall model is applied regardless of y+ bounds."
        ),
    }


def main() -> int:
    rows = audit_runs()
    code = audit_code_gate()
    n_fail_open = sum(1 for r in rows if r.get("fail_open_signature"))
    report = {
        "schema": "suboff-accuracy-x351-wall-yplus-applicability/v1",
        "status": "static_audit",
        "physical_validation": False,
        "cfd_validation": False,
        "solver_runs_performed": 0,
        "runs": rows,
        "n_runs": len(rows),
        "n_fail_open_signature": n_fail_open,
        "code_gate": code,
        "verdict": (
            "CONFIRMED"
            if n_fail_open == len(rows) and code.get("fail_open")
            else "PARTIAL"
            if n_fail_open > 0
            else "REFUTED"
        ),
        "interpretation_limits": [
            "Static audit only: no solver was run, so no new resistance "
            "coefficient is produced.",
            "The y+ values are read verbatim from the archived records; no "
            "recomputation of the y+ distribution is performed.",
            "The code-gate audit is a grep over the current source tree; it "
            "cannot rule out a gate that is added in a future commit.",
            "The fail-open signature (y+ out of bounds AND "
            "maximum_rejected_fraction == 0.0) is necessary but not "
            "sufficient to prove the wall model was applied out of bounds; "
            "it proves the applicability check did not flag the run.",
        ],
    }
    out_path = REPO_ROOT / "docs" / "suboff_accuracy" / "X351_wall_yplus_applicability_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"report written: {out_path}")
    print(f"verdict: {report['verdict']} (n_fail_open={n_fail_open}/{len(rows)}, code_gate.fail_open={code.get('fail_open')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

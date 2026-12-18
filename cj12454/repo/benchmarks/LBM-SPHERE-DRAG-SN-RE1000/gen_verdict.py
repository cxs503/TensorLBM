#!/usr/bin/env python3
"""Score raw sphere-drag output without overwriting the published review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = CASE_DIR.parents[1] / "runs" / "sphere_drag_sn_re1000_verdict"


def matches(observed, expected) -> bool:
    if isinstance(expected, (int, float)):
        return isinstance(observed, (int, float)) and math.isclose(observed, expected, abs_tol=1e-9)
    return observed == expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--mission", type=int, default=31247)
    parser.add_argument("--round", type=int, default=2)
    parser.add_argument("--job-id", help="optional provenance label for the supplied run")
    parser.add_argument("--spec-diverged", action="store_true", help="record the caller's note")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.out_dir.resolve()
    destinations = [output / name for name in ("verdict.json", "REPORT.md")]
    if output == CASE_DIR or any(
        destination.resolve()
        in (CASE_DIR / "verdict.json", CASE_DIR / "REPORT.md", args.result.resolve())
        for destination in destinations
    ):
        parser.error("--out-dir must protect the published evidence and input result")

    case = json.loads((CASE_DIR / "case.json").read_text())
    raw = args.result.read_bytes()
    data = json.loads(raw)
    params = case["params"]
    history = data.get("history") or []
    count = data.get("n_window")
    window = history[-count:] if isinstance(count, int) and 2 <= count <= len(history) else []
    ref = case["ref"][0]["value"]
    tolerance = case["tolerance"]["rel_tol"]
    cd = data.get("Cd")
    finite_drag = isinstance(cd, (int, float)) and math.isfinite(cd)
    relative_error = (cd - ref) / ref if finite_drag else None
    required = {
        "case": case["code"],
        "D": params["D"],
        "re_eff": params["Re"],
        "u_in": params["u_in"],
        "tau": params["tau"],
        "domain": "x".join(str(params["D"] * n) for n in (8, 7, 7)),
        "dtype": params["precision"],
    }
    mismatches = {
        key: {"expected": value, "observed": data.get(key)}
        for key, value in required.items()
        if not matches(data.get(key), value)
    }
    steps = data.get("steps", 0)
    window_steps = [window[0]["step"], window[-1]["step"]] if window else None
    complete_window = bool(
        window
        and window_steps[0] < window_steps[1] <= steps
        and all(math.isfinite(row["cd"]) for row in window)
    )
    agrees_with_samples = bool(
        complete_window
        and finite_drag
        and math.isclose(cd, math.fsum(row["cd"] for row in window) / len(window), abs_tol=1e-12)
    )
    within = relative_error is not None and abs(relative_error) <= tolerance
    if mismatches:
        verdict = "INCOMPLETE"
    elif data.get("diverged"):
        verdict = "FAIL"
    elif steps < params["steps"] or not agrees_with_samples or data.get("diverged") is not False:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS" if within else "FAIL"

    result = {
        "mission_id": args.mission,
        "round": args.round,
        "verdict": verdict,
        "source": {
            "path": str(args.result),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "job_id": args.job_id,
        },
        "ref": case["ref"][0],
        "got": {"cd": cd if finite_drag else None, "steps": steps, "window_steps": window_steps},
        "tolerance": {"rel_tol": tolerance, "drag_within": within},
        "rel_error": {"cd": relative_error},
        "configuration_mismatches": mismatches,
        "complete_window": complete_window,
        "drag_matches_window_samples": agrees_with_samples,
        "caller_spec_diverged_note": args.spec_diverged,
    }
    output.mkdir(parents=True, exist_ok=True)
    destinations[0].write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    destinations[1].write_text(
        f"# {case['code']} replay\n\n"
        f"Verdict: **{verdict}**. Source: `{args.result}`.\n\n"
        f"Cd: {result['got']['cd']}. Registered reference: {ref}. "
        f"Relative error: {relative_error}. Drag tolerance: {tolerance:.0%}.\n\n"
        f"Run steps: {steps}. Scoring window steps: {window_steps}.\n\n"
        "See verdict.json for the raw-result digest and configuration discrepancies.\n"
    )
    print(f"{verdict}: {destinations[0]}")


if __name__ == "__main__":
    main()

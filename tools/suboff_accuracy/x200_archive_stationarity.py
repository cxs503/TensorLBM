"""X200: Unified archive stationarity review for SUBOFF force histories.

Audits all archived SUBOFF solver runs using the X59 fail-closed gate,
outputs a table of which archives can be saved and how many more steps
are needed to reach the 8-FTT-block stationarity threshold.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

# Import X59 internals
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

# Resolve paths relative to repo root
REPO_ROOT = Path(__file__).parent.parent.parent
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
MIN_FTT_BLOCKS = 8


def estimate_steps_needed(result: dict[str, Any], flow_through_steps: float) -> int:
    """Estimate additional steps needed to reach MIN_FTT_BLOCKS."""
    current_blocks = result["n_complete_ftt_blocks"]
    if current_blocks >= MIN_FTT_BLOCKS:
        return 0
    # Conservative: each FTT block requires flow_through_steps more steps
    needed_blocks = MIN_FTT_BLOCKS - current_blocks
    return int(math.ceil(needed_blocks * flow_through_steps))


def audit_archive(path: Path) -> dict[str, Any]:
    """Audit a single solver run JSON."""
    blob = json.loads(path.read_text(encoding="utf-8"))
    meta = blob.get("benchmark_meta", {})
    config = blob.get("configuration", {})
    run_id = str(meta.get("run_id", path.stem))
    series = blob.get("ct_time_series", [])
    if not series:
        return {"run_id": run_id, "error": "no ct_time_series"}

    steps = [int(row["step"]) for row in series]
    total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
    warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
    nx = float(meta["grid_shape"][0])
    lattice_speed = float(config["lattice_speed"])
    flow_through_steps = nx / lattice_speed
    values = [float(row["ct_cv"]) for row in series]

    result = assess_stationarity(
        values,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        flow_through_steps=flow_through_steps,
    )

    estimated_steps = estimate_steps_needed(result, flow_through_steps)
    can_save = result["stationary"] or estimated_steps == 0

    return {
        "run_id": run_id,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        "stationary": result["stationary"],
        "n_complete_ftt_blocks": result["n_complete_ftt_blocks"],
        "ci95_pct_ftt_blocks": result["ci95_pct_ftt_blocks"],
        "half_mean_drift_pct": result["half_mean_drift_pct"],
        "trend_pct": result["trend_pct"],
        "estimated_steps_to_stationary": estimated_steps,
        "can_save": can_save,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "suboff_accuracy" / "X200_archive_stationarity.json", help="output JSON path")
    args = parser.parse_args(argv)

    paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not paths:
        print(f"ERROR: no solver runs found under {SOLVER_RUNS_DIR}", file=sys.stderr)
        return 1

    results = []
    for path in paths:
        print(f"AUDITING {path.name}...", file=sys.stderr)
        results.append(audit_archive(path))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", file=sys.stderr)

    # Print summary
    saved = sum(1 for r in results if r.get("can_save"))
    print(f"SUMMARY: {saved}/{len(results)} archives can be saved.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

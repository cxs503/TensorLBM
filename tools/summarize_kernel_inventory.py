"""Report measured static inventory metrics, not semantic equivalence or runtime reuse."""
import argparse
import json
from collections import Counter
from pathlib import Path

SHARED = {
    "bgk_3d", "roll_stream_3d", "equilibrium_3d", "moments_3d",
    "trt_relax", "regularized_relax", "mrt_relax", "bfl_interpolate",
    "bfl_stationary_links", "advance_populations", "stream_with_boundary",
    "collide_bgk_with_moments", "_compute_q_suboff_lattice",
}


def summarize(report):
    if report["schema_version"] != 1 or report["parse_errors"] or not report["files_scanned"]:
        raise ValueError("incomplete inventory")
    rows = report["candidates"]
    groups = report["exact_body_groups"]
    duplicate_members = {(r["path"], r["symbol"]) for g in groups for r in g}
    calls = Counter()
    callers = set()
    for row in rows:
        hits = SHARED.intersection(row["calls"])
        for name in hits:
            calls[name] += 1
            callers.add((row["path"], row["symbol"]))
    return {
        "files_scanned": report["files_scanned"],
        "candidate_functions": len(rows),
        "exact_duplicate_groups": len(groups),
        "normalized_clone_candidate_groups": len(report.get("normalized_body_groups", [])),
        "exact_duplicate_members": len(duplicate_members),
        "direct_named_shared_callers": len(callers),
        "shared_call_sites_by_name": dict(sorted(calls.items())),
        "classification_counts": dict(Counter(r["classification"] for r in rows)),
        "limitations": "Name-based AST candidates and unresolved direct call names only; not semantic duplicates, runtime coverage or reuse rate.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = summarize(json.loads(a.inventory.read_text(encoding="utf-8")))
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

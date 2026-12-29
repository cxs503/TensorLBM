"""Turn a fetched SUBOFF multi-node ladder rung into an evidence JSON.

Usage::

    python examples/suboff_multinode_fast/analyse_ladder.py \
        --fetch <dir with sres_<tag>.json and timed_<tag>.log> \
        --out docs/evidence/suboff_multinode_scaling_2026-12 \
        --job-id <id> --tag <tag> --nodes N --cpus-per-node C \
        [--ref-ms 244.847] [--ref-ms-min 217.609] [--ref-batch fast] \
        [--waited-s 0] [--wall-s 0] [--rc 0] [--arm ""] [--strict-timing]

Every number in the report is produced here (zero hand-copying).  The steady-state step time
is taken from the per-step wall recovered out of the timestamped ``FX`` lines of rank 0, with
the first 10 steps of the timed loop dropped as warm-up; the parallel efficiency uses the
slowest rank's mean timed step against the same-batch single-node reference.

Timestamp integrity is reported separately in ``timing_provenance``.  A 2000-step
value is labelled ``measured`` only when timestamp coverage is complete, or when
no timestamp log exists and the solver itself reports 2000 completed steps.
``--strict-timing`` rejects every case without complete, clean FX coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics


T2000_STEPS = 2000


def read_per_step_audited(path: str) -> tuple[list[tuple[int, float]], dict]:
    """Read timestamped FX lines without hiding malformed or non-finite input.

    The returned pairs retain file order so that :func:`audit_timing` can
    detect duplicates and reordering.  ``read_per_step`` remains as a
    compatibility wrapper for callers that only need sorted valid pairs.
    """
    out: list[tuple[int, float]] = []
    issues = {
        "file_present": bool(path) and os.path.exists(path),
        "malformed_fx_lines": 0,
        "nonfinite_timestamps": 0,
    }
    if not path or not os.path.exists(path):
        return out, issues
    with open(path, errors="replace") as fh:
        for line in fh:
            if "FX step=" not in line:
                continue
            match = re.match(r"^(\S+) FX step=(\d+)(?:\s|$)", line)
            if match is None:
                issues["malformed_fx_lines"] += 1
                continue
            try:
                timestamp = float(match.group(1))
            except ValueError:
                issues["malformed_fx_lines"] += 1
                continue
            if not math.isfinite(timestamp):
                issues["nonfinite_timestamps"] += 1
                continue
            out.append((int(match.group(2)), timestamp))
    return out, issues


def read_per_step(path: str) -> list[tuple[int, float]]:
    """(step, epoch_s) for each valid timestamped ``FX step=`` line, sorted."""
    out, _ = read_per_step_audited(path)
    return sorted(out)


def audit_timing(
    per_step: list[tuple[int, float]],
    target_steps: int = T2000_STEPS,
    parse_issues: dict | None = None,
) -> dict:
    """Classify timestamp coverage and integrity for a target step count."""
    if isinstance(target_steps, bool) or not isinstance(target_steps, int) or target_steps <= 0:
        raise ValueError("target_steps must be a positive integer")
    issues = dict(parse_issues or {})
    steps = [int(step) for step, _ in per_step]
    unique_steps = sorted(set(steps))
    expected = set(range(1, target_steps + 1))
    missing = sorted(expected - set(unique_steps))
    duplicates = len(steps) - len(unique_steps)
    out_of_order = any(right < left for left, right in zip(steps, steps[1:]))
    nonpositive = sum(step <= 0 for step in steps)
    timestamps = [float(timestamp) for _, timestamp in per_step]
    nonfinite = sum(not math.isfinite(timestamp) for timestamp in timestamps)
    nonmonotonic = sum(right <= left for left, right in zip(timestamps, timestamps[1:]))
    malformed = int(issues.get("malformed_fx_lines", 0))
    nonfinite += int(issues.get("nonfinite_timestamps", 0))
    file_present = bool(issues.get("file_present", bool(per_step)))

    if malformed or nonfinite or nonmonotonic or nonpositive or duplicates or out_of_order:
        status = "invalid"
    elif not per_step:
        status = "missing" if file_present else "absent"
    elif missing:
        status = "partial"
    else:
        status = "complete"

    return {
        "status": status,
        "file_present": file_present,
        "target_steps": target_steps,
        "n_fx_lines": len(steps),
        "n_unique_steps": len(unique_steps),
        "first_step": unique_steps[0] if unique_steps else None,
        "last_step": unique_steps[-1] if unique_steps else None,
        "missing_step_count": len(missing),
        "missing_steps_head": missing[:20],
        "duplicate_step_count": duplicates,
        "out_of_order": out_of_order,
        "nonpositive_step_count": nonpositive,
        "malformed_fx_lines": malformed,
        "nonfinite_timestamps": nonfinite,
        "nonmonotonic_timestamp_count": nonmonotonic,
        "covers_target": status == "complete",
    }


def estimate_t2000(
    steady: dict,
    mean_step_ms: float,
    steps_done: int,
    provenance: dict,
) -> tuple[float | None, str | None, str | None]:
    """Return ``(seconds, basis, source)`` with conservative evidence labels."""
    status = provenance["status"]
    if steady.get("n", 0) > 0:
        value = float(steady["mean_ms"]) * T2000_STEPS / 1000.0
        if status == "complete" and steps_done >= T2000_STEPS:
            return value, "measured", "timestamp_steady"
        return value, "extrapolated_from_steady", "timestamp_steady"
    if mean_step_ms > 0:
        value = float(mean_step_ms) * T2000_STEPS / 1000.0
        if status == "absent" and steps_done >= T2000_STEPS:
            return value, "measured", "solver_mean"
        return value, "extrapolated_from_mean", "solver_mean"
    return None, None, None


def steady_state(per_step: list[tuple[int, float]], drop: int = 10) -> dict:
    """Per-step wall (s) of the timed loop, first ``drop`` steps excluded."""
    dts = []
    for i in range(1, len(per_step)):
        step = per_step[i][0]
        if step <= drop:
            continue
        dt = per_step[i][1] - per_step[i - 1][1]
        if dt > 0:
            dts.append(dt * 1000.0)  # ms
    if not dts:
        return {"n": 0}
    return {
        "n": len(dts),
        "mean_ms": round(statistics.fmean(dts), 3),
        "median_ms": round(statistics.median(dts), 3),
        "min_ms": round(min(dts), 3),
        "max_ms": round(max(dts), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--cpus-per-node", type=int, default=592)
    ap.add_argument("--ref-ms", type=float, default=244.847)
    ap.add_argument("--ref-ms-min", type=float, default=217.609)
    ap.add_argument("--ref-batch", default="fast")
    ap.add_argument("--waited-s", type=float, default=0.0)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--arm", default="")
    ap.add_argument(
        "--strict-timing",
        action="store_true",
        help="fail unless timestamped FX lines completely and cleanly cover 2000 steps",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sres_path = os.path.join(a.fetch, "sres_%s.json" % a.tag)
    timed_path = os.path.join(a.fetch, "timed_%s.log" % a.tag)
    with open(sres_path) as fh:
        d = json.load(fh)
    ranks = sorted(d["ranks"], key=lambda r: r["rank"])
    steps = max(1, int(d.get("steps_done", d.get("steps", 1))))
    per_step_raw, timing_issues = read_per_step_audited(timed_path)
    provenance = audit_timing(per_step_raw, T2000_STEPS, timing_issues)
    per_step = sorted(per_step_raw)
    # Partial but well-ordered timestamps may support a steady estimate, but
    # that estimate is always labelled extrapolated.  Invalid timestamps are
    # never used for timing claims.
    ss = (
        steady_state(per_step, drop=10)
        if provenance["status"] in ("complete", "partial")
        else {"n": 0}
    )

    ms = [r["ms"] for r in ranks]
    t_step_max = max(ms)  # slowest rank's mean timed step (ms)
    batch = d.get("batch", "?")
    same_batch = batch == a.ref_batch

    rec = {
        "job_id": a.job_id,
        "arm": a.arm,
        "tag": a.tag,
        "nodes": a.nodes,
        "cpus_per_node": a.cpus_per_node,
        "waited_s": a.waited_s,
        "wall_s": a.wall_s,
        "rc": a.rc,
        "node_hours": round(a.nodes * a.wall_s / 3600.0, 4),
        "batch": batch,
        "memtotal_gb": d.get("memtotal_gb"),
        "probe_nodes": d.get("probe_nodes", {}),
        "L": d.get("L"),
        "shape": d.get("shape"),
        "P": d.get("P"),
        "n_nodes": d.get("n_nodes"),
        "p_local": d.get("p_local"),
        "overlap": d.get("overlap"),
        "balance": d.get("balance"),
        "steps": d.get("steps"),
        "steps_done": d.get("steps_done", d.get("steps")),
        "warm": d.get("warm"),
        # rung step time: slowest rank's mean timed step (all timed steps)
        "ms_step_max": round(t_step_max, 3),
        "ms_step_mean": round(statistics.fmean(ms), 3),
        "ms_step_min": round(min(ms), 3),
        "tmin_ms_min": round(min(r["tmin_ms"] for r in ranks), 3),
        # steady state (rank 0 per-step wall, first 10 timed steps dropped)
        "steady": ss,
        "timing_provenance": provenance,
        # comm / compute profile (per step, ms): mean over ranks and slowest rank
        "halo_ms_step_mean": round(sum(r["t_halo"] for r in ranks) / len(ranks) / steps * 1e3, 3),
        "halo_ms_step_max": round(max(r["t_halo"] for r in ranks) / steps * 1e3, 3),
        "red_ms_step_mean": round(sum(r["t_red"] for r in ranks) / len(ranks) / steps * 1e3, 3),
        "compute_ms_step_mean": round(
            sum(r["t_compute"] for r in ranks) / len(ranks) / steps * 1e3, 3
        ),
        "setup_s_max": round(max(r["setup_s"] for r in ranks), 2),
        "nodes_seen": sorted({r["node"] for r in ranks}),
        "hosts_per_node": {
            str(nd): sorted({r.get("host_id", "?") for r in ranks if r["node"] == nd})
            for nd in sorted({r["node"] for r in ranks})
        },
        "nzl": [r["nzl"] for r in ranks],
        "nbb": [r["nbb"] for r in ranks],
        "ms_per_rank": [round(r["ms"], 3) for r in ranks],
        "threads": sorted({r["threads"] for r in ranks}),
        "finite_all": all(r.get("finite", False) for r in ranks),
    }

    # single-node reference (same batch) and derived scaling figures
    ref_ms = a.ref_ms if same_batch else None
    rec["ref_single_node_ms"] = a.ref_ms
    rec["ref_single_node_ms_min"] = a.ref_ms_min
    rec["ref_batch"] = a.ref_batch
    rec["same_batch_as_ref"] = same_batch
    if ref_ms is not None and t_step_max > 0:
        rec["speedup_vs_single_node"] = round(ref_ms / t_step_max, 4)
        rec["efficiency"] = round(ref_ms / t_step_max / a.nodes, 4)
        rec["mlups"] = round(
            (d["shape"][0] * d["shape"][1] * d["shape"][2]) / (t_step_max / 1000.0) / 1e6, 1
        )
    # Time to 2000 steps.  A ``measured`` label requires complete timestamp
    # coverage, or an absent timestamp log with the solver's own 2000-step
    # mean.  Partial, missing, duplicate, reordered, malformed and non-finite
    # timestamp evidence is conservatively labelled extrapolated.
    t2000, basis, source = estimate_t2000(ss, t_step_max, steps, provenance)
    if t2000 is not None:
        if a.strict_timing and provenance["status"] != "complete" and basis == "measured":
            basis = "extrapolated_from_mean"
            source = "solver_mean_strict_rejected"
        rec["t2000_s"] = round(t2000, 1)
        rec["t2000_basis"] = basis
        rec["t2000_source"] = source
    rec["strict_timing_passed"] = provenance["status"] == "complete" if a.strict_timing else None

    out_path = os.path.join(a.out, "rung_%s.json" % (a.job_id or a.tag))
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        "RUNG %s nodes=%d batch=%s ms_step_max=%.1f steady_mean=%s t2000=%s eff=%s"
        % (
            a.job_id,
            a.nodes,
            batch,
            t_step_max,
            ss.get("mean_ms", "?"),
            rec.get("t2000_s", "?"),
            rec.get("efficiency", "?"),
        )
    )
    print("WROTE " + out_path)
    if a.strict_timing and provenance["status"] != "complete":
        print("STRICT_TIMING_FAIL status=%s" % provenance["status"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

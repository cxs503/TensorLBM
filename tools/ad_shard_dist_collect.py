#!/usr/bin/env python3
"""Collect sanitized records from environment-initialised sharded AD runs."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def _rel(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def _load_job(path: Path) -> dict[str, Any]:
    rank_paths = sorted(Path(p) for p in glob.glob(str(path / "ad_shard_dist_out" / "rank*.json")))
    if not rank_paths:
        rank_paths = sorted(Path(p) for p in glob.glob(str(path / "rank*.json")))
    if not rank_paths:
        raise ValueError(f"no rank records under {path}")
    ranks = [json.loads(p.read_text()) for p in rank_paths]
    ranks.sort(key=lambda r: int(r["rank"]))
    first = ranks[0]
    world_size = int(first["world_size"])
    if len(ranks) != world_size:
        raise ValueError(f"expected {world_size} rank records, found {len(ranks)}")

    def maximum(key: str) -> float:
        return max(float(r.get(key, 0.0)) for r in ranks)

    ad_s = maximum("ad_s")
    halo_s = maximum("halo_s")
    out_dir = path / "ad_shard_dist_out"
    batch_paths = sorted(out_dir.glob("batch_node*.json"))
    if not batch_paths:
        batch_paths = sorted(path.glob("batch_node*.json"))
    batches = [json.loads(p.read_text()) for p in batch_paths]
    node_paths = sorted(out_dir.glob("node*.json"))
    if not node_paths:
        node_paths = sorted(path.glob("node*.json"))
    nodes = [json.loads(p.read_text()) for p in node_paths]
    allocated_domains = sum(int(b["populated_domains"]) for b in batches)
    if allocated_domains <= 0:
        allocated_domains = world_size
    grads = first["grads"]
    grad_spread = {name: max(_rel(r["grads"][name], grads[name]) for r in ranks) for name in grads}
    fx_spread = max(_rel(a, b) for r in ranks for a, b in zip(r["fx"], first["fx"]))
    loss_spread = max(_rel(r["loss"], first["loss"]) for r in ranks)
    steps = int(first["steps"])
    return {
        "rank_count": len(ranks),
        "world_size": world_size,
        "L": float(first["L"]),
        "steps": steps,
        "form": first["form"],
        "dtype": first["dtype"],
        "sdf_dtype": first.get("sdf_dtype", first["dtype"]),
        "slabs": [[int(r["z0"]), int(r["z0"] + r["nzl"])] for r in ranks],
        "ad_fwd_s": maximum("ad_fwd_s"),
        "ad_bwd_s": maximum("ad_bwd_s"),
        "ad_s": ad_s,
        "ad_step_s": ad_s / steps if steps else None,
        "halo_s": halo_s,
        "halo_fraction": halo_s / ad_s if ad_s else None,
        "fwd_s": maximum("fwd_s") if any("fwd_s" in r for r in ranks) else None,
        "peak_rss_mb_max": maximum("peak_rss_mb"),
        "peak_rss_mb_min": min(float(r.get("peak_rss_mb", 0.0)) for r in ranks),
        "loss": float(first["loss"]),
        "fx": [float(x) for x in first["fx"]],
        "grads": grads,
        "loss_spread": loss_spread,
        "fx_spread": fx_spread,
        "grad_spread": grad_spread,
        "threads_min": min(int(r["threads"]) for r in ranks),
        "threads_max": max(int(r["threads"]) for r in ranks),
        "node_cpus": sorted({int(r.get("node_cpus", 0)) for r in ranks}),
        "local_ranks": sorted({int(r.get("local_ranks", 0)) for r in ranks}),
        "distributed_init": sorted({str(r.get("distributed_init", "unknown")) for r in ranks}),
        "batch_classes": sorted({str(b["batch"]) for b in batches}),
        "batches": batches,
        "allocated_domains": allocated_domains,
        "busy_domains": world_size,
        "allocated_domain_s": allocated_domains * ad_s,
        "busy_domain_s": world_size * ad_s,
        "utilization": world_size / allocated_domains if allocated_domains else None,
        "return_codes": [int(n["returncode"]) for n in nodes],
        "per_rank": [
            {
                key: r.get(key)
                for key in (
                    "rank",
                    "node_index",
                    "z0",
                    "nzl",
                    "ad_fwd_s",
                    "ad_bwd_s",
                    "ad_s",
                    "halo_s",
                    "halo_bytes",
                    "peak_rss_mb",
                    "threads",
                    "batch",
                )
            }
            for r in ranks
        ],
    }


def _numerical_comparison(
    actual: dict[str, Any], reference: dict[str, Any], tol: float
) -> dict[str, Any]:
    if len(actual["fx"]) != len(reference["fx"]):
        raise ValueError("force histories have different lengths")
    fx = [_rel(a, b) for a, b in zip(actual["fx"], reference["fx"])]
    grads = {
        name: _rel(actual["grads"][name], reference["grads"][name]) for name in actual["grads"]
    }
    loss = _rel(actual["loss"], reference["loss"])
    max_fx = max(fx)
    max_grad = max(grads.values())
    return {
        "tolerance": tol,
        "rel_loss": loss,
        "rel_fx_max": max_fx,
        "rel_fx": fx,
        "rel_grad": grads,
        "rel_grad_max": max_grad,
        "pass": max(loss, max_fx, max_grad) <= tol,
        "same_steps": actual["steps"] == reference["steps"],
        "same_form": actual["form"] == reference["form"],
        "same_dtype": actual["dtype"] == reference["dtype"],
        "same_sdf_dtype": actual["sdf_dtype"] == reference["sdf_dtype"],
    }


def _account(job: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    speedup = baseline["ad_s"] / job["ad_s"] if job["ad_s"] else None
    domain_ratio = job["world_size"] / baseline["world_size"]
    useful_domain_s = baseline["world_size"] * baseline["ad_s"]
    return {
        "baseline": None,
        "same_batch": bool(
            set(job["batch_classes"]) & set(baseline["batch_classes"])
            and len(job["batch_classes"]) == 1
            and len(baseline["batch_classes"]) == 1
        ),
        "same_steps": job["steps"] == baseline["steps"],
        "speedup": speedup,
        "domain_ratio": domain_ratio,
        "effective_efficiency": speedup / domain_ratio if speedup is not None else None,
        "useful_domain_s": useful_domain_s,
        "waste_domain_s": job["allocated_domain_s"] - useful_domain_s,
    }


def _historical(path: Path, tag: str) -> dict[str, Any]:
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data.get("runs", [])
    matches = [r for r in rows if r.get("tag") == tag]
    if len(matches) != 1:
        raise ValueError(f"historical tag {tag!r} matched {len(matches)} rows")
    row = matches[0]
    keys = (
        "tag",
        "L",
        "steps",
        "form",
        "world",
        "threads",
        "sdf_dtype",
        "loss",
        "fx",
        "grads",
        "ad_fwd_s",
        "ad_bwd_s",
        "ad_s",
        "halo_s",
        "halo_fraction",
    )
    return {key: row[key] for key in keys if key in row}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--output", required=True)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--historical", default="")
    ap.add_argument("--historical-tag", default="")
    args = ap.parse_args()

    jobs: dict[str, dict[str, Any]] = {}
    for spec in args.job:
        name, raw_path = spec.split("=", 1)
        jobs[name] = _load_job(Path(raw_path))
    result: dict[str, Any] = {
        "schema": "ad-shard-dist-collect/1",
        "tolerance": args.tol,
        "jobs": jobs,
        "comparisons": {},
        "accounts": {},
    }
    if args.baseline:
        baseline = jobs[args.baseline]
        for name, job in jobs.items():
            if name == args.baseline:
                continue
            result["comparisons"][name] = _numerical_comparison(job, baseline, args.tol)
            account = _account(job, baseline)
            account["baseline"] = args.baseline
            result["accounts"][name] = account
    if args.historical:
        if not args.historical_tag:
            ap.error("--historical requires --historical-tag")
        result["historical"] = _historical(Path(args.historical), args.historical_tag)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "jobs": list(jobs)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

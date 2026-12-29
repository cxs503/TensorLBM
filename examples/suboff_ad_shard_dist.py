#!/usr/bin/env python3
"""Per-rank entry point for the environment-initialised sharded SUBOFF AD step.

The launcher exports the four standard PyTorch distributed variables.  This
entry point derives the per-rank thread count from the allocated CPU count and
the number of ranks on the node, then writes one ``rank<RANK>.json`` record.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tensorlbm.suboff_ad import SuboffAdConfig
from tensorlbm.suboff_ad_shard import run_rank


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        raise SystemExit(f"missing required environment variable {name}")
    return value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--fwd-steps", type=int, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--form", default="split", choices=["split", "packed"])
    ap.add_argument("--init", default="rest", choices=["rest", "uniform"])
    ap.add_argument("--solver", default="gemm", choices=["gemm", "eager"])
    ap.add_argument("--backward-precision", default="float64")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--mults", default="")
    ap.add_argument("--fd", default="")
    ap.add_argument("--fd-rel", default="1e-2")
    ap.add_argument("--sdf-dtype", default="")
    ap.add_argument("--out-dir", default="ad_shard_dist_out")
    ap.add_argument("--local-ranks", type=int, default=int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    ap.add_argument(
        "--node-cpus",
        type=int,
        default=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1,
    )
    args = ap.parse_args()

    rank = int(_required_env("RANK"))
    world_size = int(_required_env("WORLD_SIZE"))
    _required_env("MASTER_ADDR")
    int(_required_env("MASTER_PORT"))
    env_local = os.environ.get("LOCAL_WORLD_SIZE")
    if env_local not in (None, ""):
        try:
            env_local_ranks = int(env_local)
        except ValueError:
            raise SystemExit("LOCAL_WORLD_SIZE must be an integer") from None
        if env_local_ranks != args.local_ranks:
            raise SystemExit(
                f"LOCAL_WORLD_SIZE={env_local_ranks} disagrees with --local-ranks="
                f"{args.local_ranks}"
            )
    if args.local_ranks < 1 or args.node_cpus < 1:
        raise SystemExit("--local-ranks and --node-cpus must be positive")
    if args.node_cpus % args.local_ranks:
        raise SystemExit("--node-cpus must be divisible by --local-ranks")
    threads = args.node_cpus // args.local_ranks

    cfg = SuboffAdConfig(
        L=args.L,
        n_steps=args.steps,
        device="cpu",
        dtype=args.dtype,
        form=args.form,
        init=args.init,
        solver=args.solver,
        backward_precision=args.backward_precision,
        checkpoint=not args.no_checkpoint,
        mults=json.loads(args.mults) if args.mults else {},
    )
    result = run_rank(
        cfg,
        rank,
        world_size,
        steps=args.steps,
        fwd_steps=args.fwd_steps,
        threads=threads,
        fd_params=tuple(x for x in args.fd.split(",") if x),
        fd_rel=args.fd_rel,
        sdf_dtype=args.sdf_dtype or None,
    )
    result["distributed_init"] = "environment"
    result["local_ranks"] = args.local_ranks
    result["node_cpus"] = args.node_cpus
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"rank{rank}.json").open("w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

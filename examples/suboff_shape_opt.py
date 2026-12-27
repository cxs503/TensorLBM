"""Container micro-loop of the SUBOFF shape optimization (one rank, two iterations by default).

    PYTHONPATH=src python examples/suboff_shape_opt.py --L 12 --windows 4 --iters 2 \
        --out docs/evidence/ad_opt1/micro_loop_L12.json

The driver of :mod:`tensorlbm.suboff_shape_opt` (reference geometry, projected gradient with
backtracking, volume projection) writes every quantity of every iteration to the JSON file.
Pass ``--world-size N --bind numa`` to run the same loop on N NUMA domains.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.suboff_shape_opt import main  # noqa: E402


def _fast(argv: list[str]) -> int:
    """Forward-only fast path for a given shape (``--mults``), same outputs as its own CLI.

    ``tensorlbm.suboff_fast_cpu`` is used unchanged; this wrapper only passes multipliers that its
    command line does not expose, so that the baseline and an optimised shape are run by the same
    code.
    """
    import argparse
    import json

    import numpy as np

    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--P", type=int, default=1)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--init", default="rest")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pin", default="numa")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--mults", default="")
    ap.add_argument("--fx-file", default="")
    ap.add_argument("--dump-final", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    cfg = SuboffFastConfig(
        L=a.L,
        steps=a.steps,
        warm=a.warm,
        P=a.P,
        threads=a.threads,
        pin=a.pin,
        init=a.init,
        log_every=a.log_every,
        mults=json.loads(a.mults) if a.mults else {},
        fx_file=a.fx_file,
        dump_final=a.dump_final,
        tag=a.tag,
    )
    print("MULTS " + json.dumps(cfg.mults), flush=True)
    rec = run_suboff_fast(cfg)
    if "final" in rec:
        np.save(cfg.dump_final, rec.pop("final"))
    if "w" in rec:
        np.save(a.dump_final.replace(".npy", "_w.npy") if a.dump_final else "w.npy", rec.pop("w"))
    print("SRES " + json.dumps(rec), flush=True)
    print("SDONE", flush=True)
    return 1 if "error" in rec else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fast":
        raise SystemExit(_fast(sys.argv[2:]))
    raise SystemExit(main())

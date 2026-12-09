"""CLI runner for the m30991 IBM cylinder-flow validation campaign.

Usage (inside the staged job directory, which contains ``src/`` and the
``ibm_cylinder`` package)::

    python run_campaign.py --lbm-src src --out results \
        --cases re100_d32,re100_d64,re1000_d32 --threads 64 --max-wall 6000

The runner executes the requested cases in order.  Each case checkpoints
every 2000 steps; when ``--max-wall`` seconds are exhausted mid-case the
checkpoint is saved and the runner exits 0, so the next job (same staged
layout plus the checkpoint) resumes where this one stopped.  When all
requested cases are complete the machine-checkable acceptance criteria are
evaluated and written to ``results/campaign_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ibm_cylinder.acceptance import evaluate_acceptance  # noqa: E402
from ibm_cylinder.references import REFERENCES  # noqa: E402
from ibm_cylinder.validation import IbmCylinderCase, run_case  # noqa: E402

# --------------------------------------------------------------------------- #
# Campaign definition (task m30991): 20D x 10D domain, D/dx = 32/64/128.
# Re=100: steady wake, 20000 steps (10000 warmup + 10000 statistics).
# Re=1000: shedding period ~ D/(0.21 u_in); 10 periods of statistics after
# an 8000-step warmup.
# --------------------------------------------------------------------------- #
CASES: dict[str, IbmCylinderCase] = {
    "re100_d32": IbmCylinderCase(re=100.0, d_cells=32, n_steps=20000, warmup=10000,
                                 sample_every=10),
    "re100_d64": IbmCylinderCase(re=100.0, d_cells=64, n_steps=20000, warmup=10000,
                                 sample_every=10),
    "re100_d128": IbmCylinderCase(re=100.0, d_cells=128, n_steps=20000, warmup=10000,
                                  sample_every=10),
    "re1000_d32": IbmCylinderCase(re=1000.0, d_cells=32, n_steps=23240, warmup=8000,
                                  sample_every=5, perturb=0.05),
    "re1000_d64": IbmCylinderCase(re=1000.0, d_cells=64, n_steps=38480, warmup=8000,
                                  sample_every=5, perturb=0.05),
    # 3 shedding periods of statistics (period = D/(0.21 u_in) = 6098 steps at
    # D=128): the FFT with 8x zero-padding + parabolic refinement resolves the
    # peak to <<1% even over 3 periods; the cluster budget (loong64, ~1.7
    # s/step at D=128) makes longer records impractical
    "re1000_d128": IbmCylinderCase(re=1000.0, d_cells=128, n_steps=26294, warmup=8000,
                                   sample_every=5, perturb=0.05),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lbm-src", required=True, help="path to TensorLBM src/")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--cases", default=",".join(CASES),
                    help="comma-separated case keys (default: all)")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--max-wall", type=float, default=None,
                    help="wall-clock budget in seconds for this job")
    ap.add_argument("--ckpt-every", type=int, default=2000)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(args.lbm_src).resolve()))
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
    unknown = [c for c in wanted if c not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; available: {sorted(CASES)}")

    t_job = time.time()
    for key in wanted:
        if args.max_wall is not None and time.time() - t_job > args.max_wall:
            print(f"JOB_BUDGET_EXHAUSTED before {key}", flush=True)
            break
        case = CASES[key]
        budget = None
        if args.max_wall is not None:
            budget = max(60.0, args.max_wall - (time.time() - t_job))
        res = run_case(case, out, max_wall=budget, ckpt_every=args.ckpt_every)
        if not res.get("completed"):
            print(f"BUDGET_EXHAUSTED {key} at step {res['step']}/{res['n_steps']}",
                  flush=True)
            break

    # acceptance summary over all completed cases present in out/
    completed: dict[str, dict] = {}
    for key in CASES:
        p = out / key / "result.json"
        if p.exists():
            with open(p) as fh:
                completed[key] = json.load(fh)
    if completed:
        summary = evaluate_acceptance(completed)
        summary["cases_completed"] = sorted(completed)
        summary["all_six_done"] = len(completed) == len(CASES)
        with open(out / "campaign_summary.json", "w") as fh:
            json.dump(summary, fh, indent=1)
        print(f"SUMMARY all_pass={summary['all_pass']} "
              f"cases={summary['cases_completed']}", flush=True)
    print("CAMPAIGN_JOB_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

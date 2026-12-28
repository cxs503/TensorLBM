#!/usr/bin/env python3
"""RV-AD1-EVID1: recompute the remote re-measurement numbers from the ingested JSON.

Reads only (repository-relative):
  docs/evidence/review_rvad1/remote_L120.json   (2 records: world-1 4-domain baseline, 16-rank sharded)
  docs/evidence/review_rvad1/node_before.json   (node state before the job)
  docs/evidence/ad_shard1/runs_p1s.json         (PR #3886 sdf64 arm, self-measured)

Recomputes:
  (a) fwd_step and AD-step speed-ups (16 ranks vs world 1)
  (b) relative differences of the four shape-parameter gradients, loss and fx
      (16 ranks vs world 1)
  (c) percentage differences vs the #3886 sdf64 arm (runs_p1s.json)

Conventions (as recorded in the review document):
  * AD step = max over ranks of ad_fwd_s + max over ranks of ad_bwd_s
    (the top-level ad_s of each record; verified against per_rank below).
  * halo wait = per-rank halo_s; the top-level halo_s is the max over ranks and
    halo_fraction = max halo / ad_s.

Default mode: writes docs/evidence/review_rvad1/remote_recompute.json
--check mode: verifies that the numbers printed in the review document
  (docs/reviews/2026-12-ad-gemm-batch-independent-review.md, section
  "Remote re-measurement (RV-AD1-EVID1)") match the recomputation, rounded to
  the printed precision; exits non-zero on any mismatch or missing string.

Pure standard library. No network. No paths outside the repository.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EV = "docs/evidence/review_rvad1"
OUT = REPO / EV / "remote_recompute.json"
DOC = REPO / "docs" / "reviews" / "2026-12-ad-gemm-batch-independent-review.md"

GRAD_PARAMS = ["r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult"]


def rel(a: float, b: float) -> float:
    """Relative deviation |a-b|/|b| (b is the reference)."""
    if b == 0:
        return 0.0 if a == 0 else float("inf")
    return abs(a - b) / abs(b)


def load(p: str):
    return json.load(open(REPO / p))


def compute() -> dict:
    d = load(f"{EV}/remote_L120.json")
    base, shard = d[0], d[1]
    assert base["tag"] == "W4P_sdf64_base_t148_w1", base["tag"]
    assert shard["tag"] == "W4P_sdf64_t24_w16", shard["tag"]
    assert base["world_size"] == 1 and shard["world_size"] == 16
    assert base["sdf_dtype"] == "float64" and shard["sdf_dtype"] == "float64"
    assert base["L"] == 120.0 and shard["L"] == 120.0
    assert base["threads"] == 148 and shard["threads"] == 24

    pr = shard["per_rank"]
    assert len(pr) == 16
    # AD-step convention: top-level ad_s = max(ad_fwd_s) + max(ad_bwd_s) over ranks
    ad_max = max(r["ad_fwd_s"] for r in pr) + max(r["ad_bwd_s"] for r in pr)
    assert abs(shard["ad_s"] - ad_max) < 1e-9, (shard["ad_s"], ad_max)
    assert abs(base["ad_s"] - (base["ad_fwd_s"] + base["ad_bwd_s"])) < 1e-9

    halos = [r["halo_s"] for r in pr]
    rss = [r["peak_rss_mb"] for r in pr]

    p1s = load("docs/evidence/ad_shard1/runs_p1s.json")
    pb, ps = p1s[0], p1s[1]
    assert pb["tag"] == "W4P_sdf64_base_t148_w1" and ps["tag"] == "W4P_sdf64_t24_w16"
    assert pb["sdf_dtype"] == "float64" and ps["sdf_dtype"] == "float64"

    nb = load(f"{EV}/node_before.json")
    free = {k: v for k, v in nb["free_mb"].items() if v > 0}

    grad_rel = {k: rel(shard["grads"][k], base["grads"][k]) for k in GRAD_PARAMS}
    fx_rel = [rel(x, y) for x, y in zip(shard["fx"], base["fx"])]

    return {
        "anchor": "RV-AD1-EVID1",
        "config": {
            "L": 120.0,
            "form": "packed",
            "state_dtype": base["dtype"],
            "sdf_dtype": "float64",
            "steps": base["steps"],
            "fwd_steps_measured": base["fwd_steps"],
            "baseline": "1 process, 4 NUMA domains, 148 threads",
            "sharded": "16 ranks x 24 threads, one rank per NUMA domain",
            "node": "single node, 608-core Armv9 CPU, 16 NUMA domains, exclusive job",
        },
        "baseline_world1": {
            "fwd_step_s": base["fwd_step_s"],
            "ad_fwd_s": base["ad_fwd_s"],
            "ad_bwd_s": base["ad_bwd_s"],
            "ad_s": base["ad_s"],
            "peak_rss_gb": base["peak_rss_mb"] / 1000.0,
            "loss": base["loss"],
            "fx": base["fx"],
            "grads": base["grads"],
        },
        "sharded_16rank": {
            "fwd_step_s": shard["fwd_step_s"],
            "fwd_mlups": shard["fwd_mlups"],
            "ad_fwd_s": shard["ad_fwd_s"],
            "ad_bwd_s": shard["ad_bwd_s"],
            "ad_s": shard["ad_s"],
            "halo_s_min": min(halos),
            "halo_s_max": max(halos),
            "halo_s_mean": sum(halos) / len(halos),
            "halo_fraction_max": max(halos) / shard["ad_s"],
            "halo_fraction_rank0": pr[0]["halo_s"] / shard["ad_s"],
            "peak_rss_gb_min": min(rss) / 1000.0,
            "peak_rss_gb_max": max(rss) / 1000.0,
            "loss": shard["loss"],
            "fx": shard["fx"],
            "grads": shard["grads"],
        },
        "speedup_16rank_vs_world1": {
            "fwd_step": base["fwd_step_s"] / shard["fwd_step_s"],
            "ad_step": base["ad_s"] / shard["ad_s"],
        },
        "gradient_equivalence_16rank_vs_world1": {
            **{k: grad_rel[k] for k in GRAD_PARAMS},
            "loss": rel(shard["loss"], base["loss"]),
            "fx": fx_rel,
            "fx_max": max(fx_rel),
        },
        "vs_pr3886_sdf64_arm_runs_p1s": {
            "baseline_ad_s_ours": base["ad_s"],
            "baseline_ad_s_p1s": pb["ad_s"],
            "baseline_ad_pct": (base["ad_s"] - pb["ad_s"]) / pb["ad_s"] * 100.0,
            "sharded_ad_s_ours": shard["ad_s"],
            "sharded_ad_s_p1s": ps["ad_s"],
            "sharded_ad_pct": (shard["ad_s"] - ps["ad_s"]) / ps["ad_s"] * 100.0,
            "p1s_speedup": pb["ad_s"] / ps["ad_s"],
            "p1s_halo_s": ps["halo_s"],
            "p1s_halo_fraction": ps["halo_fraction"],
        },
        "node_before": {
            "load1": nb["load1"],
            "busy_jobs": nb["busy"],
            "populated_domains": nb["populated_domains"],
            "free_mb_min": min(free.values()),
            "free_mb_max": max(free.values()),
        },
        "conventions": {
            "ad_step": "ad_s = max over ranks of ad_fwd_s + max over ranks of ad_bwd_s",
            "halo": "per-rank halo_s; top-level halo_s is the max over ranks; halo_fraction = max halo / ad_s",
            "gradient_rel": "|g_16rank - g_world1| / |g_world1|",
        },
    }


def siground(x: float, sig: int = 3) -> float:
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


def within_dec(printed: float, recomputed: float, decimals: int) -> bool:
    return abs(recomputed - printed) <= 0.5 * 10 ** (-decimals) + 1e-12


def within_sig(printed: float, recomputed: float, sig: int = 3) -> bool:
    return siground(printed, sig) == siground(recomputed, sig)


# Printed values as they appear in the review document, section
# "Remote re-measurement (RV-AD1-EVID1)". Each entry: the exact string as
# printed, the parsed value, a getter on the recomputation, and the rounding
# mode ("dec" = fixed decimals, "sig" = significant figures).
CHECKS: list[dict] = [
    # baseline (world 1, 4 domains, 148 threads)
    {"label": "baseline fwd_step_s", "doc": "10.909", "value": 10.909,
     "get": lambda r: r["baseline_world1"]["fwd_step_s"], "mode": "dec", "prec": 3},
    {"label": "baseline ad_fwd_s", "doc": "20.260", "value": 20.260,
     "get": lambda r: r["baseline_world1"]["ad_fwd_s"], "mode": "dec", "prec": 3},
    {"label": "baseline ad_bwd_s", "doc": "8.205", "value": 8.205,
     "get": lambda r: r["baseline_world1"]["ad_bwd_s"], "mode": "dec", "prec": 3},
    {"label": "baseline ad_s", "doc": "28.465", "value": 28.465,
     "get": lambda r: r["baseline_world1"]["ad_s"], "mode": "dec", "prec": 3},
    {"label": "baseline peak RSS (GB)", "doc": "78.96", "value": 78.96,
     "get": lambda r: r["baseline_world1"]["peak_rss_gb"], "mode": "dec", "prec": 2},
    # sharded (16 ranks x 24 threads)
    {"label": "sharded fwd_step_s", "doc": "2.024", "value": 2.024,
     "get": lambda r: r["sharded_16rank"]["fwd_step_s"], "mode": "dec", "prec": 3},
    {"label": "sharded fwd MLUPS", "doc": "22.59", "value": 22.59,
     "get": lambda r: r["sharded_16rank"]["fwd_mlups"], "mode": "dec", "prec": 2},
    {"label": "sharded ad_fwd_s", "doc": "8.065", "value": 8.065,
     "get": lambda r: r["sharded_16rank"]["ad_fwd_s"], "mode": "dec", "prec": 3},
    {"label": "sharded ad_bwd_s", "doc": "2.998", "value": 2.998,
     "get": lambda r: r["sharded_16rank"]["ad_bwd_s"], "mode": "dec", "prec": 3},
    {"label": "sharded ad_s", "doc": "11.063", "value": 11.063,
     "get": lambda r: r["sharded_16rank"]["ad_s"], "mode": "dec", "prec": 3},
    {"label": "halo min (s)", "doc": "0.441", "value": 0.441,
     "get": lambda r: r["sharded_16rank"]["halo_s_min"], "mode": "dec", "prec": 3},
    {"label": "halo max (s)", "doc": "6.648", "value": 6.648,
     "get": lambda r: r["sharded_16rank"]["halo_s_max"], "mode": "dec", "prec": 3},
    {"label": "halo mean (s)", "doc": "3.652", "value": 3.652,
     "get": lambda r: r["sharded_16rank"]["halo_s_mean"], "mode": "dec", "prec": 3},
    {"label": "halo fraction (max halo / ad_s)", "doc": "0.6009", "value": 0.6009,
     "get": lambda r: r["sharded_16rank"]["halo_fraction_max"], "mode": "dec", "prec": 4},
    {"label": "peak RSS min (GB/rank)", "doc": "6.56", "value": 6.56,
     "get": lambda r: r["sharded_16rank"]["peak_rss_gb_min"], "mode": "dec", "prec": 2},
    {"label": "peak RSS max (GB/rank)", "doc": "9.91", "value": 9.91,
     "get": lambda r: r["sharded_16rank"]["peak_rss_gb_max"], "mode": "dec", "prec": 2},
    # speed-ups
    {"label": "fwd_step speed-up", "doc": "5.39", "value": 5.39,
     "get": lambda r: r["speedup_16rank_vs_world1"]["fwd_step"], "mode": "dec", "prec": 2},
    {"label": "AD-step speed-up", "doc": "2.57", "value": 2.57,
     "get": lambda r: r["speedup_16rank_vs_world1"]["ad_step"], "mode": "dec", "prec": 2},
    # gradient equivalence (16 ranks vs world 1)
    {"label": "grad r_over_l rel diff", "doc": "2.44e-7", "value": 2.44e-7,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["r_over_l"], "mode": "sig", "prec": 3},
    {"label": "grad l_over_d_mult rel diff", "doc": "2.85e-7", "value": 2.85e-7,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["l_over_d_mult"], "mode": "sig", "prec": 3},
    {"label": "grad nose_len_mult rel diff", "doc": "1.03e-7", "value": 1.03e-7,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["nose_len_mult"], "mode": "sig", "prec": 3},
    {"label": "grad stern_len_mult rel diff", "doc": "1.25e-7", "value": 1.25e-7,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["stern_len_mult"], "mode": "sig", "prec": 3},
    {"label": "loss rel diff", "doc": "1.57e-6", "value": 1.57e-6,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["loss"], "mode": "sig", "prec": 3},
    {"label": "fx max rel diff", "doc": "1.33e-5", "value": 1.33e-5,
     "get": lambda r: r["gradient_equivalence_16rank_vs_world1"]["fx_max"], "mode": "sig", "prec": 3},
    # raw gradient values (printed to 6 decimals)
    {"label": "grad r_over_l world1", "doc": "180.134337", "value": 180.134337,
     "get": lambda r: r["baseline_world1"]["grads"]["r_over_l"], "mode": "dec", "prec": 6},
    {"label": "grad r_over_l 16rank", "doc": "180.134293", "value": 180.134293,
     "get": lambda r: r["sharded_16rank"]["grads"]["r_over_l"], "mode": "dec", "prec": 6},
    {"label": "grad l_over_d_mult world1", "doc": "-8.601984", "value": -8.601984,
     "get": lambda r: r["baseline_world1"]["grads"]["l_over_d_mult"], "mode": "dec", "prec": 6},
    {"label": "grad l_over_d_mult 16rank", "doc": "-8.601982", "value": -8.601982,
     "get": lambda r: r["sharded_16rank"]["grads"]["l_over_d_mult"], "mode": "dec", "prec": 6},
    {"label": "grad nose_len_mult world1", "doc": "-0.575095", "value": -0.575095,
     "get": lambda r: r["baseline_world1"]["grads"]["nose_len_mult"], "mode": "dec", "prec": 6},
    {"label": "grad nose_len_mult 16rank", "doc": "-0.575095", "value": -0.575095,
     "get": lambda r: r["sharded_16rank"]["grads"]["nose_len_mult"], "mode": "dec", "prec": 6},
    {"label": "grad stern_len_mult world1", "doc": "-1.365392", "value": -1.365392,
     "get": lambda r: r["baseline_world1"]["grads"]["stern_len_mult"], "mode": "dec", "prec": 6},
    {"label": "grad stern_len_mult 16rank", "doc": "-1.365392", "value": -1.365392,
     "get": lambda r: r["sharded_16rank"]["grads"]["stern_len_mult"], "mode": "dec", "prec": 6},
    {"label": "loss world1", "doc": "11.524189", "value": 11.524189,
     "get": lambda r: r["baseline_world1"]["loss"], "mode": "dec", "prec": 6},
    {"label": "loss 16rank", "doc": "11.524171", "value": 11.524171,
     "get": lambda r: r["sharded_16rank"]["loss"], "mode": "dec", "prec": 6},
    # vs #3886 sdf64 arm (runs_p1s.json)
    {"label": "baseline AD step vs p1s (%)", "doc": "-14.6", "value": -14.6,
     "get": lambda r: r["vs_pr3886_sdf64_arm_runs_p1s"]["baseline_ad_pct"], "mode": "dec", "prec": 1},
    {"label": "sharded AD step vs p1s (%)", "doc": "-25.1", "value": -25.1,
     "get": lambda r: r["vs_pr3886_sdf64_arm_runs_p1s"]["sharded_ad_pct"], "mode": "dec", "prec": 1},
    {"label": "p1s speed-up", "doc": "2.26", "value": 2.26,
     "get": lambda r: r["vs_pr3886_sdf64_arm_runs_p1s"]["p1s_speedup"], "mode": "dec", "prec": 2},
    {"label": "p1s halo fraction", "doc": "0.676", "value": 0.676,
     "get": lambda r: r["vs_pr3886_sdf64_arm_runs_p1s"]["p1s_halo_fraction"], "mode": "dec", "prec": 3},
    # node state before the job
    {"label": "node load1 before", "doc": "5.46", "value": 5.46,
     "get": lambda r: r["node_before"]["load1"], "mode": "dec", "prec": 2},
    {"label": "halo fraction rank0 (own halo / AD step)", "doc": "0.512", "value": 0.512,
     "get": lambda r: r["sharded_16rank"]["halo_fraction_rank0"], "mode": "dec", "prec": 3},
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true",
                        help="verify the numbers printed in the review document "
                             "against the recomputation; non-zero exit on mismatch")
    args = parser.parse_args()

    res = compute()

    if not args.check:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=1) + "\n")
        print(f"wrote {args.output.relative_to(REPO)}")
        return 0

    doc_text = DOC.read_text()
    results = []
    n_fail = 0
    for c in CHECKS:
        recomputed = c["get"](res)
        in_doc = c["doc"] in doc_text
        if c["mode"] == "dec":
            ok = within_dec(c["value"], recomputed, c["prec"])
        else:
            ok = within_sig(c["value"], recomputed, c["prec"])
        status = "PASS" if (ok and in_doc) else "FAIL"
        if status == "FAIL":
            n_fail += 1
        results.append({
            "label": c["label"],
            "printed": c["value"],
            "recomputed": recomputed,
            "in_document": in_doc,
            "match": status,
        })
        print(f"{status:4s} {c['label']}: printed={c['value']} recomputed={recomputed:.10g} in_doc={in_doc}")

    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    if n_fail:
        print(f"FAIL: {n_fail} check(s) do not match the recomputation or are missing from the document")
        return 1
    print("OK: all printed numbers match the recomputation at the printed precision")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

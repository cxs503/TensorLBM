"""Re-runnable mutation matrix for the T13 AD micro-benchmark fail-closed gate.

Builds the pre-registered mutant documents (M0-M7, S1-S5, W1) from the
committed result, runs the gate on each, and writes the observed-vs-expected
table to ``docs/theme_adapp_1231_1659_39/mutation_matrix.json``.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1231_1659_39_run_gate_matrix.py \
        --out docs/theme_adapp_1231_1659_39/mutation_matrix.json

Exit 0 when every observed verdict matches the pre-declared expectation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.theme_adapp_1231_1659_39_ad_bench_gate import gate  # noqa: E402

COMMITTED = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..",
    "docs", "evidence", "ad_micro_bench",
    "theme-adapp-1231-1231-59_result.json",
)


def _mutate(doc, **kw):
    d = copy.deepcopy(doc)
    d.update(kw)
    return d


def _common_mode(doc, factor):
    return _mutate(doc, cd=doc["cd"] * factor, ad_grad=doc["ad_grad"] * factor,
                   fd_grad=doc["fd_grad"] * factor)


def build_matrix(committed):
    """(id, description, expected_verdict, document) rows, pre-declared."""
    fd = committed["fd_grad"]
    rows = [
        ("M0", "control: committed result", "PASS", committed),
        ("M1", "drag normalisation x2 (missing-q*L^2 class, common-mode)", "FAIL",
         _common_mode(committed, 2.0)),
        ("M2", "Reynolds number 5% off (common-mode)", "FAIL",
         _common_mode(committed, 1.05)),
        ("M3", "force functional uses squared solid weight (common-mode)", "FAIL",
         _common_mode(committed, 0.97)),
        ("M4", "AD path detaches solid weight of the loss (AD-only)", "FAIL",
         _mutate(committed, ad_grad=0.0, rel_err=abs(fd) / 1e-30)),
        ("M5", "AD path relaxation time offset (AD-only)", "FAIL",
         _mutate(committed, ad_grad=committed["ad_grad"] * (1.0 + 2e-3), rel_err=2e-3)),
        ("M6", "FD reference broken (FD-only)", "FAIL",
         _mutate(committed, fd_grad=fd * 0.5,
                 rel_err=abs(committed["ad_grad"] - fd * 0.5) / abs(committed["ad_grad"]))),
        ("M7", "weight decoupled from shape parameters (zero gradient, rel_err=0)", "FAIL",
         _mutate(committed, ad_grad=0.0, fd_grad=0.0, rel_err=0.0)),
        ("S1", "unknown field", "FAIL", _mutate(committed, extra_field=1.0)),
        ("S2", "negative total_s", "FAIL",
         _mutate(committed, forward_s=6.0, backward_s=6.0, total_s=-1.0)),
        ("S3", "non-finite cd", "FAIL", _mutate(committed, cd=float("nan"))),
        ("S4", "illegal verdict string", "FAIL", _mutate(committed, verdict="MAYBE")),
        ("S5", "missing required field fd_grad", "FAIL",
         {k: v for k, v in committed.items() if k != "fd_grad"}),
        ("W1", "total_s over the 10 s budget", "FAIL",
         _mutate(committed, forward_s=6.0, backward_s=6.0, total_s=12.0)),
    ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(COMMITTED, "r", encoding="utf-8") as fh:
        committed = json.load(fh)

    rows = []
    all_match = True
    for mid, desc, expected, doc in build_matrix(committed):
        v = gate(doc)
        observed = v["verdict"]
        match = observed == expected
        all_match = all_match and match
        failed = [name for name, c in v["checks"].items() if not c["ok"]]
        rows.append({
            "id": mid,
            "description": desc,
            "expected": expected,
            "observed": observed,
            "match": match,
            "failed_checks": failed,
            "ad_vs_fd_ok": v["checks"]["ad_vs_fd"]["ok"],
        })

    payload = {
        "gate": "theme_adapp_1231_1659_39_ad_bench_gate",
        "reference": "docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json",
        "n_rows": len(rows),
        "n_match": sum(1 for r in rows if r["match"]),
        "all_match": all_match,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"{payload['n_match']}/{payload['n_rows']} rows match the pre-declared expectation")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())

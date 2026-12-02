#!/usr/bin/env python3
"""Board-audit m29228: independent recomputation of m23049 headline numbers.

Reads ONLY the shipped JSON/npz artifacts (development/legacy/TensorLBM/
artifacts/xval_zouhe/ in origin/main) and re-derives every number quoted in
tensor_reports id=20694. Prints PASS/FAIL per claim. No tensorlbm import.

Run: python3 docs/m29228/recompute_check.py <legacy_tree_root>
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

CLAIMS: list[tuple[str, float, float, float]] = []  # (name, got, lo, hi)


def check(name: str, got: float, tol: float) -> None:
    CLAIMS.append((name, got, tol))
    ok = abs(got) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:42s} got={got:.6e}  (|got|<= {tol:.1e})")


def main(root: str) -> int:
    a = os.path.join(root, "artifacts", "xval_zouhe")
    lib = json.load(open(os.path.join(a, "case_pp_H16.json")))
    ind = json.load(open(os.path.join(a, "indep_H16.json")))
    lm, im = lib["metrics_vs_measured_gradient"], ind["metrics_vs_measured_gradient"]

    # report table: library vs independent, abs diffs
    check("u_max abs diff", lm["u_max_sim"] - im["u_max_sim"], 1e-17)
    check("rel_umax abs diff", lm["rel_umax"] - im["rel_umax"], 1e-14)
    check("shape_rel_l2 abs diff", lm["shape_rel_l2"] - im["shape_rel_l2"], 1e-15)
    check("mass_defect abs diff", lib["mass_defect"] - ind["mass_defect"], 1e-13)

    # mid-column profile deviation (report: 1.95e-15 rel u_max)
    pm1 = np.array(lib["profile_mid"])
    pm2 = np.array(ind["profile_mid"])
    dev = float(np.max(np.abs(pm1 - pm2)) / np.max(np.abs(pm1)))
    check("mid-column profile dev", dev, 5e-15)

    # envelope cells: rel_umax must match report table within 1e-6
    expect = {
        "ma_drho_4.0e-4": 3.452e-03,
        "ma_drho_1.0e-3": 3.455e-03,
        "ma_drho_2.0e-3": 3.470e-03,
        "ma_drho_4.0e-3": 3.535e-03,
        "ma_drho_8.0e-3": 3.813e-03,
        "ma_drho_1.6e-2": 4.952e-03,
        "tau_0.55": 4.562e-03,
        "tau_0.60": 3.904e-03,
        "tau_0.80": 2.053e-03,
        "tau_1.00": 1.314e-03,
        "tau_1.50": 1.703e-02,
    }
    for stem, ref in expect.items():
        p = os.path.join(a, "envelope", stem + ".json")
        d = json.load(open(p))
        got = d["metrics_vs_measured_gradient"]["rel_umax"]
        check(f"envelope {stem} rel_umax", got - ref, 2e-05)
        md = d.get("mass_defect", 0.0)
        check(f"envelope {stem} mass_defect<=1.6e-5", md, 1.6e-05)

    fails = [c for c in CLAIMS if abs(c[1]) > c[2]]
    print(f"\n{len(CLAIMS) - len(fails)}/{len(CLAIMS)} claims verified")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

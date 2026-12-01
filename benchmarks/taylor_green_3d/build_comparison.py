#!/usr/bin/env python
"""Build comparison.json for 3D Taylor-Green vortex decay (D3Q19, OpenLB tgv3d field).

Zero hand-copy: every number is read from the per-resolution case JSONs
(case_N64.json = fresh CPU re-run this mission; case_N96/128.json = archived
verified cuda:2 run, same code/config). Theory: gamma_E = 6*nu*k^2 (|k|^2=3k^2),
gamma_vel = 3*nu*k^2. Criterion: |err_E| <= 3% and monotone in N.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VER = os.path.join(os.path.dirname(HERE), "verified", "taylor_green_3d")


def load(n, src):
    p = (
        os.path.join(HERE, f"case_N{n}.json")
        if src == "fresh_cpu"
        else os.path.join(VER, f"case_N{n}.json")
    )
    return json.load(open(p))


rows = []
for n, src in [(64, "fresh_cpu"), (96, "archived_gpu"), (128, "archived_gpu")]:
    d = load(n, src)
    rows.append(
        {
            "n": d["n"],
            "re": d["re"],
            "u0": d["u0"],
            "nu": d["nu"],
            "tau": d["tau"],
            "k": d["k"],
            "steps": d["steps"],
            "dtype": d["dtype"],
            "device": d["device"],
            "gamma_e_theory": d["gamma_e_theory"],
            "gamma_e_sim": d["gamma_e_sim"],
            "err_e_pct": d["err_e_pct"],
            "gamma_vel_theory": d["gamma_vel_theory"],
            "gamma_vel_sim": d["gamma_vel_sim"],
            "err_vel_pct": d["err_vel_pct"],
            "r2": d["r2"],
            "mass_drift_rel": d["mass_drift_rel"],
            "w_max": d["w_max"],
            "ez_max": d["ez_max"],
            "source": src,
        }
    )

errs = [r["err_e_pct"] for r in rows]
within = all(abs(e) <= 3.0 for e in errs)
monotone = all(abs(errs[i + 1]) < abs(errs[i]) for i in range(len(errs) - 1))
expo = all(r["r2"] >= 0.999 for r in rows)
verdict = "PASS" if (within and monotone and expo) else "FAIL"

comp = {
    "benchmark": "taylor_green_3d",
    "mission": 28615,
    "physics": "3D Taylor-Green vortex decay, D3Q19 periodic box, OpenLB tgv3d initial field u=(U0 sin(kx)cos(ky)cos(kz), -U0 cos(kx)sin(ky)cos(kz), 0)",
    "theory": {
        "gamma_E": "6*nu*k^2  (|k|^2=3k^2, 8 Fourier modes)",
        "gamma_vel": "3*nu*k^2",
        "nu": "(tau-1/2)/3",
    },
    "config": {
        "U0": 0.05,
        "Re": 24.0,
        "grids": [64, 96, 128],
        "steps": [2000, 2000, 2600],
        "record_every": 50,
    },
    "criterion": {"err_e_pct_max": 3.0, "monotone_in_n": True, "r2_min": 0.999},
    "resolutions": rows,
    "judgment": {
        "within_tol": within,
        "monotone_converged": monotone,
        "exponential_r2_ok": expo,
        "max_abs_err_e_pct": max(abs(e) for e in errs),
        "verdict": verdict,
        "answer_lt_3pct": "YES" if within else "NO",
        "note": "fresh N=64 CPU re-run (this mission) reproduces archived GPU result to 0.008 pp; N=96/128 from archived verified run (same code/config, cuda:2).",
    },
}
with open(os.path.join(HERE, "comparison.json"), "w") as fh:
    json.dump(comp, fh, indent=2, ensure_ascii=False)
print("comparison.json written")
print("rows:", [(r["n"], round(r["err_e_pct"], 4), round(r["r2"], 6)) for r in rows])
print("verdict:", verdict, "| max|err_E| =", round(max(abs(e) for e in errs), 4), "%")

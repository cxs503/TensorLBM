#!/usr/bin/env python3
"""Machine-asserted cross-validation gate -- anchor XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS.

This is the *entry* of the anchor deliverable.  It executes the registered
cross-validation cases (``tensorlbm.verification.xval``) with real solver runs,
asserts the declared thresholds (owner precision standard: error > 15%
unacceptable), and writes machine-checkable artifacts:

* ``results.json``    -- per-case ref vs got, rel_err, thresholds, verdict,
                         state hash (SHA-256 of the final distribution)
* ``sensitivity.json``-- Poiseuille at two resolutions (H=16, H=32): the
                         error must not grow under refinement
* ``kpi.csv``         -- flat table (case, metric, ref, got, rel_err,
                         threshold, passed) for zero-hand-copy reporting
* ``provenance.json`` -- git sha, timestamp, versions, sha256 of results.json
* ``figures/*.png``   -- measured vs reference curves (matplotlib)

Exit code is 0 iff every executed case passes; a diverged (non-finite) run is
a hard failure, never a pass (fail-closed semantics, see
``tensorlbm.verification.xval.registry``).

Usage
-----
    PYTHONPATH=src python3 benchmarks/cross_validation/xval_machine_assertion_gate/run_xval.py \
        --cases fast --out xval/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/artifacts

``--cases fast`` (default) runs the five non-diverging cases (~2.5 min
single-threaded).  ``--cases all`` additionally runs the Ghia (1982)
lid-driven cavity n=65 case, which is a *known diverging defect* of the
shipped CavitySolver (documented in README.md and pinned by the strict-xfail
test ``tests/test_xval_assert_gate.py::test_lid_cavity_re100_state_stays_finite``);
in ``all`` mode the gate therefore exits 1 until that solver is repaired.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

# fast = every registered case except the known-diverging cavity n=65
FAST_CASES = [
    "poiseuille_2d_H16",
    "womersley_alpha5",
    "two_component_sc_layered_poiseuille",
    "poiseuille_2d_H16_bitwise",
    "lid_cavity_re100_n33_bitwise",
]
ALL_CASES = FAST_CASES + ["lid_cavity_re100_n65"]

POISEUILLE_STEPS = 5000


def _git_info() -> Dict[str, str]:
    def _run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=15
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "git_sha": _run("git", "rev-parse", "HEAD"),
        "git_branch": _run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_run("git", "status", "--porcelain")),
    }


def run_poiseuille_arm(H: int, steps: int = POISEUILLE_STEPS) -> Dict[str, Any]:
    """Plane Poiseuille arm at resolution H (sensitivity study).

    Same code path as the registered case ``poiseuille_2d_H16``
    (D2Q9 channel, Guo forcing, no-slip bounce-back), parameterised in H.
    Analytical solution u(y) = g/(2 nu) y (H-y).
    """
    from tensorlbm.ice_hydro.lbm_channel import (
        CX,
        ChannelConfig,
        D2Q9Channel,
    )

    G = 1.0e-5
    TAU = 0.8
    ny = H + 4
    cfg = ChannelConfig(
        nx=4,
        ny=ny,
        tau=TAU,
        force=G,
        steps=0,
        skip=1,
        cover_amplitude=0.0,
        cover_depth=float(ny - 3),
        bc="no_slip",
        forcing="guo",
    )
    ch = D2Q9Channel(cfg)
    rows = np.where(ch.fluid[0, :])[0]
    n_fluid = rows.size
    nu = (TAU - 0.5) / 3.0
    y = rows - 0.5
    u_ana = G / (2.0 * nu) * y * (n_fluid - y)
    u0 = np.zeros(ny)
    u0[rows] = u_ana
    ch.init_equilibrium(u0)

    acc = np.zeros(n_fluid)
    rho_acc = 0.0
    n_win = max(steps // 4, 1)
    n_acc = 0
    for step in range(1, steps + 1):
        ch.f = ch._stream_from(ch._collide(ch.f))
        if step > steps - n_win:
            rho = ch.f.sum(axis=0)
            ux = (ch.f * CX[:, None, None]).sum(axis=0) / rho
            acc += ux[0, rows]
            rho_acc += float(rho[ch.fluid].mean())
            n_acc += 1

    u = acc / n_acc
    eps_inf = float(np.max(np.abs(u - u_ana)) / u_ana.max())
    eps_L2 = float(np.linalg.norm(u - u_ana) / np.linalg.norm(u_ana))
    mass_drift = abs(float(rho_acc / n_acc - 1.0))
    return {
        "H": H,
        "steps": steps,
        "nu": nu,
        "force": G,
        "y": y.tolist(),
        "u_num": u.tolist(),
        "u_ana": u_ana.tolist(),
        "eps_inf": eps_inf,
        "eps_L2": eps_L2,
        "mass_drift": mass_drift,
        "finite": bool(np.isfinite(u).all()),
    }


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_figures(results: List[Dict[str, Any]], sens: Dict[str, Any], fig_dir: str) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    written = []

    # 1) Poiseuille H16: measured vs analytical profile
    for r in results:
        if r["case"] == "poiseuille_2d_H16":
            arr = r["arrays"]
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
            ax.plot(arr["u_analytical"], arr["y"], "k-", lw=2, label="analytical u(y)")
            ax.plot(arr["u_profile"], arr["y"], "ro", ms=4, label="LBM (H=16)")
            ax.set_xlabel("u / (g H / 2 nu)")
            ax.set_ylabel("y (cells)")
            ax.set_title(
                "Poiseuille H=16: eps_inf={:.3f}%  eps_L2={:.3f}%".format(
                    r["metrics"]["eps_inf"] * 100, r["metrics"]["eps_L2"] * 100
                )
            )
            ax.invert_yaxis()
            ax.legend()
            ax.grid(alpha=0.3)
            p = os.path.join(fig_dir, "poiseuille_profile_H16.png")
            fig.tight_layout()
            fig.savefig(p)
            plt.close(fig)
            written.append(p)
            break

    # 2) Womersley alpha=5: centreline waveform, phase-averaged vs analytic
    for r in results:
        if r["case"] == "womersley_alpha5":
            arr = r["arrays"]
            if "centerline_phase_averaged" in arr:
                fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
                ax.plot(
                    arr["phase_centers"],
                    arr["centerline_ana_waveform"],
                    "k-",
                    lw=2,
                    label="Womersley (1955) analytic",
                )
                ax.plot(
                    arr["phase_centers"],
                    arr["centerline_phase_averaged"],
                    "r.",
                    ms=5,
                    label="LBM phase-averaged (H=59)",
                )
                ax.set_xlabel(r"phase $\phi$ (rad)")
                ax.set_ylabel("centreline u")
                ax.set_title(
                    "Womersley alpha=5: amp err={:.4f}%  phase err={:.4f}%".format(
                        r["metrics"]["amplitude_rel_pct"] * 100,
                        r["metrics"]["phase_rel_pct"] * 100,
                    )
                )
                ax.legend()
                ax.grid(alpha=0.3)
                p = os.path.join(fig_dir, "womersley_centerline_alpha5.png")
                fig.tight_layout()
                fig.savefig(p)
                plt.close(fig)
                written.append(p)
            break

    # 3) Sensitivity: Poiseuille H16 vs H32
    if not sens.get("skipped"):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
        for arm in ("H16", "H32"):
            d = sens[arm]
            ax.plot(d["y"], d["u_num"], "o-", ms=3, label=f"LBM H={d['H']}")
        d16 = sens["H16"]
        ax.plot(d16["y"], d16["u_ana"], "k-", lw=2, label="analytical")
        ax.set_xlabel("y (cells)")
        ax.set_ylabel("u")
        ax.set_title(
            "Poiseuille refinement: eps_inf H16={:.3f}% -> H32={:.3f}%".format(
                sens["H16"]["eps_inf"] * 100, sens["H32"]["eps_inf"] * 100
            )
        )
        ax.invert_yaxis()
        ax.legend()
        ax.grid(alpha=0.3)
        p = os.path.join(fig_dir, "poiseuille_refinement_H16_H32.png")
        fig.tight_layout()
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--cases",
        choices=["fast", "all"],
        default="fast",
        help="fast = 5 non-diverging cases (default); all = + Ghia cavity n=65 "
        "(known-diverging, gate exits 1 until the solver is repaired)",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "xval/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS", "artifacts"),
        help="artifact output directory",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=1,
        help="torch threads (1 = deterministic serial, recommended)",
    )
    ap.add_argument("--only", default="", help="comma-separated case subset (quick local test)")
    ap.add_argument(
        "--no-sensitivity", action="store_true", help="skip the Poiseuille H16/H32 sensitivity arm"
    )
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(args.threads)

    from tensorlbm.verification.xval.cases import register_default_cases
    from tensorlbm.verification.xval.registry import XValRegistry

    reg = XValRegistry()
    register_default_cases(reg)
    names = ALL_CASES if args.cases == "all" else FAST_CASES
    if args.only:
        wanted = [c.strip() for c in args.only.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in reg.list_cases()]
        if unknown:
            raise SystemExit(f"unknown case(s): {unknown}; registered: {reg.list_cases()}")
        names = [c for c in names if c in wanted]

    t_start = time.time()
    results: List[Dict[str, Any]] = []
    for name in names:
        case = reg.get(name)
        t0 = time.time()
        res = reg.run_case(name, compute_hash=True)
        elapsed = time.time() - t0
        # raw arrays for figures (retained by the registry, no re-run)
        arrays: Dict[str, Any] = {
            k: (np.asarray(v, dtype=float) if isinstance(v, (list, np.ndarray)) else v)
            for k, v in res.arrays.items()
        }
        if name == "poiseuille_2d_H16":
            ref = case.reference_fn()
            arrays["u_analytical"] = np.asarray(ref["arrays"]["u_profile"], dtype=float)
            arrays["y"] = np.arange(2, 2 + case.params["H"]).tolist()
        results.append(
            {
                "case": name,
                "category": case.category,
                "external_anchor": case.external_anchor,
                "params": case.params,
                "passed": bool(res.passed),
                "metrics": {k: float(v) for k, v in res.metrics.items()},
                "thresholds": dict(case.thresholds),
                "details": res.details,
                "state_hash": res.state_hash,
                "elapsed_s": round(elapsed, 2),
                "arrays": arrays,
            }
        )
        print(
            f"[{'PASS' if res.passed else 'FAIL'}] {name}: "
            + " ".join(f"{k}={v:.6g}" for k, v in res.metrics.items())
            + f"  ({elapsed:.1f}s)",
            flush=True,
        )

    # sensitivity arm: Poiseuille at two resolutions (report section 5)
    if args.no_sensitivity:
        sens = {"skipped": True}
    else:
        print("sensitivity: poiseuille H=16 ...", flush=True)
        sens_h16 = run_poiseuille_arm(16)
        print("sensitivity: poiseuille H=32 ...", flush=True)
        sens_h32 = run_poiseuille_arm(32)
        sens = {
            "H16": sens_h16,
            "H32": sens_h32,
            "eps_inf_not_worse": bool(sens_h32["eps_inf"] <= sens_h16["eps_inf"]),
            "eps_L2_not_worse": bool(sens_h32["eps_L2"] <= sens_h16["eps_L2"]),
        }
        print(
            f"sensitivity: eps_inf {sens_h16['eps_inf']:.6g} -> "
            f"{sens_h32['eps_inf']:.6g} (not worse: {sens['eps_inf_not_worse']})",
            flush=True,
        )

    # ------------------------------------------------------------------ write
    out = os.path.abspath(args.out)
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    results_json = os.path.join(out, "results.json")
    with open(results_json, "w") as fh:
        json.dump(
            {
                "anchor": "XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS",
                "cases_mode": args.cases,
                "owner_standard": 0.15,
                "all_passed": all(r["passed"] for r in results),
                # raw arrays are figure inputs only; keep the JSON scalar-clean
                "results": [{k: v for k, v in r.items() if k != "arrays"} for r in results],
            },
            fh,
            indent=2,
            default=float,
        )

    with open(os.path.join(out, "sensitivity.json"), "w") as fh:
        json.dump(sens, fh, indent=2, default=float)

    kpi_csv = os.path.join(out, "kpi.csv")
    with open(kpi_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "category", "metric", "ref", "got", "rel_err", "threshold", "passed"])
        for r in results:
            for k, v in r["metrics"].items():
                d = r["details"].get(k, {})
                w.writerow(
                    [
                        r["case"],
                        r["category"],
                        k,
                        d.get("ref", ""),
                        d.get("new", ""),
                        f"{v:.8g}",
                        r["thresholds"].get(k, ""),
                        int(r["passed"]),
                    ]
                )

    figs = _make_figures(results, sens, fig_dir)

    prov = {
        "anchor": "XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_info(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "threads": args.threads,
        "cases_mode": args.cases,
        "cases": names,
        "elapsed_s": round(time.time() - t_start, 1),
        "results_sha256": _sha256_file(results_json),
        "kpi_sha256": _sha256_file(kpi_csv),
        "figures": [os.path.relpath(p, out) for p in figs],
        "repro_cmd": (
            "PYTHONPATH=src python3 "
            "benchmarks/cross_validation/xval_machine_assertion_gate/run_xval.py --cases fast "
            f"--out {os.path.relpath(out, REPO_ROOT)}"
        ),
    }
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=2)

    n_pass = sum(1 for r in results if r["passed"])
    print("-" * 72)
    print(f"gate: {n_pass}/{len(results)} passed  (mode={args.cases}, total {prov['elapsed_s']} s)")
    print(f"artifacts: {out}")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

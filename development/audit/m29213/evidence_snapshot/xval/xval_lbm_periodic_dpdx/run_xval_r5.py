"""Round-5 XVAL driver: **oscillating pressure gradient (Womersley)** verification
of the periodic-x channel driven by a constant/oscillating dp/dx
(``joconnor22/LIFE`` tag ``single-phase-periodic-x-plus-constant-dpdx-driving``).

Run (cluster):  python xval/xval_lbm_periodic_dpdx/run_xval_r5.py --workers 8
Quick (laptop): python xval/xval_lbm_periodic_dpdx/run_xval_r5.py --quick
Writes:         xval/xval_lbm_periodic_dpdx/out/xval_life_periodic_dpdx_r5.json

Why a fifth round
-----------------
Rounds 1-3 verified the **steady** field, round 4 the **impulsive-start**
history.  Neither can see a frequency-dependent defect in the driving: a
steady solution is insensitive to *when* the force is injected, and a
single-exponential start-up only probes ``omega -> 0``.  This round drives the
same two ported closures with ``F(t) = g cos(omega t)`` and compares the
amplitude **and the phase** of the centreline response with the exact
Womersley solution of the same channel, over

* ``H in {16, 32, 64}`` x ``Wo = H sqrt(omega/nu) in {5, 10, 20}`` (both arms),
* a Womersley sweep at ``H = 32`` extending to ``Wo in {2, 40}`` -- ``Wo = 40``
  puts the Stokes layer ``delta = H sqrt(2)/Wo = 1.13`` *inside* one lattice
  spacing, i.e. deliberately outside the resolved range, to show how the error
  degrades rather than to claim accuracy there.

Quantities measured on the **last full period** (start-up transient decayed by
``>= 6`` e-folding times of the slowest Fourier mode, ``H^2/(nu pi^2)``):

``rel_l2``        L2 error of the whole wall-normal profile, normalised by the
                  exact profile norm over the same window;
``amp_ratio``     fitted harmonic amplitude / exact fitted amplitude;
``phase_err_deg`` fitted phase difference (positive = solver *leads*);
``phase_err_steps`` the same phase error expressed as a time lag in lattice
                  steps (``dphi/omega``) -- the O(dt) time-convention content;
``mean_err``      window-averaged velocity / amplitude (spurious steady flow);
``mass_drift``    relative lattice-mass change from step 0 to ``t_end``.

All numbers land in the JSON artifact; the report and the platform payload are
generated from it (``make_r5_report.py``), never hand-typed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.periodic_channel_dpdx import (  # noqa: E402
    DpdxChannel,
    FORCE_GUO_HALF_FROZEN,
    FORCE_SPLIT_GUO,
    WALL_HALFWAY_BB,
    WALL_REGULARISED,
    fit_harmonic,
    observed_order,
    womersley_transient,
)

TAU = 0.5375
NU = (TAU - 0.5) / 3.0
U_TARGET = 0.01

# Predeclared gates (fixed before the runs, see the report's section 6).
GATE_REL_L2 = 0.03         # < 3 % on the profile over the measurement window
GATE_AMP = 0.03            # amplitude within 3 %
GATE_PHASE_DEG = 3.0       # phase within 3 deg
GATE_MEAN = 1.0e-3         # spurious mean flow < 0.1 % of the amplitude
GATE_MASS = 1.0e-9         # relative mass drift
RESOLVED_CELLS = 3.0       # Stokes layer delta/dy above which a row is called resolved

ARMS = {
    "PORT-REG": {"wall": WALL_REGULARISED, "scheme": FORCE_GUO_HALF_FROZEN},
    "PORT-BB": {"wall": WALL_HALFWAY_BB, "scheme": FORCE_SPLIT_GUO},
}

# (H, Wo) matrix.  H is the *wall distance* of the closure, so ny is H+1 for the
# node-based regularised wall and H+2 for halfway bounce-back.
MATRIX = [(16.0, 5.0), (16.0, 10.0), (16.0, 20.0),
          (32.0, 5.0), (32.0, 10.0), (32.0, 20.0),
          (64.0, 5.0), (64.0, 10.0), (64.0, 20.0)]
SWEEP_H = 32.0
SWEEP_WO = [2.0, 5.0, 10.0, 20.0, 40.0]


def ny_for(h: float, wall: str) -> int:
    return int(round(h)) + 1 if wall == WALL_REGULARISED else int(round(h)) + 2


def h_of(ny: int, wall: str) -> float:
    return float(ny - 1) if wall == WALL_REGULARISED else float(ny - 2)


def case(h: float, wo: float, arm: str, *, keep_history: bool = False) -> dict:
    """One (H, Wo, arm) run: oscillating drive from rest, Womersley comparison."""
    wall = ARMS[arm]["wall"]
    scheme = ARMS[arm]["scheme"]
    ny = ny_for(h, wall)
    hh = h_of(ny, wall)
    omega = NU * (wo / hh) ** 2
    g = 8.0 * NU * U_TARGET / hh ** 2
    tau_d = hh * hh / (NU * np.pi ** 2)          # slowest Fourier mode e-folding
    per = 2.0 * np.pi / omega
    t_end = int(np.ceil(max(3.0 * per, per + 6.0 * tau_d)))
    w0 = t_end - int(round(per))
    stride = max(1, int(round(per)) // 96)

    ch = DpdxChannel(nx=2, ny=ny, tau=TAU,
                     force=lambda n: g * np.cos(omega * n),
                     wall=wall, force_scheme=scheme)
    mass0 = ch.mass()
    ts, uc, prof = [], [], []
    for _ in range(t_end):
        ch.step()
        if ch.steps > w0 and (ch.steps % stride == 0 or ch.steps == t_end):
            ts.append(float(ch.steps))
            uc.append(float(ch.profile().mean()))
            prof.append(ch.profile())
    ts_a = np.array(ts)
    uc_a = np.array(uc)
    prof_a = np.array(prof)

    ex_t = ts_a
    ex_prof = np.array([womersley_transient(ny, NU, g, omega, float(t))[1] for t in ex_t])
    ex_uc = ex_prof.mean(axis=1)
    sim_fit = fit_harmonic(ts_a, uc_a, omega)
    ex_fit = fit_harmonic(ex_t, ex_uc, omega)
    rel_l2 = float(np.linalg.norm(prof_a - ex_prof) / np.linalg.norm(ex_prof))
    amp = ex_fit["amplitude"]
    dphi = sim_fit["phase"] - ex_fit["phase"]
    out = {
        "arm": arm, "wall": wall, "force_scheme": scheme,
        "H": hh, "Wo": wo, "ny": ny, "omega": omega, "g": g,
        "period_steps": per, "decay_steps": tau_d, "steps": t_end,
        "window": [float(w0), float(t_end)], "n_samples": int(ts_a.size),
        "amp_ratio": float(sim_fit["amplitude"] / amp),
        "phase_err_deg": float(np.degrees(dphi)),
        "phase_err_steps": float(dphi / omega),
        "rel_l2": rel_l2,
        "mean_err": float((sim_fit["mean"] - ex_fit["mean"]) / amp),
        "harm_resid": float(sim_fit["rms_resid"] / amp),
        "umax_amp": float(amp),
        "delta_over_dy": float(np.sqrt(2.0 * NU / omega)),   # Stokes layer in cells
        "mass_drift": float((ch.mass() - mass0) / mass0),
    }
    if keep_history:
        out["history"] = {
            "t": ts_a.tolist(), "uc_sim": uc_a.tolist(), "uc_exact": ex_uc.tolist(),
        }
        prof_snaps = []
        for ph in np.linspace(0.0, 2.0 * np.pi, 5)[:-1]:
            t = min(max(w0 + ph / omega, w0), t_end)
            idx = int(np.argmin(np.abs(ts_a - t)))
            prof_snaps.append({
                "t": float(ts_a[idx]),
                "y": np.arange(1, ny - 1, dtype=float).tolist(),
                "sim": prof_a[idx].tolist(),
                "exact": womersley_transient(ny, NU, g, omega, float(ts_a[idx]))[1].tolist(),
            })
        out["profiles"] = prof_snaps
    return out


def shift_scan(h: float, wo: float, arm: str, *, span: float = 3.0, step: float = 0.05) -> dict:
    """Best-fit continuum-time offset: ``u_sim(t) ~ u_exact(t + delta)``.

    The lattice reports the velocity after a whole step while the source is
    evaluated at the beginning of it, i.e. the two conventions differ by an
    ``O(dt)`` shift.  Fitting that shift is the honest way to separate it from
    a genuine phase error (round 4 did the same for the amplitude offset).
    """
    wall = ARMS[arm]["wall"]
    scheme = ARMS[arm]["scheme"]
    ny = ny_for(h, wall)
    hh = h_of(ny, wall)
    omega = NU * (wo / hh) ** 2
    g = 8.0 * NU * U_TARGET / hh ** 2
    per = 2.0 * np.pi / omega
    tau_d = hh * hh / (NU * np.pi ** 2)
    t_end = int(np.ceil(max(3.0 * per, per + 6.0 * tau_d)))
    w0 = t_end - int(round(per))
    stride = max(1, int(round(per)) // 64)
    ch = DpdxChannel(nx=2, ny=ny, tau=TAU, force=lambda n: g * np.cos(omega * n),
                     wall=wall, force_scheme=scheme)
    ts, uc = [], []
    for _ in range(t_end):
        ch.step()
        if ch.steps > w0 and ch.steps % stride == 0:
            ts.append(float(ch.steps))
            uc.append(float(ch.profile().mean()))
    ts_a = np.array(ts)
    uc_a = np.array(uc)
    best = None
    for delta in np.arange(-span, span + 0.5 * step, step):
        ex = np.array([womersley_transient(ny, NU, g, omega, float(t + delta))[1].mean()
                       for t in ts_a])
        err = float(np.linalg.norm(uc_a - ex) / np.linalg.norm(ex))
        if best is None or err < best["err"]:
            best = {"delta_steps": float(delta), "err": err}
    return {"arm": arm, "H": hh, "Wo": wo, "best": best}


def observed_orders(rows: list[dict]) -> list[dict]:
    """Order in H at fixed Wo for ``rel_l2``, ``amp`` and ``phase`` errors."""
    out = []
    for wo in sorted({r["Wo"] for r in rows}):
        for arm in ARMS:
            sel = sorted((r for r in rows if r["Wo"] == wo and r["arm"] == arm),
                         key=lambda r: r["H"])
            for a, b in zip(sel, sel[1:]):
                if abs(b["H"] / a["H"] - 2.0) > 1e-9:
                    continue                        # only H-doubling pairs
                out.append({
                    "arm": arm, "Wo": wo,
                    "H_pair": [a["H"], b["H"]],
                    "p_rel_l2": observed_order(a["rel_l2"], b["rel_l2"], a["H"], b["H"]),
                    "p_amp": observed_order(abs(a["amp_ratio"] - 1.0),
                                            abs(b["amp_ratio"] - 1.0), a["H"], b["H"]),
                    "p_phase": observed_order(abs(a["phase_err_deg"]),
                                              abs(b["phase_err_deg"]), a["H"], b["H"]),
                })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trim", action="store_true",
                    help="local short-run matrix (drops H=64 and Wo=5; <10 min, <8 cores)")
    args = ap.parse_args()
    t0 = time.time()
    if args.quick:
        matrix = [(16.0, 5.0), (16.0, 10.0), (16.0, 20.0)]
    elif args.trim:
        matrix = [(16.0, 10.0), (16.0, 20.0), (32.0, 10.0), (32.0, 20.0)]
    else:
        matrix = MATRIX
    sweep = [] if (args.quick or args.trim) else SWEEP_WO
    if args.trim:
        sweep = [40.0]
    keep = {(32.0, 10.0)} if not args.quick else {(16.0, 10.0)}

    cases = [(h, wo, arm) for (h, wo) in matrix for arm in ARMS]
    cases += [(SWEEP_H, wo, arm) for wo in sweep
              if (SWEEP_H, wo) not in matrix for arm in ARMS]

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(case, h, wo, arm, keep_history=((h, wo) in keep)): (h, wo, arm)
                for (h, wo, arm) in cases}
        rows = []
        for f, key in futs.items():
            rows.append(f.result())
    rows.sort(key=lambda r: (r["Wo"], r["H"], r["arm"]))
    shift_rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 4)) as ex:
        futs = [ex.submit(shift_scan, 32.0, 10.0, arm) for arm in ARMS]
        shift_rows = [f.result() for f in futs]

    worst = max(rows, key=lambda r: r["rel_l2"])
    worst_amp = max(rows, key=lambda r: abs(r["amp_ratio"] - 1.0))
    worst_ph = max(rows, key=lambda r: abs(r["phase_err_deg"]))
    worst_mean = max(rows, key=lambda r: abs(r["mean_err"]))
    mass_worst = max(abs(r["mass_drift"]) for r in rows)
    resolved = [r for r in rows if r["delta_over_dy"] >= RESOLVED_CELLS]
    verdict = {
        "worst_rel_l2": worst["rel_l2"],
        "worst_rel_l2_row": {k: worst[k] for k in ("arm", "H", "Wo")},
        "worst_amp_ratio_error": abs(worst_amp["amp_ratio"] - 1.0),
        "worst_amp_row": {k: worst_amp[k] for k in ("arm", "H", "Wo")},
        "worst_phase_err_deg": abs(worst_ph["phase_err_deg"]),
        "worst_phase_row": {k: worst_ph[k] for k in ("arm", "H", "Wo")},
        "worst_mean_err": abs(worst_mean["mean_err"]),
        "worst_mass_drift": mass_worst,
        "gate_rel_l2_pass": bool(worst["rel_l2"] < GATE_REL_L2),
        "gate_amp_pass": bool(abs(worst_amp["amp_ratio"] - 1.0) < GATE_AMP),
        "gate_phase_pass": bool(abs(worst_ph["phase_err_deg"]) < GATE_PHASE_DEG),
        "gate_mean_pass": bool(abs(worst_mean["mean_err"]) < GATE_MEAN),
        "gate_mass_pass": bool(mass_worst < GATE_MASS),
        "worst_rel_l2_resolved_only": max((r["rel_l2"] for r in resolved), default=float("nan")),
        "worst_phase_resolved_only": max((abs(r["phase_err_deg"]) for r in resolved),
                                         default=float("nan")),
        "gates": {"rel_l2": GATE_REL_L2, "amp": GATE_AMP, "phase_deg": GATE_PHASE_DEG,
                  "mean": GATE_MEAN, "mass": GATE_MASS,
                  "resolved_cells": RESOLVED_CELLS},
    }
    try:
        import subprocess
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
    except Exception:                                   # pragma: no cover
        commit = "unknown"
    rep = {
        "round": 5,
        "anchor": "XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP",
        "oss": "joconnor22/LIFE @ single-phase-periodic-x-plus-constant-dpdx-driving",
        "generated_by": "xval/xval_lbm_periodic_dpdx/run_xval_r5.py",
        "env": {
            "wall_seconds": time.time() - t0,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "git_commit": commit,
            "workers": args.workers,
            "quick": args.quick,
        },
        "lattice_units": {"tau": TAU, "nu": NU, "u_max_target": U_TARGET,
                          "gates": verdict["gates"]},
        "arms": {k: {"wall": v["wall"], "force_scheme": v["scheme"]}
                 for k, v in ARMS.items()},
        "rows": rows,
        "orders": observed_orders(rows),
        "time_shift": shift_rows,
        "verdict": verdict,
    }
    out = ROOT / "xval" / "xval_lbm_periodic_dpdx" / "out"
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("xval_life_periodic_dpdx_r5" + ("_quick" if args.quick else "") + ".json")
    path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(verdict, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
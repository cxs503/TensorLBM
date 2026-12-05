#!/usr/bin/env python3
"""Board-audit independent re-derivation of m21756 (XVAL R5, Womersley dp/dx channel).

Audit m29213.  Scope: mission m21756, anchor
``XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP`` (TensorLBM).

What this script does NOT reuse from the delivery
-------------------------------------------------
The delivery measured its errors against its own closed-form Womersley
reference (``tensorlbm.periodic_channel_dpdx.womersley_transient``).  To avoid
grading the delivery with the delivery's own ruler, the auditor rebuilds the
reference from scratch with a *different* numerical method:

* complex Womersley amplitude ``U(y)``  ->  ``scipy.linalg.solve_banded``
  (tridiagonal finite differences on a uniform fine grid) + cubic-spline
  evaluation at the lattice rows -- no closed form, no ``expm1``;
* start-from-rest transient coefficients ``A_n`` -> Gauss-Legendre quadrature of
  the sine transform of ``-Re U`` (the delivery uses a hand-derived closed
  form for the same coefficients);
* harmonic fit -> the auditor's own least-squares implementation.

What is reused (necessarily)
----------------------------
* the **subject under test**: ``DpdxChannel`` (the LBM solver that the delivery
  claims to validate) -- it is the thing being graded, not the grading tool;
* the delivery's ``womersley_transient`` only as a *cross-check* of the
  auditor's reference (and as the "delivered-reference" variant needed to
  reproduce the delivered numbers bit-for-bit).

Usage
-----
    python scripts/audit_m29213_m21756.py --mode ref
    python scripts/audit_m29213_m21756.py --mode rows --cases 32:10:PORT-BB,32:10:PORT-REG
    python scripts/audit_m29213_m21756.py --mode rows --cases ... --out docs/m29213/repro_evidence_m21756.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import roots_legendre

ROOT = pathlib.Path(__file__).resolve().parents[4]
SNAP = ROOT / "development/audit/m29213/evidence_snapshot"

TAU = 0.5375
NU = (TAU - 0.5) / 3.0
U_TARGET = 0.01
N_FINE = 8001          # fine grid for the independent FD solve
N_QUAD = 1200          # Gauss-Legendre nodes for the sine-transform quadrature
N_MODES = 4001         # odd modes kept in the transient series


def load_delivery_module():
    """Import the delivered (R5) module from the evidence snapshot, not from src/."""
    path = SNAP / "src/tensorlbm/periodic_channel_dpdx.py"
    spec = importlib.util.spec_from_file_location("delivered_periodic_channel_dpdx", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. independent reference: Womersley amplitude by tridiagonal finite differences
# ---------------------------------------------------------------------------
def womersley_amplitude_fd(nu: float, g: float, omega: float, h: float,
                           y_eval: np.ndarray) -> np.ndarray:
    """Solve ``nu U'' - i omega U = -g`` on ``[0, h]``, ``U(0)=U(h)=0``.

    Independent of the delivery's closed form (no ``expm1``, no cosh identity).
    Second-order centred differences on a uniform grid of ``N_FINE`` nodes.
    """
    y = np.linspace(0.0, h, N_FINE)
    dy = y[1] - y[0]
    n = N_FINE - 2                      # interior unknowns
    lower = np.full(n, nu / dy ** 2, dtype=complex)
    diag = np.full(n, -2.0 * nu / dy ** 2 - 1j * omega, dtype=complex)
    upper = np.full(n, nu / dy ** 2, dtype=complex)
    rhs = np.full(n, -g, dtype=complex)
    ab = np.zeros((3, n), dtype=complex)
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]
    u_int = solve_banded((1, 1), ab, rhs)
    u = np.zeros(N_FINE, dtype=complex)
    u[1:-1] = u_int
    spline = CubicSpline(y, u)
    return spline(np.asarray(y_eval, dtype=float)), spline


def transient_coefficients(spline, h: float) -> np.ndarray:
    """Sine coefficients ``A_n`` of ``-Re U`` by Gauss-Legendre quadrature.

    ``-Re U(yhat) = sum_{n odd} A_n sin(n pi yhat / h)`` -> ``A_n = -(2/h) int Re U sin``.
    The delivery uses a closed-form transform; the auditor uses quadrature.
    ``yhat`` is the distance from the wall (0 at the wall, ``h`` at the far wall).
    """
    x, w = roots_legendre(N_QUAD)
    yq = 0.5 * h * (x + 1.0)
    wq = 0.5 * h * w
    uq = np.real(spline(yq))
    ns = np.arange(1, 2 * N_MODES, 2)                  # odd modes only
    k = ns * np.pi / h
    # int_0^h Re U sin(k y) dy  (Gauss-Legendre, even number of nodes)
    integ = (uq[None, :] * np.sin(k[:, None] * yq[None, :]) * wq[None, :]).sum(axis=1)
    return -(2.0 / h) * integ, ns


def exact_profile(t: float, nu: float, g: float, omega: float, h: float,
                  s_nodes: np.ndarray, u_amp: np.ndarray, a_n: np.ndarray,
                  ns: np.ndarray) -> np.ndarray:
    """Start-from-rest exact solution: steady harmonic + decaying odd modes.

    ``s_nodes`` is the wall-normalised coordinate ``yhat / h``.
    """
    u = np.real(u_amp * np.exp(1j * omega * t))
    k = ns * np.pi / h
    decay = np.exp(-nu * (k ** 2) * t)
    basis = np.sin(ns[:, None] * np.pi * s_nodes[None, :])
    u = u + basis.T @ (a_n * decay)
    return u


# ---------------------------------------------------------------------------
# 2. the auditor's own harmonic fit
# ---------------------------------------------------------------------------
def harmonic_fit(t: np.ndarray, u: np.ndarray, omega: float) -> dict:
    """Least-squares ``u = c0 + A cos(omega t) + B sin(omega t)`` (auditor's code)."""
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float)
    mat = np.stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)], axis=1)
    coef, *_ = np.linalg.lstsq(mat, u, rcond=None)
    resid = u - mat @ coef
    return {
        "mean": float(coef[0]),
        "amplitude": float(np.hypot(coef[1], coef[2])),
        "phase": float(np.arctan2(-coef[2], coef[1])),
        "rms_resid": float(np.sqrt(np.mean(resid ** 2))),
    }


# ---------------------------------------------------------------------------
# 3. one benchmark row, re-measured from scratch
# ---------------------------------------------------------------------------
ARMS = {
    "PORT-BB": {"wall": "halfway_bb", "scheme": "split_guo"},
    "PORT-REG": {"wall": "regularised", "scheme": "guo_half_frozen"},
}


def ny_for(h: float, wall: str) -> int:
    return int(round(h)) + 1 if wall == "regularised" else int(round(h)) + 2


def run_case(h: float, wo: float, arm: str, mod, *, n_samples_stride: int = 96,
             dump_profiles: bool = False) -> dict:
    """Re-measure one (H, Wo, arm) row with the auditor's own analysis code."""
    wall = ARMS[arm]["wall"]
    scheme = ARMS[arm]["scheme"]
    ny = ny_for(h, wall)
    hh = float(ny - 1) if wall == "regularised" else float(ny - 2)
    omega = NU * (wo / hh) ** 2
    g = 8.0 * NU * U_TARGET / hh ** 2
    tau_d = hh * hh / (NU * np.pi ** 2)
    per = 2.0 * np.pi / omega
    t_end = int(np.ceil(max(3.0 * per, per + 6.0 * tau_d)))
    w0 = t_end - int(round(per))
    stride = max(1, int(round(per)) // n_samples_stride)

    ch = mod.DpdxChannel(nx=2, ny=ny, tau=TAU, force=lambda n: g * np.cos(omega * n),
                         wall=wall, force_scheme=scheme)
    mass0 = ch.mass()
    ts, uc, prof = [], [], []
    for _ in range(t_end):
        ch.step()
        if ch.steps > w0 and (ch.steps % stride == 0 or ch.steps == t_end):
            ts.append(float(ch.steps))
            prof.append(ch.profile())
    ts_a = np.array(ts)
    prof_a = np.array(prof)
    uc_a = prof_a.mean(axis=1)

    y_nodes = np.arange(1, ny - 1, dtype=float)
    # -- geometry the SIMULATION actually has (per closure) ------------------
    h_sim = float(ny - 1) if wall == "regularised" else float(ny - 2)
    y_w_sim = 0.0 if wall == "regularised" else 0.5
    s_sim = (y_nodes - y_w_sim) / h_sim

    # -- reference A: the auditor's independent reference, simulation geometry
    u_amp_ind, spline_ind = womersley_amplitude_fd(NU, g, omega, h_sim, y_nodes - y_w_sim)
    a_n_ind, ns = transient_coefficients(spline_ind, h_sim)
    ex_ind = np.array([exact_profile(t, NU, g, omega, h_sim, s_sim, u_amp_ind, a_n_ind, ns)
                       for t in ts_a])

    # -- reference B: delivery reference *as delivered* (default wall) ---------
    ex_delivered = np.array([mod.womersley_transient(ny, NU, g, omega, float(t))[1]
                             for t in ts_a])

    # -- reference C: delivery reference with the *arm's own* geometry --------
    ex_module_geom = np.array([mod.womersley_transient(ny, NU, g, omega, float(t),
                                                      wall=wall)[1] for t in ts_a])

    sim_fit = harmonic_fit(ts_a, uc_a, omega)
    ex_fit = harmonic_fit(ts_a, ex_ind.mean(axis=1), omega)
    del_fit = harmonic_fit(ts_a, ex_delivered.mean(axis=1), omega)

    def metrics(ex):
        fit = harmonic_fit(ts_a, ex.mean(axis=1), omega)
        return {
            "rel_l2": float(np.linalg.norm(prof_a - ex) / np.linalg.norm(ex)),
            "amp_ratio": float(sim_fit["amplitude"] / fit["amplitude"]),
            "phase_err_deg": float(np.degrees(sim_fit["phase"] - fit["phase"])),
        }

    dump = None
    if dump_profiles:
        pick = np.linspace(0, len(ts_a) - 1, 5).astype(int)
        dump = {
            "t": ts_a[pick].tolist(),
            "y": y_nodes.tolist(),
            "s_sim": s_sim.tolist(),
            "sim": prof_a[pick].tolist(),
            "exact_auditor": ex_ind[pick].tolist(),
            "exact_delivered_ref": ex_delivered[pick].tolist(),
        }

    return {
        "arm": arm, "wall": wall, "force_scheme": scheme, "H": hh, "Wo": wo,
        "profile_dump": dump,
        "ny": ny, "omega": omega, "g": g, "steps": t_end, "window": [float(w0), float(t_end)],
        "n_samples": int(ts_a.size),
        "sim_geometry": {"h": h_sim, "y_wall": y_w_sim, "s": s_sim.tolist()},
        "delivered_reference_geometry": {
            "h": float(ny - 2) if mod.WALL_HALFWAY_BB else float(ny - 1),
            "note": "womersley_transient default wall=halfway_bb (h=ny-2, y_w=0.5) "
                    "regardless of the arm",
        },
        "auditor_reference": metrics(ex_ind),
        "delivered_reference": metrics(ex_delivered),
        "module_reference_arm_geometry": metrics(ex_module_geom),
        "reference_agreement_ind_vs_module": {
            "rel_l2_between_profiles": float(np.linalg.norm(ex_ind - ex_module_geom)
                                             / np.linalg.norm(ex_module_geom)),
            "amp_ratio": float(fit_amp(ex_ind, ts_a, omega) / fit_amp(ex_module_geom, ts_a, omega)),
        },
        "mass_drift": float((ch.mass() - mass0) / mass0),
        "sim_mean": sim_fit["mean"], "sim_amp": sim_fit["amplitude"],
        "sim_phase": sim_fit["phase"], "sim_harm_resid": sim_fit["rms_resid"],
        "exact_amp": ex_fit["amplitude"], "exact_phase": ex_fit["phase"],
        "delivered_exact_amp": del_fit["amplitude"],
        "transient_decay_at_window_start": float(np.exp(-NU * (np.pi / h_sim) ** 2 * w0)),
    }


def fit_amp(ex: np.ndarray, ts_a: np.ndarray, omega: float) -> float:
    return harmonic_fit(ts_a, ex.mean(axis=1), omega)["amplitude"]


def reference_check(mod) -> dict:
    """Audit the delivered closed-form reference against the auditor's FD solve."""
    out = []
    for h, wo in ((32.0, 10.0), (16.0, 10.0), (32.0, 20.0)):
        for wall in ("halfway_bb", "regularised"):
            ny = ny_for(h, wall)
            hh = float(ny - 1) if wall == "regularised" else float(ny - 2)
            omega = NU * (wo / hh) ** 2
            g = 8.0 * NU * U_TARGET / hh ** 2
            y_nodes = np.arange(1, ny - 1, dtype=float)
            _, u_mod, y_w, h_mod = mod.womersley_steady(ny, NU, g, omega, wall=wall)
            u_ind, _ = womersley_amplitude_fd(NU, g, omega, h_mod, y_nodes - y_w)
            denom = np.max(np.abs(u_mod))
            out.append({
                "H": hh, "Wo": wo, "wall": wall, "ny": ny,
                "max_rel_diff_vs_auditor_fd": float(np.max(np.abs(u_mod - u_ind)) / denom),
                "max_abs_diff": float(np.max(np.abs(u_mod - u_ind))),
                "amp_mod": float(denom),
            })
    return {"rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "rows"], default="rows")
    ap.add_argument("--cases", default="32:10:PORT-BB,32:10:PORT-REG")
    ap.add_argument("--out", default="")
    ap.add_argument("--dump-profiles", action="store_true")
    args = ap.parse_args()

    mod = load_delivery_module()
    payload: dict = {"audit": "m29213", "mission": "m21756",
                     "anchor": "XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP",
                     "snapshot_module_sha256_note": "see development/audit/m29213/SHA256SUMS"}

    if args.mode == "ref":
        payload["reference_check"] = reference_check(mod)
    else:
        rows = []
        for spec in args.cases.split(","):
            h_s, wo_s, arm = spec.split(":")
            row = run_case(float(h_s), float(wo_s), arm, mod,
                           dump_profiles=args.dump_profiles)
            rows.append(row)
            print(f"[{spec}] delivered-ref rel_l2={row['delivered_reference']['rel_l2']:.6f} "
                  f"auditor-ref rel_l2={row['auditor_reference']['rel_l2']:.6f} "
                  f"amp_ratio(auditor)={row['auditor_reference']['amp_ratio']:.6f} "
                  f"phase(auditor)={row['auditor_reference']['phase_err_deg']:.4f}")
        payload["rows"] = rows

    text = json.dumps(payload, indent=2, ensure_ascii=False, default=float)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
        print(f"wrote {out}")
    else:
        print(text)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""LBM-ACOUSTIC-SPEED-OF-SOUND -- driver (one-key reproducible).

A small-amplitude acoustic disturbance in a quiescent weakly-compressible D2Q9
field propagates at the lattice speed of sound c_s = 1/sqrt(3).

PRIMARY measurement (the gate): the phase velocity of a single-wavenumber
right-going plane wave at the longest wavelength (lambda = L, the k -> 0
limit), which is the *definition* of the lattice speed of sound.  The wave is
initialised on the exact acoustic eigenmode of the linearised BGK operator
(see acoustic_eigenmode_init), so the phase rate is constant in time and the
fit is n_steps-robust.

SECONDARY (known-biased, not the gate): a 2-D Gaussian pulse peak-arrival /
cross-correlation at two probes.  A finite 2-D pulse travels at the group
velocity and the 2-D Green's function has a tail, so this method cannot
resolve c_s to 1% (it reads -4.1% here; the same instrument applied to the
exact linear 2-D solution already reads +3.0%).  Retained to document the
round-1 failure mode.

A D3Q19 3-D cross-check (2-D pulse) is available via --d3q19 (also
known-biased, secondary).

Library kernels only (tensorlbm.d2q9.equilibrium / tensorlbm.solver.collide_bgk
/ stream / macroscopic); periodic domain; fp64 CPU; no artificial correction,
no sponge, no forcing.

Library kernels only (tensorlbm.d2q9.equilibrium / tensorlbm.sensor.collide_bgk
/ stream / macroscopic); periodic domain; fp64 CPU; no artificial correction,
no sponge, no forcing.

Usage:
  PYTHONPATH=src python3 benchmarks/LBM-ACOUSTIC-SPEED-OF-SOUND/run.py \
      --L 256 --tau 5.0 --amp 1e-4 --out runs/lbm_acoustic_speed_of_sound
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <repo>

from tensorlbm.acoustic_pulse_2d import travel_time_speed  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

CS = 1.0 / math.sqrt(3.0)  # lattice speed of sound, LU/step
CS2 = CS * CS


def _json_safe(obj):
    """Recursively convert numpy scalars/arrays to JSON-safe Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def run_d2q9_pulse(
    L: int,
    tau: float,
    amp: float,
    sigma: float,
    r1: float,
    r2: float,
    n_steps: int,
    sample_every: int = 1,
    dtype: torch.dtype = torch.float64,
    threads: int = 4,
) -> dict:
    """D2Q9/BGK Gaussian acoustic pulse through the public library kernels.

    Periodic LxL domain, pulse centred at (L/2, L/2), two point probes on the
    +x axis at radii r1 and r2.  Returns the probe pressure series
    ``p = c_s^2 (rho - 1)`` sampled every ``sample_every`` steps.
    """
    if threads:
        torch.set_num_threads(int(threads))
    device = torch.device("cpu")
    centre = (L / 2.0, L / 2.0)
    y, x = torch.meshgrid(
        torch.arange(L, dtype=dtype, device=device),
        torch.arange(L, dtype=dtype, device=device),
        indexing="ij",
    )
    r2g = (x - centre[0]) ** 2 + (y - centre[1]) ** 2
    rho = 1.0 + amp * torch.exp(-r2g / (2.0 * sigma**2))
    zeros = torch.zeros_like(rho)
    f = equilibrium(rho, zeros, zeros, device=device)

    px1, py1 = int(round(centre[0] + r1)), int(round(centre[1]))
    px2, py2 = int(round(centre[0] + r2)), int(round(centre[1]))

    times = [0]
    s1 = [float((rho[py1, px1] - 1.0) * CS2)]
    s2 = [float((rho[py2, px2] - 1.0) * CS2)]

    t0 = time.time()
    for step in range(1, n_steps + 1):
        f = stream(collide_bgk(f, tau))
        if step % sample_every == 0 or step == n_steps:
            rho_s, _, _ = macroscopic(f)
            times.append(step)
            s1.append(float((rho_s[py1, px1] - 1.0) * CS2))
            s2.append(float((rho_s[py2, px2] - 1.0) * CS2))
    wall = time.time() - t0

    rho_f, ux_f, uy_f = macroscopic(f)
    return {
        "times": np.asarray(times, dtype=np.float64),
        "s1": np.asarray(s1, dtype=np.float64),
        "s2": np.asarray(s2, dtype=np.float64),
        "r1": float(r1),
        "r2": float(r2),
        "delta_x": float(r2 - r1),
        "L": L,
        "tau": tau,
        "sigma": sigma,
        "amp": amp,
        "n_steps": n_steps,
        "wall_s": wall,
        "max_speed": float(np.max(np.hypot(ux_f.numpy(), uy_f.numpy()))),
        "finite": bool(torch.isfinite(rho_f).all()),
    }


def run_d3q19_pulse(
    L: int,
    tau: float,
    amp: float,
    sigma: float,
    r1: float,
    r2: float,
    n_steps: int,
    sample_every: int = 1,
    dtype: torch.dtype = torch.float64,
    threads: int = 4,
) -> dict:
    """D3Q19/BGK Gaussian acoustic pulse (3-D) through the public kernels.

    Periodic LxLxL domain, pulse centred at (L/2, L/2, L/2), two point probes
    on the +x axis at radii r1 and r2.
    """
    from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
    from tensorlbm.solver3d import collide_bgk3d, stream3d

    if threads:
        torch.set_num_threads(int(threads))
    device = torch.device("cpu")
    centre = (L / 2.0, L / 2.0, L / 2.0)
    z, y, x = torch.meshgrid(
        torch.arange(L, dtype=dtype, device=device),
        torch.arange(L, dtype=dtype, device=device),
        torch.arange(L, dtype=dtype, device=device),
        indexing="ij",
    )
    r2g = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2
    rho = 1.0 + amp * torch.exp(-r2g / (2.0 * sigma**2))
    zeros = torch.zeros_like(rho)
    f = equilibrium3d(rho, zeros, zeros, zeros, device=device)

    px1, py1, pz1 = int(round(centre[0] + r1)), int(round(centre[1])), int(round(centre[2]))
    px2, py2, pz2 = int(round(centre[0] + r2)), int(round(centre[1])), int(round(centre[2]))

    times = [0]
    s1 = [float((rho[pz1, py1, px1] - 1.0) * CS2)]
    s2 = [float((rho[pz2, py2, px2] - 1.0) * CS2)]

    t0 = time.time()
    for step in range(1, n_steps + 1):
        f = stream3d(collide_bgk3d(f, tau))
        if step % sample_every == 0 or step == n_steps:
            rho_s, _, _, _ = macroscopic3d(f)
            times.append(step)
            s1.append(float((rho_s[pz1, py1, px1] - 1.0) * CS2))
            s2.append(float((rho_s[pz2, py2, px2] - 1.0) * CS2))
    wall = time.time() - t0

    rho_f, ux_f, uy_f, uz_f = macroscopic3d(f)
    return {
        "times": np.asarray(times, dtype=np.float64),
        "s1": np.asarray(s1, dtype=np.float64),
        "s2": np.asarray(s2, dtype=np.float64),
        "r1": float(r1),
        "r2": float(r2),
        "delta_x": float(r2 - r1),
        "L": L,
        "tau": tau,
        "sigma": sigma,
        "amp": amp,
        "n_steps": n_steps,
        "wall_s": wall,
        "max_speed": float(np.max(np.hypot(ux_f.numpy(), uy_f.numpy(), uz_f.numpy()))),
        "finite": bool(torch.isfinite(rho_f).all()),
    }


def measure_speed(sim: dict) -> dict:
    """c_s from cross-correlation (primary) and peak-arrival (secondary)."""
    times = sim["times"]
    s1, s2 = sim["s1"], sim["s2"]
    r1, r2 = sim["r1"], sim["r2"]
    delta_x = sim["delta_x"]

    # Primary: cross-correlation peak lag (reuses the tested travel_time_speed
    # instrument from tensorlmb.acoustic_pulse_2d).
    series = np.stack([s1, s2], axis=1)
    cc = travel_time_speed(times, series, np.asarray([r1, r2], dtype=np.float64))
    c_cc = cc["c_meas"]
    lag = cc["pairs"][0]["lag_samples"] if cc["pairs"] else float("nan")
    dt_cc = cc["pairs"][0]["dt"] if cc["pairs"] else float("nan")

    # Secondary: direct peak-arrival time difference (max |p| at each probe).
    i1 = int(np.argmax(np.abs(s1)))
    i2 = int(np.argmax(np.abs(s2)))
    t_peak1 = float(times[i1])
    t_peak2 = float(times[i2])
    c_peak = delta_x / (t_peak2 - t_peak1) if t_peak2 > t_peak1 else float("nan")

    return {
        "c_cc": float(c_cc),
        "lag_samples": float(lag),
        "dt_cc": float(dt_cc),
        "t_peak1": t_peak1,
        "t_peak2": t_peak2,
        "c_peak": float(c_peak),
        "err_cc_pct": 100.0 * (c_cc - CS) / CS,
        "err_peak_pct": 100.0 * (c_peak - CS) / CS,
    }


def acoustic_eigenmode_init(
    L: int,
    k: float,
    tau: float,
    amp: float,
    axis: int = 0,
) -> tuple[torch.Tensor, float, float]:
    """Exact right-going acoustic eigenmode of the linearised D2Q9 BGK operator.

    Returns ``(f, omega_r, omega_i)`` where ``f`` is the 3-D distribution
    ``(9, L, L)`` (uniform along the transverse axis) initialised on the
    *exact* eigenmode, normalised so that ``rho = 1 + amp cos(k x)``.

    Why not ``equilibrium(rho, ux)``?  The equilibrium manifold carries no
    non-equilibrium part, but the acoustic eigenmode does (``max|f_eq - f_mode|
    ~ amp``).  Starting on ``f_eq`` therefore injects a ~3% left-going / heat
    component that beats against the right-going mode (beat period ~ 2pi/2omega
    ~ 224 steps at lambda=256), making any FFT-phase fit over a shorter window
    n_steps-dependent (measured -3.7% .. +4.8%).  Starting on the exact
    eigenmode removes the beat: the measured phase velocity then equals the
    exact dispersion relation to machine precision.

    The linearised operator (independent of the LBM streaming/collision code
    path) is  A[i,j] = exp(-i k.e_i) [ (1-1/tau) delta_ij + (1/tau) w_i (1+3 e_i.e_j) ],
    with eigenvalue lambda = exp(-i omega).
    """
    import numpy as _np

    # D2Q9 in the SAME direction order as tensorlbm.d2q9.C
    E = _np.array(
        [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]], float
    )
    W = _np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
    EIJ = E @ E.T
    kvec = _np.zeros(2)
    kvec[axis] = k
    phase = _np.exp(-1j * (E @ kvec))
    A = _np.zeros((9, 9), dtype=complex)
    for i in range(9):
        A[i, i] = phase[i] * (1 - 1 / tau)
        A[i, :] += phase[i] * (1 / tau) * W[i] * (1.0 + 3.0 * EIJ[i, :])
    vals, vecs = _np.linalg.eig(A)
    oms = [1j * _np.log(v) for v in vals]
    # right-going acoustic mode: real omega closest to +c_s k, weakly damped
    idx = min(range(9), key=lambda j: abs(oms[j].real - CS * k) if abs(oms[j].imag) < 0.05 else 1e9)
    v = vecs[:, idx]
    v = v * (amp / v.sum())  # -> sum_i v_i = amp (real): rho = 1 + amp cos(k x)
    x = _np.arange(L, dtype=float)
    f = _np.zeros((9, L, L), dtype=float)
    for i in range(9):
        f[i] = W[i] + _np.real(v[i] * _np.exp(1j * k * x))[None, :]
    return torch.tensor(f, dtype=torch.float64), float(oms[idx].real), float(oms[idx].imag)


def phase_velocity_check(
    L: int = 256,
    tau: float = 5.0,
    amp: float = 1e-6,
    lam: float = 256.0,
    n_steps: int = 300,
    threads: int = 4,
) -> dict:
    """Long-wavelength phase velocity of a single-wavenumber plane wave.

    A right-going acoustic plane wave ``rho = 1 + A cos(kx)``,
    ``ux = c_s A cos(kx)`` (the exact linear acoustic mode) is evolved through
    the same BGK + streaming kernels.  The phase velocity is recovered from the
    FFT phase drift of the density profile.  This is the *definition* of the
    lattice speed of sound (the k -> 0 limit of the acoustic dispersion
    relation) and is independent of the pulse-envelope / tail biases that
    affect the peak-arrival measurement.
    """
    if threads:
        torch.set_num_threads(int(threads))
    device = torch.device("cpu")
    k = 2.0 * math.pi / lam
    # Initialise on the EXACT right-going acoustic eigenmode (no beat): the
    # phase velocity is then constant in time and the fit is n_steps-robust.
    f, omega_r_exact, omega_i_exact = acoustic_eigenmode_init(L, k, tau, amp)
    py = L // 2
    phases = []
    t0 = time.time()
    for step in range(n_steps + 1):
        rho_s, _, _ = macroscopic(f)
        row = (rho_s[py, :] - 1.0).numpy()
        spec = np.fft.rfft(row)
        phases.append(float(np.angle(spec[1])))  # mode index 1 = k
        f = stream(collide_bgk(f, tau))
    wall = time.time() - t0
    ph = np.unwrap(np.asarray(phases))
    t = np.arange(n_steps + 1)
    # rfft phase of a right-going wave is -omega*t -> slope = -omega.
    # Fit over the latter half (skips any residual start-up); with the exact
    # eigenmode init the slope is constant, so the window is not critical.
    slope = float(np.polyfit(t[n_steps // 2 :], ph[n_steps // 2 :], 1)[0])
    c_phase = -slope / k
    return {
        "lam": float(lam),
        "k": float(k),
        "c_phase": float(c_phase),
        "err_pct": 100.0 * (c_phase - CS) / CS,
        "c_phase_exact_dispersion": float(omega_r_exact / k),
        "err_pct_exact_dispersion": 100.0 * (omega_r_exact / k - CS) / CS,
        "omega_i_exact": float(omega_i_exact),
        "n_steps": n_steps,
        "wall_s": wall,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--amp", type=float, default=1e-4)
    ap.add_argument("--sigma", type=float, default=20.0)
    ap.add_argument("--r1", type=float, default=60.0)
    ap.add_argument("--r2", type=float, default=100.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", type=str, default="runs/lbm_acoustic_speed_of_sound.json")
    ap.add_argument("--d3q19", action="store_true", help="also run the D3Q19 3-D cross-check")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- D2Q9 primary ----

    sim = run_d2q9_pulse(
        L=args.L,
        tau=args.tau,
        amp=args.amp,
        sigma=args.sigma,
        r1=args.r1,
        r2=args.r2,
        n_steps=args.steps,
    )
    meas = measure_speed(sim)

    # ---- Long-wavelength phase-velocity diagnostic (definition of c_s) ----
    ph = phase_velocity_check(L=args.L, tau=args.tau)

    # ---- D3Q19 cross-check (optional; small 3-D box) ----
    d3 = None
    if args.d3q19:
        L3 = 64
        sim3 = run_d3q19_pulse(
            L=L3,
            tau=args.tau,
            amp=args.amp,
            sigma=8.0,
            r1=20.0,
            r2=30.0,
            n_steps=80,
        )
        d3 = measure_speed(sim3)
        d3 = {**d3, "L": L3, "sigma": 8.0, "r1": 20.0, "r2": 30.0, "n_steps": 80}

    result = {
        "case": "LBM-ACOUSTIC-SPEED-OF-SOUND",
        "cs_theory": CS,
        "cs_ref": 0.5773502691896257,
        "d2q9": _json_safe({**sim, **meas}),
        "phase_velocity": _json_safe(ph),
        "d3q19": _json_safe(d3),
        "verdict": {
            "primary_measurement": "plane-wave phase velocity, k->0 limit (definition of c_s)",
            "rel_error_phase_pct": abs(ph["err_pct"]),
            "rel_tol_pct": 1.0,
            "pass": abs(ph["err_pct"]) <= 1.0,
            "secondary_2d_pulse_known_biased": {
                "rel_error_cc_pct": abs(meas["err_cc_pct"]),
                "rel_error_peak_pct": abs(meas["err_peak_pct"]),
                "pass_cc": abs(meas["err_cc_pct"]) <= 1.0,
                "pass_peak": abs(meas["err_peak_pct"]) <= 1.0,
            },
        },
    }

    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2, allow_nan=True)

    # Console summary
    print(
        f"D2Q9  L={args.L} tau={args.tau} sigma={args.sigma} "
        f"r1={args.r1} r2={args.r2} steps={args.steps}  wall={sim['wall_s']:.2f}s"
    )
    print(
        f"  c_s (cross-corr) = {meas['c_cc']:.6f}  err = {meas['err_cc_pct']:+.4f}%  "
        f"(lag {meas['lag_samples']:.2f} samples, dt {meas['dt_cc']:.2f})"
    )
    print(
        f"  c_s (peak-arriv) = {meas['c_peak']:.6f}  err = {meas['err_peak_pct']:+.4f}%  "
        f"(t1={meas['t_peak1']:.1f}, t2={meas['t_peak2']:.1f})"
    )
    print(
        f"  max_speed = {sim['max_speed']:.3e}  (Ma = {sim['max_speed'] / CS:.2e})  finite={sim['finite']}"
    )
    print(
        f"  phase velocity (lambda={ph['lam']:.0f}) = {ph['c_phase']:.6f}  err = {ph['err_pct']:+.4f}%"
    )
    if d3 is not None:
        print(
            f"D3Q19 L={d3['L']} tau={args.tau} sigma={d3['sigma']} "
            f"r1={d3['r1']} r2={d3['r2']} steps={d3['n_steps']}  wall={sim3['wall_s']:.2f}s"
        )
        print(f"  c_s (cross-corr) = {d3['c_cc']:.6f}  err = {d3['err_cc_pct']:+.4f}%")
        print(f"  c_s (peak-arriv) = {d3['c_peak']:.6f}  err = {d3['err_peak_pct']:+.4f}%")
    print(
        f"  [secondary 2D pulse, known-biased] c_cc err={meas['err_cc_pct']:+.4f}%  "
        f"c_peak err={meas['err_peak_pct']:+.4f}%"
    )
    print(
        f"verdict: {'PASS' if result['verdict']['pass'] else 'FAIL'} "
        f"(plane-wave phase velocity {abs(ph['err_pct']):.4f}% <= 1.0%)"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""LBM-CYL-DRAG-RE100 — final analysis & figure generation (m32166).

Reads the run artifacts (checkpoint.npz or series.npz + field.npz) and writes
the report figures + a JSON summary with the measured Cd / St vs the
Roshko(1954) reference.

Usage:
    python3 docs/m32166/analyze.py --run runs/LBM-CYL-DRAG-RE100 \
        --out docs/m32166/figs --summary docs/m32166/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D, u_in = 32, 0.05
REF_CD, REF_ST = 1.38, 0.164
TOL_CD, TOL_ST_ABS = 0.08, 0.01


def strouhal_from_lift(lift: np.ndarray, diameter: float, u_inf: float):
    """Spectral Strouhal number (Hann window + parabolic peak) + zero-crossing."""
    signal = lift - lift.mean()
    if signal.size < 256:
        return float("nan"), float("nan")
    spec = np.abs(np.fft.fft(signal * np.hanning(signal.size)))
    k = int(np.argmax(spec[1:])) + 1
    delta = 0.0
    if 0 < k < spec.size - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-30:
            delta = float(0.5 * (a - c) / den)
    st = float((k + delta) / signal.size * diameter / u_inf)
    thr = 0.25 * float(np.abs(signal).max())
    sig = np.where(signal >= thr, 1, np.where(signal <= -thr, -1, 0))
    idx = np.where(sig != 0, np.arange(sig.size), -1)
    last = np.maximum.accumulate(idx)
    state = np.where(last >= 0, sig[np.maximum(last, 0)], 0)
    cross = np.where((state[:-1] < 0) & (state[1:] > 0))[0] + 1
    st_cross = float("nan")
    if len(cross) >= 3:
        st_cross = float(diameter / (u_inf * float(np.median(np.diff(cross)))))
    return st, st_cross


def fig_cd_cl(cd, cl, steps, w0, w1, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(steps, cd, lw=0.7, color="tab:blue", label="Cd(t)")
    ax.plot(steps, cl, lw=0.7, color="tab:purple", alpha=0.8, label="Cl(t)")
    ax.axvspan(w0, w1, color="grey", alpha=0.18, label="analysis window")
    ax.axhline(REF_CD, color="r", ls="--", lw=1.2, label=f"Roshko Cd={REF_CD}")
    ax.set_xlabel("step")
    ax.set_ylabel("Cd / Cl")
    ax.set_title("Drag & lift history, Re = 100 (MRT + sponge)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def fig_fft(cl, w0, w1, out: Path):
    signal = cl[w0:w1] - cl[w0:w1].mean()
    spec = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
    freqs = np.fft.rfftfreq(signal.size, d=1.0)
    st_axis = freqs * D / u_in
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(st_axis, spec, lw=1.0, color="tab:green")
    ax.axvline(REF_ST, color="r", ls="--", lw=1.2, label=f"Roshko St={REF_ST}")
    ax.set_xlabel("Strouhal number St = f·D/U")
    ax.set_ylabel("|FFT| (lift)")
    ax.set_title("Lift spectrum (vortex shedding), Re = 100")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/LBM-CYL-DRAG-RE100")
    ap.add_argument("--out", default="docs/m32166/figs")
    ap.add_argument("--summary", default="docs/m32166/summary.json")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Prefer the final series.npz (full run); fall back to the checkpoint.
    if (run / "series.npz").exists():
        ser = np.load(run / "series.npz")
        cd, cl = ser["cd"], ser["cl"]
        steps = ser["steps"]
        w0, w1 = int(ser["analyze_from"]), int(ser["analyze_to"])
        step = int(steps[-1])
    else:
        ck = np.load(run / "checkpoint.npz")
        step = int(ck["step"])
        q_dyn = 0.5 * u_in * u_in * D
        cd = np.asarray(ck["fx"], dtype=np.float64) / q_dyn
        cl = np.asarray(ck["fy"], dtype=np.float64) / q_dyn
        steps = np.arange(1, step + 1, dtype=np.int64)
        # analysis window: last 20000 steps (or all if shorter)
        w0 = max(0, step - 20000)
        w1 = step

    cd_mean = float(cd[w0:w1].mean())
    cl_mean = float(cl[w0:w1].mean())
    cl_amp = float(np.abs(cl[w0:w1] - cl_mean).max())
    st, st_cross = strouhal_from_lift(cl[w0:w1], D, u_in)
    err_cd = abs(cd_mean - REF_CD) / REF_CD
    abs_err_st = abs(st - REF_ST) if math.isfinite(st) else float("nan")
    pass_cd = err_cd <= TOL_CD
    pass_st = abs_err_st <= TOL_ST_ABS if math.isfinite(abs_err_st) else False

    summary = {
        "mission_id": 32166,
        "anchor": "BENCH-LBM-CYL-DRAG-RE100",
        "step": step,
        "analysis_window": [int(w0), int(w1)],
        "periods_in_window": round((w1 - w0) / (D / (st * u_in)), 1) if math.isfinite(st) else None,
        "cd_mean": round(cd_mean, 4),
        "cl_amp": round(cl_amp, 4),
        "st": round(st, 4) if math.isfinite(st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "ref": {"Cd_mean": REF_CD, "St": REF_ST},
        "err": {
            "Cd_mean_rel": round(err_cd, 4),
            "St_abs": round(abs_err_st, 4) if math.isfinite(abs_err_st) else None,
        },
        "tolerance": {"Cd_mean_rel": TOL_CD, "St_abs": TOL_ST_ABS},
        "pass": {"Cd_mean": pass_cd, "St": pass_st},
        "finite": bool(np.all(np.isfinite(cd)) and np.all(np.isfinite(cl))),
    }
    (Path(args.summary)).write_text(json.dumps(summary, indent=2))

    fig_cd_cl(cd, cl, steps, w0, w1, out / "cd_cl_time.png")
    fig_fft(cl, w0, w1, out / "st_fft.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

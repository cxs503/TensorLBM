#!/usr/bin/env python3
"""DFG 2D-2 (Re=100) lift-amplitude deviation: root-cause isolation harness.

Anchor: LBM-P0-DFG · repo TensorLBM · mission m35570 (rework of m35547).

Why this file exists
--------------------
The proposal pool (p9405/w1) records a ~35 % deviation of the DFG cylinder lift
coefficient from the Schäfer & Turek (1996) reference.  The previous mission
(m35547) closed it on paper from frozen artifacts only.  This harness makes the
claim *reproducible and machine-checkable*:

* it re-derives every estimator **independently** of
  ``tensorlbm.validation.cylinder_dfg.limit_cycle_amplitude`` (numpy only), so a
  wrong estimator in the library cannot hide behind itself;
* it scores the *whole* force record (start-up transient included), which is
  what the delivered artifacts were scored on, and separates the window factor
  from the physics;
* it drives the production solver through
  ``tensorlbm.validation.cylinder_dfg.run_case`` (``run`` sub-command) so that
  new factor-isolation runs come from the same code path as the benchmark;
* every number in the report is emitted into JSON by this file (zero
  hand-copying).

Definition of the reported lift amplitude
-----------------------------------------
The DFG quantity is ``C_L,max`` (S&T 1996, Table 3, case 2D-2: 0.99-1.01), i.e.
the maximum of the lift coefficient over one shedding period of the limit
cycle.  The definition-matched robust estimator is therefore the **median over
complete periods of the per-period half peak-to-peak** (``peak_median``); the
least-squares fundamental amplitude is reported as a cross-check because a
peak statistic is biased upward by broadband force noise.  Both are always
emitted, together with their spread, so no estimator choice can be hidden.

Predeclared protocol (fixed before looking at pass/fail)
--------------------------------------------------------
* window: the first ``PRIMARY_TRANSIENT_PERIODS`` shedding periods are dropped
  (the library default of 5 is kept as a sensitivity row, not as the primary);
* period: autocorrelation peak of the retained record (FFT cross-check);
* sensitivity: every series is also scored with 0/3/5/7/9 dropped periods.

CLI
---
    PYTHONPATH=src python3 docs/m35570/dfg_isolation.py score --series <spec> ...
    PYTHONPATH=src python3 docs/m35570/dfg_isolation.py run --D 28 --steps 20000 --out <dir>
    PYTHONPATH=src python3 docs/m35570/dfg_isolation.py table --scores <json> --out <json>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ENTRY = "docs/m35570/dfg_isolation.py"
REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

#: primary transient cut (shedding periods).  Rationale: the per-period
#: envelope of all four frozen records is still growing at 5 periods and only
#: reaches its plateau between 6 and 9 periods (see ``envelope`` in the JSON).
PRIMARY_TRANSIENT_PERIODS = 9.0
SENSITIVITY_DROPS = (0.0, 3.0, 5.0, 7.0, 9.0)
#: machine criterion of the mission: |corrected C_L error| < 15 % at the finest
#: grid (owner standard; the ecosystem floor).
MACHINE_TOL_PCT = 15.0
#: tolerance of the delivered validation matrix for this case.
MATRIX_TOL_PCT = 5.0

REF_BANDS = {
    "cd": (3.2200, 3.2400),
    "cl_amp": (0.9900, 1.0100),
    "st": (0.2950, 0.3050),
    # solver reports dp/(0.5 rho U^2); the paper prints dp/(rho U^2) = 2.46-2.50
    "dp": (4.9200, 5.0000),
}
REF_SOURCE = "Schäfer & Turek 1996, NNFM 48, pp. 547-566, Table 3 (2D-2)"


def band_mid(key: str) -> float:
    lo, hi = REF_BANDS[key]
    return 0.5 * (lo + hi)


def err_pct(value: float, key: str) -> float:
    return (value - band_mid(key)) / band_mid(key) * 100.0


# --------------------------------------------------------------------------
# estimators (numpy only — independent of the library implementation)
# --------------------------------------------------------------------------
def period_acf(x: np.ndarray, guess: float) -> float:
    """Shedding period from the autocorrelation peak near ``guess`` (samples)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    lo, hi = max(2, int(0.6 * guess)), min(n - 2, int(1.6 * guess))
    k = lo + int(np.argmax(ac[lo:hi]))
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    d = a - 2.0 * b + c
    if d != 0.0:
        k = k + 0.5 * (a - c) / d
    return float(k)


def period_fft(x: np.ndarray, guess: float) -> float:
    """Shedding period from the FFT peak (parabolic sub-bin interpolation)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n)
    f0 = 1.0 / guess
    idx = np.where((freqs > 0.6 * f0) & (freqs < 1.6 * f0))[0]
    k = float(idx[int(np.argmax(spec[idx]))])
    if 1 <= k < spec.size - 1:
        a, b, c = spec[int(k) - 1], spec[int(k)], spec[int(k) + 1]
        d = a - 2.0 * b + c
        if d != 0.0:
            k = k + 0.5 * (a - c) / d
    df = freqs[1] - freqs[0]
    return float(1.0 / (freqs[0] + k * df))


def per_period_half_ptp(x: np.ndarray, period: float) -> np.ndarray:
    """Half peak-to-peak of every complete period (the amplitude envelope)."""
    n = int(x.size // period)
    out = np.empty(n)
    for j in range(n):
        seg = x[int(round(j * period)):int(round((j + 1) * period))]
        out[j] = 0.5 * (seg.max() - seg.min())
    return out


def per_period_maxabs(x: np.ndarray, period: float) -> np.ndarray:
    n = int(x.size // period)
    out = np.empty(n)
    for j in range(n):
        seg = x[int(round(j * period)):int(round((j + 1) * period))]
        out[j] = np.abs(seg).max()
    return out


def fundamental_amplitude(x: np.ndarray, period: float, search: float = 0.03, nk: int = 41):
    """Least-squares amplitude of the fundamental (+ mean), frequency refined."""
    m = int(x.size // period) * int(round(period))
    seg = np.asarray(x[:m], dtype=float)
    t = np.arange(m)
    best = (0.0, 1.0 / period)
    for k in np.linspace(-(nk // 2), nk // 2, nk):
        f = (1.0 / period) * (1.0 + search * k / (nk // 2))
        basis = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones(m)], 1)
        coef, *_ = np.linalg.lstsq(basis, seg, rcond=None)
        amp = math.hypot(coef[0], coef[1])
        if amp > best[0]:
            best = (amp, f)
    return best


def harmonic_content(x: np.ndarray, period: float, nh: int = 6):
    """Amplitudes of harmonics 1..nh and the residual (noise/modulation) level."""
    m = int(x.size // period) * int(round(period))
    seg = np.asarray(x[:m], dtype=float)
    t = np.arange(m)
    cols = [np.ones(m)]
    for h in range(1, nh + 1):
        cols += [np.sin(2 * np.pi * h * t / period), np.cos(2 * np.pi * h * t / period)]
    basis = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(basis, seg, rcond=None)
    amps = [math.hypot(coef[1 + 2 * i], coef[2 + 2 * i]) for i in range(nh)]
    resid = seg - basis @ coef
    return amps, float(resid.std()), float(np.abs(resid).max())


def settle_index(env: np.ndarray, tol: float = 0.05, tail: int = 6):
    """First period index from which the envelope stays within ``tol`` of the
    median of its last ``tail`` periods (``None`` when it never settles)."""
    if env.size < tail + 1:
        return None
    final = float(np.median(env[-tail:]))
    for j in range(env.size):
        if np.all(np.abs(env[j:] - final) / final < tol):
            return int(j)
    return None


def legacy_peakpick(x: np.ndarray) -> dict:
    """The delivered metric: half of (global max - global min) of the whole record."""
    i_max, i_min = int(np.argmax(x)), int(np.argmin(x))
    return {
        "amp": 0.5 * float(x.max() - x.min()),
        "argmax": i_max,
        "argmin": i_min,
        "max": float(x.max()),
        "min": float(x.min()),
    }


def score_window(x: np.ndarray, period: float) -> dict:
    env = per_period_half_ptp(x, period)
    mabs = per_period_maxabs(x, period)
    fund, f_fit = fundamental_amplitude(x, period)
    amps, rstd, rmax = harmonic_content(x, period)
    return {
        "n_samples": int(x.size),
        "n_periods": int(env.size),
        "peak_median": float(np.median(env)),
        "peak_mean": float(env.mean()),
        "peak_max": float(env.max()),
        "peak_min": float(env.min()),
        "peak_std": float(env.std()),
        "maxabs_median": float(np.median(mabs)),
        "fundamental": float(fund),
        "fundamental_freq": float(f_fit),
        "rms_sqrt2": float(math.sqrt(2.0) * x.std()),
        "harmonic_amplitudes": [float(a) for a in amps],
        "residual_std": rstd,
        "residual_max": rmax,
        "envelope": [float(v) for v in env],
        "cl_mean": float(x.mean()),
    }


def score_series(path, D_cells: int, u_mean_lb: float, transient_periods: float = PRIMARY_TRANSIENT_PERIODS,
                  label: str | None = None) -> dict:
    """Score one raw force record (per-step cd/cl/dp) with every estimator."""
    z = np.load(path, allow_pickle=False)
    cl = z["cl"].astype(float)
    cd = z["cd"].astype(float)
    dp = z["dp"].astype(float)
    guess = D_cells / (band_mid("st") * u_mean_lb)
    T = period_acf(cl, guess)
    T_fft = period_fft(cl, guess)
    legacy = legacy_peakpick(cl)
    env_all = per_period_half_ptp(cl, T)
    drop = int(round(transient_periods * T))
    win = cl[drop:]
    primary = score_window(win, T)
    sens = {}
    for d in SENSITIVITY_DROPS:
        dd = int(round(d * T))
        w = cl[dd:]
        if w.size < 3 * T:
            sens[f"drop_{d:g}"] = {"status": "too_short", "n_periods": int(w.size // T)}
            continue
        e = per_period_half_ptp(w, T)
        fund, _ = fundamental_amplitude(w, T)
        sens[f"drop_{d:g}"] = {
            "n_periods": int(e.size),
            "peak_median": float(np.median(e)),
            "peak_max": float(e.max()),
            "fundamental": float(fund),
            "err_pct_peak_median": err_pct(float(np.median(e)), "cl_amp"),
            "err_pct_fundamental": err_pct(float(fund), "cl_amp"),
        }
    cd_w = cd[drop:]
    dp_w = dp[drop:]
    st_acf = D_cells / (T * u_mean_lb)
    st_fft = D_cells / (T_fft * u_mean_lb)
    return {
        "label": label or pathlib.Path(path).stem,
        "series_path": str(path),
        "D_cells": D_cells,
        "u_mean_lb": u_mean_lb,
        "tau": 0.5 + 3.0 * u_mean_lb * D_cells / 100.0,
        "mach_max": 1.5 * u_mean_lb / math.sqrt(1.0 / 3.0),
        "n_samples_total": int(cl.size),
        "period_steps_acf": T,
        "period_steps_fft": T_fft,
        "period_steps_analytic": guess,
        "st_acf": st_acf,
        "st_fft": st_fft,
        "transient_periods_primary": transient_periods,
        "transient_steps_dropped": drop,
        "legacy_peakpick_all_record": legacy,
        "legacy_err_pct": err_pct(legacy["amp"], "cl_amp"),
        "primary": primary,
        "primary_err_pct": {
            "peak_median": err_pct(primary["peak_median"], "cl_amp"),
            "maxabs_median": err_pct(primary["maxabs_median"], "cl_amp"),
            "fundamental": err_pct(primary["fundamental"], "cl_amp"),
        },
        "cd_mean_window": float(cd_w.mean()),
        "cd_err_pct": err_pct(float(cd_w.mean()), "cd"),
        "dp_mean_window": float(dp_w.mean()),
        "dp_err_pct": err_pct(float(dp_w.mean()), "dp"),
        "st_err_pct": {"acf": err_pct(st_acf, "st"), "fft": err_pct(st_fft, "st")},
        "envelope_all_periods": [float(v) for v in env_all],
        "settle_index_5pct": settle_index(env_all, 0.05),
        "settle_index_2pct": settle_index(env_all, 0.02),
        "overshoot_ratio": float(env_all.max() / np.median(env_all[-6:])) if env_all.size >= 6 else None,
        "legacy_argmax_in_transient": bool(legacy["argmax"] < drop),
        "legacy_argmin_in_transient": bool(legacy["argmin"] < drop),
        "sensitivity": sens,
    }


# --------------------------------------------------------------------------
# solver integration (production path)
# --------------------------------------------------------------------------
def run_solver(D_cells: int, u_mean_lb: float, n_steps: int, seed_ampl: float, threads: int,
               out_dir: pathlib.Path, tag: str, keep_field: bool = False) -> dict:
    """Run the DFG case through the library solver and store the *whole* record.

    ``transient_periods=0`` + ``avg_periods = n_steps/period`` makes the library
    return the complete per-step force history (start-up transient included),
    which is what the delivered artifacts were scored on and what this harness
    needs to separate the window factor from the physics.
    """
    from tensorlbm.validation import cylinder_dfg as cdfg  # noqa: PLC0415

    period = cdfg.shedding_period_steps(D_cells, u_mean_lb)
    cfg = cdfg.CaseConfig(
        D_cells=D_cells,
        u_mean_lb=u_mean_lb,
        n_steps=n_steps,
        seed_ampl=seed_ampl,
        transient_periods=0.0,
        avg_periods=n_steps / period,
    )
    res = cdfg.run_case(cfg, device="cpu", threads=threads, keep_series=True, keep_field=keep_field)
    series = res.pop("series")
    field = res.pop("field", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"series_{tag}.npz"
    np.savez_compressed(npz, cd=np.asarray(series["cd"], dtype=np.float32),
                        cl=np.asarray(series["cl"], dtype=np.float32),
                        dp=np.asarray(series["dp"], dtype=np.float32))
    res["series_file"] = str(npz)
    if field is not None:
        fnpz = out_dir / f"field_{tag}.npz"
        np.savez_compressed(fnpz, **{k: np.asarray(v, dtype=np.float32) for k, v in field.items()})
        res["field_file"] = str(fnpz)
    res["series_window_start_step"] = series["window_start_step"]
    res["tag"] = tag
    res["seed_ampl"] = seed_ampl
    (out_dir / f"run_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    return {"tag": tag, "series": str(npz), "wall_s": res["wall_s"], "n_steps": n_steps,
            "D_cells": D_cells, "u_mean_lb": u_mean_lb, "seed_ampl": seed_ampl,
            "cl_amp_peakpick_legacy": res["cl_amp_peakpick_legacy"]}


# --------------------------------------------------------------------------
# isolation table + verdict
# --------------------------------------------------------------------------
def build_table(scores: dict) -> dict:
    """Factor-isolation table: every row changes exactly one factor."""
    rows = []
    for label, s in scores.items():
        leg = s["legacy_peakpick_all_record"]
        prim = s["primary"]
        rows.append({
            "factor": "estimator/window (legacy whole-record peak-pick -> settled per-period median)",
            "series": label,
            "D_cells": s["D_cells"],
            "u_mean_lb": s["u_mean_lb"],
            "cl_amp_legacy": leg["amp"],
            "err_pct_legacy": s["legacy_err_pct"],
            "cl_amp_corrected": prim["peak_median"],
            "err_pct_corrected": s["primary_err_pct"]["peak_median"],
            "delta_pp": s["legacy_err_pct"] - s["primary_err_pct"]["peak_median"],
            "legacy_argmax_step": leg["argmax"],
            "legacy_argmin_step": leg["argmin"],
            "legacy_period_max": int(leg["argmax"] // s["period_steps_acf"]),
            "legacy_period_min": int(leg["argmin"] // s["period_steps_acf"]),
            "transient_steps_dropped": s["transient_steps_dropped"],
            "different_periods": bool(int(leg["argmax"] // s["period_steps_acf"])
                                      != int(leg["argmin"] // s["period_steps_acf"])),
            "max_in_first_period": bool(leg["argmax"] < s["period_steps_acf"]),
            "legacy_exceeds_every_period": bool(
                leg["amp"] > max(s["envelope_all_periods"]) + 1e-9),
        })

    def _rank(s):
        # default-seed run first, then the longest record (most settled periods)
        return (s.get("seed_ampl") not in (None, 0.05), -s["n_samples_total"])

    grid = {}
    for label, s in scores.items():
        if abs(s["u_mean_lb"] - 0.0833) < 1e-6:
            if s["D_cells"] not in grid or _rank(s) < _rank(grid[s["D_cells"]]):
                grid[s["D_cells"]] = s
    grid_rows = []
    for D in sorted(grid):
        s = grid[D]
        grid_rows.append({
            "D_cells": D,
            "dx_over_D": 1.0 / D,
            "cl_amp_peak_median": s["primary"]["peak_median"],
            "err_pct_peak_median": s["primary_err_pct"]["peak_median"],
            "err_pct_fundamental": s["primary_err_pct"]["fundamental"],
            "err_pct_legacy": s["legacy_err_pct"],
            "cd_err_pct": s["cd_err_pct"],
            "st_err_pct_fft": s["st_err_pct"]["fft"],
            "dp_err_pct": s["dp_err_pct"],
        })

    tau_rows = []
    for D in sorted({s["D_cells"] for s in scores.values()}):
        same = {}
        for s in scores.values():
            if s["D_cells"] != D:
                continue
            u = s["u_mean_lb"]
            if u not in same or _rank(s) < _rank(same[u]):
                same[u] = s
        if len(same) > 1:
            for u in sorted(same):
                s = same[u]
                tau_rows.append({
                    "D_cells": D, "u_mean_lb": u, "tau": s["tau"], "mach_max": s["mach_max"],
                    "cl_amp_peak_median": s["primary"]["peak_median"],
                    "err_pct_peak_median": s["primary_err_pct"]["peak_median"],
                })

    seed_rows = []
    for label, s in scores.items():
        if s.get("seed_ampl") is not None:
            seed_rows.append({
                "series": label, "D_cells": s["D_cells"], "u_mean_lb": s["u_mean_lb"],
                "seed_ampl": s["seed_ampl"],
                "first_period_amp": s["envelope_all_periods"][0],
                "settled_amp": s["primary"]["peak_median"],
                "overshoot_ratio": s["overshoot_ratio"],
                "legacy_err_pct": s["legacy_err_pct"],
                "err_pct_corrected": s["primary_err_pct"]["peak_median"],
            })
    seed_rows.sort(key=lambda r: (r["D_cells"], r["seed_ampl"]))

    finest = max(scores.values(), key=lambda s: s["D_cells"])

    def _pick(D, u=0.0833):
        cands = [s for s in scores.values() if s["D_cells"] == D and abs(s["u_mean_lb"] - u) < 1e-6]
        if not cands:
            return None
        return sorted(cands, key=_rank)[0]

    prod = _pick(40)
    verdict = {
        "machine_tolerance_pct": MACHINE_TOL_PCT,
        "matrix_tolerance_pct": MATRIX_TOL_PCT,
        "production_series": prod["label"] if prod else None,
        "production_D_cells": 40,
        "production_err_pct_peak_median": prod["primary_err_pct"]["peak_median"] if prod else None,
        "production_err_pct_fundamental": prod["primary_err_pct"]["fundamental"] if prod else None,
        "production_machine_criterion_pass": bool(
            prod and abs(prod["primary_err_pct"]["peak_median"]) < MACHINE_TOL_PCT),
        "finest_series": finest["label"],
        "finest_D_cells": finest["D_cells"],
        "corrected_err_pct_peak_median": finest["primary_err_pct"]["peak_median"],
        "corrected_err_pct_fundamental": finest["primary_err_pct"]["fundamental"],
        "corrected_err_pct_maxabs": finest["primary_err_pct"]["maxabs_median"],
        "legacy_err_pct_finest": finest["legacy_err_pct"],
        "machine_criterion_pass": bool(abs(finest["primary_err_pct"]["peak_median"]) < MACHINE_TOL_PCT),
        "matrix_criterion_pass": bool(abs(finest["primary_err_pct"]["peak_median"]) < MATRIX_TOL_PCT),
        "reference_source": REF_SOURCE,
        "reference_bands": {k: list(v) for k, v in REF_BANDS.items()},
        "primary_transient_periods": PRIMARY_TRANSIENT_PERIODS,
        "primary_estimator": "median over complete periods of per-period half peak-to-peak (DFG C_L,max definition)",
    }
    return {"window_factor_rows": rows, "grid_rows": grid_rows, "tau_rows": tau_rows,
            "seed_rows": seed_rows, "verdict": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score", help="score raw series files")
    p.add_argument("--series", nargs="+", required=True, help="label=path:D:u_mean[:seed_ampl]")
    p.add_argument("--out", required=True)

    p = sub.add_parser("run", help="run the library solver and store the whole record")
    p.add_argument("--D", type=int, required=True)
    p.add_argument("--u-mean", type=float, default=0.0833)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed-ampl", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--field", action="store_true")

    p = sub.add_parser("table", help="build the isolation table from a scored JSON file")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--out", required=True)

    a = ap.parse_args()
    if a.cmd == "score":
        scores = {}
        for spec in a.series:
            label, rest = spec.split("=", 1)
            parts = rest.split(":")
            path, D, u = parts[0], int(parts[1]), float(parts[2])
            seed = float(parts[3]) if len(parts) > 3 else None
            s = score_series(path, D, u, label=label)
            s["seed_ampl"] = seed
            scores[label] = s
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(scores, indent=1))
        print(json.dumps({k: {"legacy_err_pct": v["legacy_err_pct"],
                              "corrected_err_pct": v["primary_err_pct"]["peak_median"]}
                          for k, v in scores.items()}, indent=1))
    elif a.cmd == "run":
        r = run_solver(a.D, a.u_mean, a.steps, a.seed_ampl, a.threads, pathlib.Path(a.out), a.tag, a.field)
        print(json.dumps(r))
    elif a.cmd == "table":
        scores = {}
        for f in a.scores:
            scores.update(json.loads(pathlib.Path(f).read_text()))
        tbl = build_table(scores)
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(tbl, indent=1))
        print(json.dumps(tbl["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

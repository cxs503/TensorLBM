"""X315 — zero-shared independent recompute of the SP1-D1 B0 gate flip.

Adversarial audit of the merged X312 fail-closed continuity gate
(m37608 / PR #4710).  This module deliberately imports NOTHING from
``x312_failclosed_gate``, ``sp1_d1_analysis`` or ``sp1_period2``: the stitch,
the odd/even reading, the detrended Nyquist reading and the per-sub-window
continuity scan are all re-implemented here from the pre-declared formulas so
that the B0 flip (implemented rule pass -> proposed rule fail) is reproduced
with zero shared code.  Only the raw archived job JSONs are read.

Formulas (pre-declared in the SP1 prereg / sp1_period2 docstrings, re-derived
here independently):
* odd/even: pairs (x0,x1),(x2,x3),...; diffs=b-a; scale=mean(|a|+|b|)/2;
  odd_even_rel=|mean(diffs)|/scale.
* Nyquist: remove mean + least-squares linear trend, one-sided rfft power,
  nyq=|X_{N/2}|^2, others=|X_1..X_{N/2-1}|^2, total=2*sum(others)+nyq,
  nyq_amp=sqrt(nyq)/N, scale=mean(|x|), nyquist_amp_rel=nyq_amp/scale,
  nyquist_to_next=nyq/(2*max(others)).
* gate thresholds (pre-declared): odd_even_rel < 1e-3 (c1);
  nyquist_amp_rel < 1e-3 AND nyquist_to_next < 3 (c2).
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

GATE_ODD_EVEN_REL = 1.0e-3
GATE_NYQUIST_AMP_REL = 1.0e-3
GATE_NYQUIST_TO_NEXT = 3.0
WIDTHS = (1000, 250, 100, 20)
JOB_MIN_SAMPLES = 40
ARMS = ("B0", "A1", "B2")


# --------------------------------------------------------------------------- #
# independent stitch (re-implemented from the driver/run fields)
# --------------------------------------------------------------------------- #
def _order_key(job: dict) -> tuple:
    d = job["driver"]
    return (int(d.get("job_index", 1)), int(d["start_step"]))


def stitch_ke(jobs: Sequence[dict]) -> tuple[list[float], list[dict]]:
    """Stitch the ke_roi series of one arm in step order (own logic)."""
    ordered = sorted(jobs, key=_order_key)
    ke: list[float] = []
    rows: list[dict] = []
    steps = 0
    for job in ordered:
        drv = job["driver"]
        start = int(drv["start_step"])
        done = int(job["run"]["steps_completed"])
        rc = int(job["run"]["rc"])
        ckpt = drv.get("checkpoint_step")
        inferred = False
        if start != steps and start == 0 and rc != 0 and int(drv.get("job_index", 1)) > 1:
            start = steps
            inferred = True
        elif start != steps and ckpt is not None and int(ckpt) - done == steps:
            start = steps
            inferred = True
        if start != steps:
            raise ValueError(f"job starts at {start} but history ends at {steps}")
        keep = done
        if rc != 0 and not drv.get("keep_all"):
            keep = 0 if ckpt is None else max(0, min(done, int(ckpt) - start))
        vals = job["series"].get("ke_roi", [])
        ke.extend(float(v) for v in vals[:keep])
        steps += keep
        rows.append({"name": job.get("name"), "job_index": int(drv.get("job_index", 1)),
                     "start_step": start, "kept": keep, "inferred": inferred,
                     "n_ke_roi": len(vals)})
    return ke, rows


# --------------------------------------------------------------------------- #
# independent readings
# --------------------------------------------------------------------------- #
def odd_even_rel(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    n = a.size - (a.size % 2)
    if n < 2:
        return 0.0
    aa, bb = a[0:n:2], a[1:n:2]
    diffs = bb - aa
    scale = float(np.mean(np.abs(aa) + np.abs(bb)) / 2.0)
    if scale <= 0.0:
        return 0.0
    return abs(float(np.mean(diffs))) / scale


def _detrend(x: np.ndarray) -> np.ndarray:
    n = x.size
    if n < 2:
        return x - x.mean() if n else x
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x0 = x - x.mean()
    denom = float(np.dot(t, t))
    slope = float(np.dot(t, x0) / denom) if denom > 0.0 else 0.0
    return x0 - slope * t


def nyquist(x: Sequence[float]) -> dict:
    a = np.asarray(x, dtype=np.float64)
    n = a.size - (a.size % 2)
    a = a[:n]
    if n < 4:
        return {"nyquist_amp_rel": 0.0, "nyquist_to_next": 0.0}
    resid = _detrend(a)
    spec = np.fft.rfft(resid)
    power = np.abs(spec) ** 2
    power[0] = 0.0
    nyq = float(power[-1])
    others = power[1:-1]
    total = 2.0 * float(np.sum(others)) + nyq
    if total <= 0.0:
        return {"nyquist_amp_rel": 0.0, "nyquist_to_next": 0.0}
    scale = float(np.mean(np.abs(a))) if np.any(a != 0.0) else 0.0
    nyq_amp = math.sqrt(nyq) / float(n)
    next_power = 2.0 * float(np.max(others)) if others.size else 0.0
    return {
        "nyquist_amp_rel": (nyq_amp / scale) if scale > 0.0 else 0.0,
        "nyquist_to_next": (nyq / next_power) if next_power > 0.0 else float("inf"),
    }


def window_c1_c2(x: Sequence[float]) -> dict:
    oe = odd_even_rel(x)
    ny = nyquist(x)
    c1 = bool(oe < GATE_ODD_EVEN_REL)
    c2 = bool(ny["nyquist_amp_rel"] < GATE_NYQUIST_AMP_REL
              and ny["nyquist_to_next"] < GATE_NYQUIST_TO_NEXT)
    return {"odd_even_rel": oe, "nyquist_amp_rel": ny["nyquist_amp_rel"],
            "nyquist_to_next": ny["nyquist_to_next"], "c1": c1, "c2": c2,
            "trip": bool(not (c1 and c2))}


def detrend_window(x: Sequence[float]) -> list[float]:
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n < 2:
        return a.tolist()
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x0 = a - a.mean()
    denom = float(np.dot(t, t))
    slope = float(np.dot(t, x0) / denom) if denom > 0.0 else 0.0
    return (a - slope * t).tolist()


def window_verdict_worst(x: Sequence[float]) -> dict:
    """c1 = worst of raw and mean-preserving-detrended odd/even; c2 raw (detrended inside)."""
    oe_raw = odd_even_rel(x)
    oe_det = odd_even_rel(detrend_window(x))
    oe_worst = max(oe_raw, oe_det)
    ny = nyquist(x)
    c1 = bool(oe_worst < GATE_ODD_EVEN_REL)
    c2 = bool(ny["nyquist_amp_rel"] < GATE_NYQUIST_AMP_REL
              and ny["nyquist_to_next"] < GATE_NYQUIST_TO_NEXT)
    return {"odd_even_rel_raw": oe_raw, "odd_even_rel_detrended": oe_det,
            "odd_even_rel_worst": oe_worst, "nyquist_amp_rel": ny["nyquist_amp_rel"],
            "nyquist_to_next": ny["nyquist_to_next"], "c1": c1, "c2": c2,
            "trip": bool(not (c1 and c2))}


# --------------------------------------------------------------------------- #
# the two rules
# --------------------------------------------------------------------------- #
def implemented_rule(ke: list[float], ft: float) -> dict:
    n = len(ke)
    full = window_c1_c2(ke)
    late = window_c1_c2(ke[n // 2:])
    sustained = bool(ft and n >= 2.0 * ft - 1e-9)
    pass_ = bool(full["c1"] and full["c2"] and late["c1"] and late["c2"] and sustained)
    return {"pass": pass_, "sustained": sustained,
            "full_odd_even_rel": full["odd_even_rel"],
            "late_odd_even_rel": late["odd_even_rel"],
            "late_odd_even_rel_detrended": odd_even_rel(detrend_window(ke[n // 2:])),
            "full_c1": full["c1"], "full_c2": full["c2"],
            "late_c1": late["c1"], "late_c2": late["c2"]}


def continuity_scan(ke: list[float], widths: Sequence[int] = WIDTHS) -> dict:
    x = [float(v) for v in ke]
    n = len(x)
    out: dict[str, Any] = {"n_samples": n, "widths": {}}
    for w in widths:
        w = int(w)
        if w > n:
            out["widths"][str(w)] = {"n_windows": 0, "n_trip": 0, "first_trip_step": None}
            continue
        n_trip = 0
        first = None
        for s in range(0, n - w + 1):
            v = window_verdict_worst(x[s:s + w])
            if v["trip"]:
                n_trip += 1
                if first is None:
                    first = s
        out["widths"][str(w)] = {"n_windows": n - w + 1, "n_trip": n_trip,
                                 "first_trip_step": first}
    out["pass"] = bool(all(d["n_trip"] == 0 for d in out["widths"].values()))
    return out


def job_trips(jobs: Sequence[dict], min_samples: int = JOB_MIN_SAMPLES) -> dict:
    tripped = []
    gated = 0
    for job in sorted(jobs, key=_order_key):
        s = job.get("series", {}).get("ke_roi") or []
        if len(s) < int(min_samples):
            continue
        gated += 1
        v = window_verdict_worst(s)
        if v["trip"]:
            tripped.append(str(job.get("name")))
    return {"min_samples": int(min_samples), "n_jobs": len(jobs), "n_gated": gated,
            "n_trip": len(tripped), "tripped_jobs": tripped}


def proposed_rule(ke: list[float], jobs: Sequence[dict], ft: float) -> dict:
    n = len(ke)
    finite = bool(all(math.isfinite(v) for v in ke)) if n else False
    scale_ok = bool(finite and n > 0 and float(np.mean(np.abs(ke))) > 0.0)
    span_ok = bool(ft and n >= 2.0 * float(ft) - 1e-9)
    cont = continuity_scan(ke)
    jt = job_trips(jobs)
    pass_ = bool(finite and scale_ok and span_ok and cont["pass"] and jt["n_trip"] == 0)
    return {"pass": pass_, "continuity_pass": cont["pass"], "job_n_trip": jt["n_trip"],
            "continuity": cont, "jobs": jt, "finite": finite, "scale_ok": scale_ok,
            "span_ok": span_ok}


# --------------------------------------------------------------------------- #
def load_arm(docs: Path, arm: str) -> tuple[list[dict], float]:
    fs = sorted(glob.glob(str(docs / f"SP1_data/D1_{arm}_j*.json")))
    jobs = [json.load(open(f, encoding="utf-8")) for f in fs]
    cfg = jobs[-1]["configuration"]
    return jobs, float(cfg["flow_through_steps"])


def replay(docs: Path) -> dict:
    rep: dict[str, Any] = {"arms": {}, "widths": list(WIDTHS)}
    for arm in ARMS:
        jobs, ft = load_arm(docs, arm)
        ke, rows = stitch_ke(jobs)
        impl = implemented_rule(ke, ft)
        prop = proposed_rule(ke, jobs, ft)
        rep["arms"][arm] = {
            "n_jobs": len(jobs), "stitched_steps": len(ke),
            "implemented_pass": impl["pass"], "proposed_pass": prop["pass"],
            "flip": bool(impl["pass"] and not prop["pass"]),
            "implemented": impl, "proposed": prop,
        }
    rep["lane_decision"] = {
        "implemented": "PASS" if all(rep["arms"][a]["implemented_pass"] for a in ARMS) else "FAIL",
        "proposed": "PASS" if all(rep["arms"][a]["proposed_pass"] for a in ARMS) else "FAIL",
    }
    return rep


if __name__ == "__main__":
    import sys
    docs = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/suboff_accuracy")
    rep = replay(docs)
    for arm in ARMS:
        a = rep["arms"][arm]
        print(f"{arm}: steps={a['stitched_steps']} impl={a['implemented_pass']} "
              f"prop={a['proposed_pass']} flip={a['flip']}")
        c = a["proposed"]["continuity"]["widths"]
        print("   cont trips:", {w: d["n_trip"] for w, d in c.items()},
              "job_trips:", a["proposed"]["jobs"]["n_trip"])
    print("lane:", rep["lane_decision"])

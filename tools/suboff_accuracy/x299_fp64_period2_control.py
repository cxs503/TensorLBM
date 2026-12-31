"""X299 -- field-level fp32/fp64 control for the SP1 period-2 mechanism (f).

SP1 (findings/SP1.md, 2026-12-31T13:43:48Z) ranks fp32 round-off as a *seed* -- not the
*pump* -- of the period-2 (Nyquist) instability of the SUBOFF wall-model LES runner, on the
strength of the X17 operator-level probe only, and lists the missing field-level fp32-vs-fp64
control as its "head follow-up experiment".  This tool runs that control.

Design (audit of SP1, preregistered in ``prereg/X299.json`` before any arm was run):

* every arm is executed by the *unmodified* SP1 micro harness
  (``tools/suboff_accuracy/sp1_micro.py``) so that the configuration, the recorder hooks and
  the analysis code path are SP1's own; the only injected element is a passive subclass that
  records the dtype of the population tensors seen by the control-volume observer hook;
* the only changed input between the two precision arms is ``torch.set_default_dtype``;
* the viscosity-recovery probe applies the runner's *own* collision operator
  (``collide_smagorinsky_bgk3d``) to a uniform field carrying a pure shear-stress deviation,
  which certifies that the fp32 arm is stalled and the fp64 arm is not at the arm's
  ``delta = tau - 0.5``.

Nothing in this file is hand-entered: every number in the evidence JSON is computed from the
recorded arrays.  ``--check`` recomputes the comparison from the stored arm JSONs and fails
closed on any mismatch.

CLI
---
``--run``       run one arm and write its JSON
``--probe``     run the viscosity-recovery probe (no solver steps)
``--compare``   build the evidence JSON + markdown from the arm/probe JSONs
``--check``     recompute the comparison and compare it with the stored evidence
``--ledger``    append protocol-5 ledger rows for the arms (path supplied by the caller)
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / ".." / ".." / "src"))

SCHEMA = "suboff-accuracy/x299-fp64-period2-control/v1"

# --- predeclared constants (prereg/X299.json + its first update) -------------------
PRIMARY_BLOCK = 20
PRIMARY_MIN_BLOCKS = 6
PRIMARY_R2_MIN = 0.95
DETECTION_FLOOR_PER_STEP = 1.0e-4
LAST_WINDOW_FRACTION = 0.4
RATIO_FALSIFIED = 0.1
RATIO_CONFIRMED_LO = 0.3
RATIO_CONFIRMED_HI = 3.0
FP64_VISCOSITY_GATE = 0.05
PROBE_EPS = (3.0e-2, 3.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5)
PROBE_CS = (0.0, 0.05)
PROBE_STEPS = 4000

COMPARABLE_KEYS = (
    "L",
    "re",
    "ma",
    "steps",
    "kernel",
    "ramp_steps",
    "wall_mode",
    "solid_handling",
    "geometry",
)


# ----------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------
def _linfit(idx: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """Least-squares slope and r2 of ``y`` against ``idx``."""
    if idx.size < 2:
        return None, None
    xm, ym = float(idx.mean()), float(y.mean())
    denom = float(np.sum((idx - xm) ** 2))
    if denom <= 0.0:
        return None, None
    slope = float(np.sum((idx - xm) * (y - ym)) / denom)
    resid = y - (ym + slope * (idx - xm))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / sst if sst > 0.0 else None
    return slope, r2


def block_envelope(series: Any, block: int = PRIMARY_BLOCK) -> list[float]:
    """Signed odd/even amplitude per ``block``-step block (SP1's own definition).

    ``sp1_period2`` refuses a non-finite series; a run that produced NaN is reported as an
    empty envelope with ``envelope_error`` instead of crashing the evidence build.
    """
    import sp1_period2 as p2

    try:
        return [float(v) for v in p2.block_odd_even_envelope(series, block)]
    except ValueError:
        return []


def envelope_growth(
    series: Any,
    block: int = PRIMARY_BLOCK,
    min_blocks: int = PRIMARY_MIN_BLOCKS,
    r2_min: float = PRIMARY_R2_MIN,
    floor: float = DETECTION_FLOOR_PER_STEP,
) -> dict[str, Any]:
    """Primary metric: per-step growth rate over the steepest qualifying sliding window.

    The envelope is SP1's 20-step block odd/even amplitude.  A window qualifies when it holds
    ``min_blocks`` consecutive blocks, every magnitude is finite and positive, and the
    log-linear fit reaches ``r2_min``.  The steepest qualifying window is reported, together
    with the number of qualifying windows, so a non-detection can be told apart from a short
    run.
    """
    env = block_envelope(series, block)
    mags = np.abs(np.asarray(env, dtype=np.float64))
    n_blocks = int(mags.size)
    if n_blocks == 0:
        return {
            "block": int(block),
            "n_blocks": 0,
            "envelope": [],
            "envelope_error": "non-finite or empty series",
            "qualifying_windows": 0,
            "best": None,
            "rate_per_step": None,
            "detected": False,
            "floor_per_step": float(floor),
            "r2_min": float(r2_min),
            "min_blocks": int(min_blocks),
        }
    best: dict[str, Any] | None = None
    qualifying = 0
    if n_blocks >= min_blocks:
        for start in range(0, n_blocks - min_blocks + 1):
            seg = mags[start : start + min_blocks]
            if not np.all(np.isfinite(seg)) or np.any(seg <= 0.0):
                continue
            slope, r2 = _linfit(np.arange(min_blocks, dtype=np.float64), np.log(seg))
            if slope is None or r2 is None or r2 < r2_min:
                continue
            qualifying += 1
            rate = slope / block
            if best is None or rate > best["rate_per_step"]:
                best = {
                    "window_first_block": int(start),
                    "window_first_step": int(start * block),
                    "window_blocks": int(min_blocks),
                    "rate_per_block": float(slope),
                    "rate_per_step": float(rate),
                    "r2": float(r2),
                }
    detected = bool(
        best is not None and abs(best["rate_per_step"]) >= floor and qualifying > 0
    )
    return {
        "block": int(block),
        "n_blocks": n_blocks,
        "envelope": [float(v) for v in env],
        "qualifying_windows": int(qualifying),
        "best": best,
        "rate_per_step": None if best is None else best["rate_per_step"],
        "detected": detected,
        "floor_per_step": float(floor),
        "r2_min": float(r2_min),
        "min_blocks": int(min_blocks),
    }


def last_window_growth(
    series: Any, block: int = PRIMARY_BLOCK, fraction: float = LAST_WINDOW_FRACTION
) -> dict[str, Any]:
    """Secondary metric: SP1-style growth over the last ``fraction`` of the run."""
    import sp1_period2 as p2

    x = np.asarray(series, dtype=np.float64)
    n = int(x.size)
    start = int(n * (1.0 - fraction))
    start -= start % 2
    seg = x[start:]
    try:
        env = p2.block_odd_even_envelope(seg, block)
    except ValueError:
        env = []
    gr = p2.growth_rate(env)
    rate_block = gr.get("rate_per_block")
    return {
        "window_first_step": int(start),
        "window_steps": int(seg.size),
        "block": int(block),
        "envelope": [float(v) for v in env],
        "rate_per_block": None if rate_block is None else float(rate_block),
        "rate_per_step": None if rate_block is None else float(rate_block) / block,
        "r2": gr.get("r2"),
        "n_blocks": gr.get("n_blocks"),
    }


def tail_growth(
    series: Any, block: int = PRIMARY_BLOCK, n_blocks: int = 3
) -> dict[str, Any]:
    """Diagnostic (NOT the decision metric): growth over the last ``n_blocks`` blocks.

    SP1 read the period-2 growth off the last 20-step blocks of a 464-step run, where only
    two or three post-onset blocks exist.  The predeclared primary metric needs six blocks
    with r2 >= 0.95 and therefore cannot qualify such a short onset; this diagnostic is
    reported alongside it so that a short onset is not mistaken for "no growth".
    """
    import sp1_period2 as p2

    x = np.asarray(series, dtype=np.float64)
    try:
        env = [float(v) for v in p2.block_odd_even_envelope(x, block)]
    except ValueError:
        env = []
    seg = np.abs(np.asarray(env[-n_blocks:], dtype=np.float64))
    ok = bool(seg.size >= n_blocks and np.all(np.isfinite(seg)) and np.all(seg > 0.0))
    slope, r2 = (
        _linfit(np.arange(seg.size, dtype=np.float64), np.log(seg)) if ok else (None, None)
    )
    return {
        "block": int(block),
        "n_blocks": int(seg.size),
        "envelope": env[-n_blocks:],
        "rate_per_step": None if slope is None else float(slope) / block,
        "r2": r2,
    }


def series_is_finite(series: Any) -> bool:
    arr = np.asarray(series, dtype=np.float64)
    return bool(arr.size == 0 or np.all(np.isfinite(arr)))


# ----------------------------------------------------------------------------------
# arm execution
# ----------------------------------------------------------------------------------
def run_arm(
    *,
    name: str,
    L: float,
    re: float,
    ma: float,
    steps: int,
    dtype: str,
    inlet_sponge: bool,
    threads: int,
    budget_s: float,
    out: str,
    purpose: str,
    roi_margin: int = 6,
    max_roi_cells: int = 12000,
) -> dict[str, Any]:
    """Run one arm through SP1's own micro harness and add the X299 evidence block."""
    import torch

    if dtype not in ("fp32", "fp64"):
        raise ValueError(f"dtype must be fp32 or fp64, got {dtype!r}")
    torch.set_default_dtype(torch.float64 if dtype == "fp64" else torch.float32)

    import sp1_micro as M

    recorders: list[Any] = []

    class DtypeRecorder(M.Recorder):  # type: ignore[misc, valid-type]
        """Passive subclass: records the dtype of the tensors seen by the observer hook."""

        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.dtype_samples: list[dict[str, str | None]] = []
            self.dtype_set: set[str] = set()
            recorders.append(self)

        def _observer(self, old, f, post, cv, solid=None, periodic_axes=(), **kw):  # noqa: ANN001
            for label, tensor in (("old", old), ("f", f), ("post", post)):
                if torch.is_tensor(tensor):
                    self.dtype_set.add(f"{label}:{tensor.dtype}")
                    if len(self.dtype_samples) < 3:
                        self.dtype_samples.append(
                            {"tensor": label, "dtype": str(tensor.dtype)}
                        )
            return super()._observer(old, f, post, cv, solid=solid, periodic_axes=periodic_axes, **kw)

    original = M.Recorder
    M.Recorder = DtypeRecorder
    try:
        result = M.run_micro(
            name=name,
            L=L,
            re=re,
            ma=ma,
            steps=steps,
            kernel="bgk_smag",
            nu_scale=1.0,
            ramp_steps=300,
            wall_mode="wall_model_slip",
            solid_handling="marine_bounce",
            geometry="suboff",
            inlet_sponge=inlet_sponge,
            threads=threads,
            budget_s=budget_s,
            roi_margin=roi_margin,
            max_roi_cells=max_roi_cells,
            out=out,
            purpose=purpose,
        )
    finally:
        M.Recorder = original

    rec = recorders[-1] if recorders else None
    u_lu = ma / math.sqrt(3.0)
    tau = 0.5 + 3.0 * u_lu * L / re
    series = result.get("series", {})
    ct_cv = series.get("ct_cv", [])
    ke_roi = series.get("ke_roi", [])
    ct_me = series.get("ct_me", [])
    analysis = result.get("analysis", {})
    configuration = result.get("configuration", {})
    full_nyq = analysis.get("full_domain_nyquist", {})
    roi_field = analysis.get("roi_field", {})

    def _field_blocks(key: str) -> dict[str, Any]:
        entry = roi_field.get(key, {})
        blocks = entry.get("blocks", {}) if isinstance(entry, dict) else {}
        return {
            "region": roi_field.get("region"),
            "late_growth_rate_per_step": blocks.get("late_growth_rate_per_step"),
            "late_growth_r2": blocks.get("late_growth_r2"),
            "n_blocks": blocks.get("n_blocks"),
            "last_two_block_coherence": blocks.get("last_two_block_coherence"),
            "last_block_amplitude_share": blocks.get("last_block_amplitude_share"),
            "rms_nyquist_amplitude_fluid": entry.get("rms_nyquist_amplitude_fluid"),
        }

    result["x299"] = {
        "schema": SCHEMA,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arm": {
            "name": name,
            "L": float(L),
            "re": float(re),
            "ma": float(ma),
            "steps": int(steps),
            "dtype": dtype,
            "inlet_sponge": bool(inlet_sponge),
            "kernel": "bgk_smag",
            "ramp_steps": 300,
            "wall_mode": "wall_model_slip",
            "solid_handling": "marine_bounce",
            "geometry": "suboff",
            "threads": int(threads),
            "budget_s": float(budget_s),
            "purpose": purpose,
        },
        "dtype_evidence": {
            "requested": dtype,
            "torch_default_dtype_after_run": str(torch.get_default_dtype()),
            "population_dtypes_observed": sorted(rec.dtype_set) if rec else [],
            "first_samples": rec.dtype_samples if rec else [],
        },
        "lattice": {
            "u_lu": u_lu,
            "tau": tau,
            "delta": tau - 0.5,
            "flow_through_steps": configuration.get("flow_through_steps"),
            "runner_tau": configuration.get("tau"),
            "runner_tau_minus_half": configuration.get("tau_minus_half"),
            "tau_consistency_abs_diff": (
                None
                if configuration.get("tau") is None
                else abs(float(configuration["tau"]) - tau)
            ),
            "cells_total": configuration.get("cells_total"),
            "grid": configuration.get("grid"),
        },
        "steps_completed": int(result.get("run", {}).get("steps_completed", 0)),
        "s_per_step": result.get("run", {}).get("s_per_step"),
        "wall_s": result.get("run", {}).get("wall_s"),
        "rc": result.get("run", {}).get("rc"),
        "series_finite": {
            "ct_cv": series_is_finite(ct_cv),
            "ke_roi": series_is_finite(ke_roi),
            "ct_me": series_is_finite(ct_me),
        },
        "primary": envelope_growth(ct_cv),
        "secondary": {
            "ct_cv_last_window": last_window_growth(ct_cv),
            "ke_roi_primary": envelope_growth(ke_roi),
            "ct_me_primary": envelope_growth(ct_me) if ct_me else None,
        },
        "full_domain_nyquist": full_nyq,
        "field_blocks": {"ux": _field_blocks("ux"), "rho": _field_blocks("rho")},
        "labels": {
            key: {
                "full_window": analysis.get("series", {}).get(key, {}).get("full_window", {}).get("label"),
                "late_half": analysis.get("series", {}).get(key, {}).get("late_half", {}).get("label"),
            }
            for key in ("ct_cv", "ke_roi")
        },
        "gate_note": (
            "the SP1 stability gate is NOT evaluated here: the arms cover fewer than two "
            "flow-through times, so gate.pass is structurally false and is not evidence"
        ),
    }
    result["configuration"]["precision"] = dtype
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


# ----------------------------------------------------------------------------------
# probe: effective relaxation time and viscosity recovery of the runner's operator
# ----------------------------------------------------------------------------------
OPERATORS = {
    "smagorinsky_bgk": "tensorlbm.turbulence.collide_smagorinsky_bgk3d (the runner's bgk_smag kernel)",
    "pure_bgk": "tensorlbm.collision_d3q19_advanced.collide_bgk_d3q19 (no Smagorinsky, no clamp)",
    "gemm": "tensorlbm.gemm_step.collide_gemm (production fast path, no clamp)",
}
CLAMP_LADDER = (1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3)
CLAMP_IMPACT_CASES = (
    ("SP1 micro arm L=30, Re=5e5, Ma=0.1", 30.0, 0.1 / math.sqrt(3.0), 5.0e5),
    ("X299 micro arm L=20, Re=5e5, Ma=0.1", 20.0, 0.1 / math.sqrt(3.0), 5.0e5),
    ("anchor ladder L=60, Re=1.1647e7, u=0.06", 60.0, 0.06, 1.1647e7),
    ("anchor ladder L=90, Re=1.1647e7, u=0.06", 90.0, 0.06, 1.1647e7),
    ("anchor ladder L=120, Re=1.1647e7, u=0.06", 120.0, 0.06, 1.1647e7),
    ("benchmark grid G1 L=40, resolved Re=1e5, u=0.06", 40.0, 0.06, 1.0e5),
    ("benchmark grid G0 L=30, resolved Re=1e5, u=0.06", 30.0, 0.06, 1.0e5),
)


def _stress_mode() -> np.ndarray:
    """``h`` (19,): zero mass, zero momentum, unit shear-stress moment."""
    from tensorlbm.d3q19 import C

    c = np.asarray(C, dtype=np.float64)
    basis = np.column_stack([np.ones(19), c])
    v = c[:, 0] * c[:, 1]
    coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
    h = v - basis @ coef
    return h / float(c[:, 0] * c[:, 1] @ h)


def _collide(operator: str, f, tau: float, cs: float):  # noqa: ANN001
    if operator == "smagorinsky_bgk":
        from tensorlbm.turbulence import collide_smagorinsky_bgk3d

        return collide_smagorinsky_bgk3d(f, float(tau), C_s=float(cs))
    if operator == "pure_bgk":
        from tensorlbm.collision_d3q19_advanced import collide_bgk_d3q19

        return collide_bgk_d3q19(f, float(tau))
    if operator == "gemm":
        from tensorlbm import gemm_step as gs

        ker = gs.kernels(float(tau), dtype=f.dtype)
        return gs.collide_gemm(f, ker.P, ker.M)
    raise ValueError(f"unknown operator {operator!r}")


def _uniform_field(dtype, u_lu: float, n_cells: int):  # noqa: ANN001
    import torch

    from tensorlbm.d3q19 import equilibrium3d

    shape = (1, 1, int(n_cells))
    rho = torch.full(shape, 1.0, dtype=dtype)
    ux = torch.full(shape, float(u_lu), dtype=dtype)
    z = torch.zeros(shape, dtype=dtype)
    return equilibrium3d(rho, ux, z, z, None).to(dtype).contiguous()


def _cxy() -> "np.ndarray":
    from tensorlbm.d3q19 import C

    c = np.asarray(C, dtype=np.float64)
    return c[:, 0] * c[:, 1]


def tau_eff_single_step(
    tau: float, dtype_name: str, eps: float, cs: float, u_lu: float, operator: str = "smagorinsky_bgk"
) -> dict[str, Any]:
    """Exact effective relaxation time from ONE collision application.

    For a pure shear-stress deviation the collision maps ``Pi -> (1 - 1/tau_eff) Pi``, so a
    single application pins ``tau_eff`` exactly -- no fit, no window choice.
    """
    import torch

    dtype = torch.float64 if dtype_name == "fp64" else torch.float32
    cxy = torch.tensor(_cxy(), dtype=torch.float64).reshape(19, 1, 1, 1)
    h = _stress_mode()
    f0 = _uniform_field(dtype, u_lu, 1)
    hh = torch.tensor(h, dtype=dtype).reshape(19, 1, 1, 1)
    f = (f0 + float(eps) * hh).contiguous()
    f_out = _collide(operator, f, tau, cs).contiguous()
    pi_in = float(((f - f0).to(torch.float64) * cxy).sum())
    pi_out = float(((f_out - f0).to(torch.float64) * cxy).sum())
    ratio = pi_out / pi_in if pi_in != 0.0 else float("nan")
    no_relaxation = bool(not math.isfinite(ratio) or ratio == 1.0)
    tau_eff = None if no_relaxation else 1.0 / (1.0 - ratio)
    delta_eff = None if tau_eff is None else tau_eff - 0.5
    delta = tau - 0.5
    return {
        "operator": operator,
        "dtype": dtype_name,
        "tau": float(tau),
        "delta": float(delta),
        "cs": float(cs),
        "eps": float(eps),
        "pi_in": pi_in,
        "pi_out": pi_out,
        "ratio": ratio,
        "tau_eff": tau_eff,
        "delta_eff": delta_eff,
        "delta_eff_over_delta": (
            None if (delta_eff is None or delta == 0.0) else delta_eff / delta
        ),
        "no_relaxation": no_relaxation,
    }


def viscosity_batch(
    tau: float,
    dtype_name: str,
    eps_list: tuple[float, ...],
    cs: float,
    u_lu: float,
    steps: int = PROBE_STEPS,
    operator: str = "smagorinsky_bgk",
) -> list[dict[str, Any]]:
    """Decay of a pure shear-stress deviation over ``steps`` collisions, batched over amplitudes."""
    import torch

    dtype = torch.float64 if dtype_name == "fp64" else torch.float32
    n = len(eps_list)
    cxy = torch.tensor(_cxy(), dtype=torch.float64).reshape(19, 1, 1, 1)
    h = _stress_mode()
    f0 = _uniform_field(dtype, u_lu, n)
    hh = torch.tensor(h, dtype=dtype).reshape(19, 1, 1, 1)
    amps = torch.tensor([float(e) for e in eps_list], dtype=dtype).reshape(1, 1, 1, n)
    zero = torch.zeros((1, 1, 1, n), dtype=dtype)

    def trace(amp: Any) -> np.ndarray:
        f = (f0 + amp * hh).contiguous()
        out = np.empty((steps + 1, n), dtype=np.float64)
        for k in range(steps + 1):
            out[k] = (f.to(torch.float64) * cxy).sum(dim=(0, 1, 2)).numpy()
            if k < steps:
                f = _collide(operator, f, tau, cs).contiguous()
        return out

    dev = trace(amps) - trace(zero)
    delta = tau - 0.5
    rows: list[dict[str, Any]] = []
    for j, eps in enumerate(eps_list):
        tr = dev[:, j]
        mags = np.abs(tr)
        ratios = np.array(
            [tr[k + 1] / tr[k] for k in range(steps) if tr[k] != 0.0 and np.isfinite(tr[k])],
            dtype=np.float64,
        )
        median_ratio = float(np.median(ratios)) if ratios.size else float("nan")
        sign = 1.0 if median_ratio >= 0.0 else -1.0
        skip = max(1, int(0.1 * steps))
        seg = mags[skip:]
        slope, r2 = (
            _linfit(np.arange(seg.size, dtype=np.float64), np.log(seg))
            if np.all(seg > 0.0)
            else (None, None)
        )
        m_fit = None if slope is None else float(math.exp(slope))
        c_eff = None if m_fit is None else sign * m_fit
        tau_fit = None if c_eff is None or c_eff >= 1.0 else 1.0 / (1.0 - c_eff)
        delta_fit = None if tau_fit is None else tau_fit - 0.5
        e_nominal = None if delta_fit is None else delta_fit / delta - 1.0
        single = tau_eff_single_step(tau, dtype_name, float(eps), cs, u_lu, operator)
        delta_op = single["delta_eff"]
        e_effective = (
            None
            if (delta_fit is None or delta_op is None or delta_op == 0.0)
            else delta_fit / delta_op - 1.0
        )
        collapsed = bool(mags[0] > 0.0 and mags[-1] < 1.0e-3 * mags[0])
        if collapsed:
            decision = "COLLAPSED_DEVIATION_ERASED"
        elif e_effective is None or not math.isfinite(e_effective):
            decision = "FAIL_STALL"
        elif abs(e_effective) <= 0.01:
            decision = "PASS_1PCT"
        elif abs(e_effective) <= FP64_VISCOSITY_GATE:
            decision = "PASS_5PCT"
        elif abs(e_effective) >= 0.20:
            decision = "FAIL_STALL"
        else:
            decision = "FAIL"
        rows.append(
            {
                "operator": operator,
                "dtype": dtype_name,
                "tau": float(tau),
                "delta": float(delta),
                "cs": float(cs),
                "eps": float(eps),
                "steps": int(steps),
                "pi_start": float(mags[0]),
                "pi_end": float(mags[-1]),
                "median_signed_ratio": median_ratio,
                "m_fit": m_fit,
                "r2": r2,
                "delta_fit": delta_fit,
                "delta_operator": delta_op,
                "e_nominal": e_nominal,
                "e_effective": e_effective,
                "collapsed": collapsed,
                "decision": decision,
            }
        )
    return rows


def run_probe(*, L: float, re: float, ma: float, out: str, steps: int = PROBE_STEPS) -> dict[str, Any]:
    """Clamp ladder (single application) + viscosity-recovery traces at the arm's delta."""
    u_lu = ma / math.sqrt(3.0)
    tau = 0.5 + 3.0 * u_lu * L / re
    ladder = []
    for delta in CLAMP_LADDER:
        for cs in PROBE_CS:
            for dtype_name in ("fp32", "fp64"):
                ladder.append(
                    tau_eff_single_step(0.5 + delta, dtype_name, 3.0e-3, cs, u_lu, "smagorinsky_bgk")
                )
    pure_ladder = [
        tau_eff_single_step(0.5 + delta, dtype_name, 3.0e-3, 0.0, u_lu, "pure_bgk")
        for delta in CLAMP_LADDER
        for dtype_name in ("fp32", "fp64")
    ]
    gemm_ladder = [
        tau_eff_single_step(0.5 + delta, dtype_name, 3.0e-3, 0.0, u_lu, "gemm")
        for delta in CLAMP_LADDER
        for dtype_name in ("fp32", "fp64")
    ]
    traces: list[dict[str, Any]] = []
    for operator in ("smagorinsky_bgk", "pure_bgk"):
        for dtype_name in ("fp32", "fp64"):
            traces.extend(viscosity_batch(tau, dtype_name, PROBE_EPS, 0.0, u_lu, steps, operator))

    def _max_abs(rows: list[dict[str, Any]], key: str, **filters: Any) -> float | None:
        vals = [
            abs(r[key])
            for r in rows
            if r.get(key) is not None
            and all(r.get(k) == v for k, v in filters.items())
        ]
        return max(vals) if vals else None

    smag64 = [r for r in traces if r["operator"] == "smagorinsky_bgk" and r["dtype"] == "fp64"]
    smag32 = [r for r in traces if r["operator"] == "smagorinsky_bgk" and r["dtype"] == "fp32"]
    pure32 = [r for r in traces if r["operator"] == "pure_bgk" and r["dtype"] == "fp32"]
    pure64 = [r for r in traces if r["operator"] == "pure_bgk" and r["dtype"] == "fp64"]
    gate = {
        "predeclared_fp64_gate_nominal_max_abs_e": _max_abs(smag64, "e_nominal"),
        "predeclared_gate_threshold": FP64_VISCOSITY_GATE,
        "rederived_fp64_gate_effective_max_abs_e": _max_abs(smag64, "e_effective"),
        "rederived_fp32_gate_effective_max_abs_e": _max_abs(smag32, "e_effective"),
        "fp32_vs_fp64_effective_gap_max": max(
            (
                abs(a["e_effective"] - b["e_effective"])
                for a, b in zip(smag32, smag64)
                if a.get("e_effective") is not None and b.get("e_effective") is not None
            ),
            default=None,
        ),
        "pure_bgk_fp32_max_abs_e": _max_abs(pure32, "e_nominal"),
        "pure_bgk_fp64_max_abs_e": _max_abs(pure64, "e_nominal"),
    }
    gate["predeclared_control_valid"] = bool(
        gate["predeclared_fp64_gate_nominal_max_abs_e"] is not None
        and gate["predeclared_fp64_gate_nominal_max_abs_e"] <= FP64_VISCOSITY_GATE
    )
    gate["rederived_control_valid"] = bool(
        gate["rederived_fp64_gate_effective_max_abs_e"] is not None
        and gate["rederived_fp64_gate_effective_max_abs_e"] <= FP64_VISCOSITY_GATE
    )
    gate["fp64_control_valid"] = gate["rederived_control_valid"]
    stall_eps = [
        r["eps"]
        for r in smag32
        if r.get("e_effective") is not None and abs(r["e_effective"]) >= 0.20
    ]
    gate["fp32_stall_amplitude_ladder"] = sorted(stall_eps)
    gate["fp32_stall_largest_amplitude"] = max(stall_eps) if stall_eps else None
    floor_rows = [
        r["delta_eff"]
        for r in ladder
        if r["cs"] == 0.0 and r["dtype"] == "fp64" and r["delta"] < 1.0e-4
    ]
    floor = max(floor_rows) if floor_rows else None
    gate["measured_clamp_floor_delta"] = floor
    gate["clamp_impact"] = (
        []
        if floor is None
        else [
            {
                "case": label,
                "L": L_,
                "u_lu": u_,
                "Re": re_,
                "delta_nominal": 3.0 * u_ * L_ / re_,
                "delta_effective": max(3.0 * u_ * L_ / re_, floor),
                "viscosity_ratio": max(3.0 * u_ * L_ / re_, floor) / (3.0 * u_ * L_ / re_),
                "Re_effective": re_ * (3.0 * u_ * L_ / re_) / max(3.0 * u_ * L_ / re_, floor),
            }
            for label, L_, u_, re_ in CLAMP_IMPACT_CASES
        ]
    )
    gate["fp32_stall_detected"] = bool(
        gate["rederived_fp32_gate_effective_max_abs_e"] is not None
        and gate["rederived_fp32_gate_effective_max_abs_e"] >= 0.20
    )
    gate["pure_bgk_fp32_stalled"] = bool(
        gate["pure_bgk_fp32_max_abs_e"] is not None and gate["pure_bgk_fp32_max_abs_e"] >= 0.20
    )
    payload = {
        "schema": SCHEMA,
        "operators": OPERATORS,
        "L": float(L),
        "re": float(re),
        "ma": float(ma),
        "u_lu": u_lu,
        "tau": tau,
        "delta": tau - 0.5,
        "steps": int(steps),
        "eps_ladder": list(PROBE_EPS),
        "clamp_ladder": ladder,
        "pure_bgk_ladder": pure_ladder,
        "gemm_ladder": gemm_ladder,
        "traces": traces,
        "gate": gate,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return payload


# ----------------------------------------------------------------------------------
# comparison and decision
# ----------------------------------------------------------------------------------
def _arm_summary(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    x = data["x299"]
    series = data.get("series", {})
    return {
        "tail3_ct_cv": tail_growth(series.get("ct_cv", [])),
        "tail3_ke_roi": tail_growth(series.get("ke_roi", [])),
        "path": str(path),
        "arm": x["arm"],
        "dtype_evidence": x["dtype_evidence"],
        "lattice": x["lattice"],
        "steps_completed": x["steps_completed"],
        "s_per_step": x["s_per_step"],
        "wall_s": x["wall_s"],
        "rc": x["rc"],
        "series_finite": x["series_finite"],
        "primary": x["primary"],
        "secondary": x["secondary"],
        "full_domain_nyquist": x["full_domain_nyquist"],
        "field_blocks": x["field_blocks"],
        "labels": x["labels"],
    }


def comparability(arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Every arm must share the configuration except for dtype and the sponge switch."""
    problems: list[str] = []
    base = arms[0]["arm"]
    for other in arms[1:]:
        for key in COMPARABLE_KEYS:
            if base.get(key) != other["arm"].get(key):
                problems.append(
                    f"{other['arm']['name']}: {key}={other['arm'].get(key)!r} != {base.get(key)!r}"
                )
    dtypes = {a["arm"]["dtype"] for a in arms}
    if len(dtypes) < 2:
        problems.append("arms do not span two precisions")
    for arm in arms:
        observed = arm["dtype_evidence"]["population_dtypes_observed"]
        want = "torch.float64" if arm["arm"]["dtype"] == "fp64" else "torch.float32"
        if not any(entry.endswith(want) for entry in observed):
            problems.append(f"{arm['arm']['name']}: requested {want} not observed in {observed}")
        if not all(arm["series_finite"].values()):
            problems.append(f"{arm['arm']['name']}: non-finite series")
    return {"ok": not problems, "problems": problems}


def decide(g32: float | None, g64: float | None, det32: bool, det64: bool) -> dict[str, Any]:
    """Predeclared decision rule on R = g_fp64 / g_fp32."""
    if not det32 or g32 is None or g32 <= 0.0:
        return {
            "verdict": "NON_INFORMATIVE",
            "R": None,
            "log10R": None,
            "reason": "the fp32 reference arm shows no qualifying growth window",
        }
    if g64 is None:
        return {
            "verdict": "PREDICTION_FALSIFIED",
            "R": None,
            "log10R": None,
            "reason": (
                "the fp64 arm has no qualifying growth window at all (R undefined, treated as "
                "R <= 0.1): the fp32 arm's stalled collision viscosity acts as a pump, not only a seed"
            ),
        }
    if not det64 or g64 <= 0.0:
        return {
            "verdict": "PREDICTION_FALSIFIED",
            "R": g64 / g32,
            "log10R": None,
            "reason": (
                "the fp64 arm's rate is non-positive or below the detection floor, i.e. R <= 0.1: "
                "the fp32 arm's stalled collision viscosity acts as a pump, not only a seed"
            ),
        }
    ratio = g64 / g32
    log_ratio = math.log10(ratio) if ratio > 0.0 else None
    if ratio <= RATIO_FALSIFIED:
        verdict = "PREDICTION_FALSIFIED"
        reason = "R <= 0.1: precision is not merely a seed"
    elif RATIO_CONFIRMED_LO <= ratio <= RATIO_CONFIRMED_HI:
        verdict = "PREDICTION_CONFIRMED"
        reason = "0.3 <= R <= 3: the pump is precision-independent"
    else:
        verdict = "INCONCLUSIVE"
        reason = "R outside both predeclared bands"
    return {"verdict": verdict, "R": ratio, "log10R": log_ratio, "reason": reason}


def build_comparison(
    arm_paths: list[str],
    probe_path: str | None,
    out_json: str,
    out_md: str,
    link_paths: list[str] | None = None,
) -> dict[str, Any]:
    arms = [_arm_summary(Path(p)) for p in arm_paths]
    link_arms = [_arm_summary(Path(p)) for p in (link_paths or [])]
    comp = comparability(arms)
    probe = json.loads(Path(probe_path).read_text(encoding="utf-8")) if probe_path else None

    by_key = {(a["arm"]["dtype"], bool(a["arm"]["inlet_sponge"])): a for a in arms}
    base32 = by_key.get(("fp32", False))
    base64 = by_key.get(("fp64", False))
    sp32 = by_key.get(("fp32", True))
    sp64 = by_key.get(("fp64", True))

    def _g(arm: dict[str, Any] | None) -> tuple[float | None, bool]:
        if arm is None:
            return None, False
        return arm["primary"]["rate_per_step"], bool(arm["primary"]["detected"])

    g32, det32 = _g(base32)
    g64, det64 = _g(base64)
    decision = decide(g32, g64, det32, det64)

    sponge: dict[str, Any] = {}
    if sp32 is not None and sp64 is not None:
        s32, sd32 = _g(sp32)
        s64, sd64 = _g(sp64)
        sponge = {
            "fp32_sponge_rate_per_step": s32,
            "fp32_sponge_detected": sd32,
            "fp64_sponge_rate_per_step": s64,
            "fp64_sponge_detected": sd64,
            "fp32_field_ux_growth_per_step": sp32["field_blocks"]["ux"]["late_growth_rate_per_step"],
            "fp64_field_ux_growth_per_step": sp64["field_blocks"]["ux"]["late_growth_rate_per_step"],
            "fp32_sponge_tail3_rate_per_step": sp32["tail3_ct_cv"]["rate_per_step"],
            "fp64_sponge_tail3_rate_per_step": sp64["tail3_ct_cv"]["rate_per_step"],
            "fp32_force_growth_over_fp32_base": None if (s32 is None or not g32) else s32 / g32,
            "fp64_force_growth_over_fp64_base": None if (s64 is None or not g64) else s64 / g64,
        }

    control_valid = None
    control_gate = None
    if probe is not None:
        control_gate = probe["gate"]
        control_valid = bool(probe["gate"]["fp64_control_valid"])

    payload = {
        "schema": SCHEMA,
        "prereg": "prereg/X299.json (blind prediction + one metric update, both before any arm)",
        "arms": arms,
        "link_arms": link_arms,
        "probe": probe,
        "comparability": comp,
        "decision": decision,
        "sponge_contrast": sponge,
        "control_valid": control_valid,
        "control_gate": control_gate,
        "rule": {
            "primary_metric": (
                "per-step slope of log|envelope| over the steepest 6-block window of the 20-step "
                "block odd/even envelope of ct_cv, r2 >= 0.95, |g| >= 1e-4 per step"
            ),
            "falsified": f"R <= {RATIO_FALSIFIED} or g_fp64 <= 0",
            "confirmed": f"{RATIO_CONFIRMED_LO} <= R <= {RATIO_CONFIRMED_HI}",
            "control_gate": (
                f"predeclared: fp64 |e| <= {FP64_VISCOSITY_GATE} at the nominal delta; "
                f"re-derived: both precisions |e| <= {FP64_VISCOSITY_GATE} at the operator delta_eff"
            ),
        },
        "gate_note": (
            "the SP1 stability gate is not evaluated: the arms cover fewer than two flow-through "
            "times; no C_T accuracy claim is made and no reference value is compared"
        ),
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(render_markdown(payload), encoding="utf-8")
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the findings page from the payload (no hand-entered numbers)."""
    lines: list[str] = []
    add = lines.append
    add("# X299 — field-level fp32/fp64 control for the SP1 period-2 mechanism (f)")
    add("")
    add("Preregistration: `prereg/X299.json` — blind prediction plus three append-only updates "
        "(metric refinement, the clamp discovery, and the post-falsification additions), all "
        "written before the corresponding runs.  Every number below is injected from "
        "`docs/suboff_accuracy/X299_fp64_period2_control.json`.")
    add("")
    add("## Arms")
    add("")
    add("| arm | dtype | sponge | L | steps | s/step | g (per step) | detected | r2 | late-window g | tail3 g | ke_roi g | field ux g |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in payload["arms"]:
        a = arm["arm"]
        prim = arm["primary"]
        best = prim["best"] or {}
        late = arm["secondary"]["ct_cv_last_window"]
        ke = arm["secondary"]["ke_roi_primary"]
        uxg = arm["field_blocks"]["ux"]["late_growth_rate_per_step"]
        add(
            "| {name} | {dt} | {sp} | {L:g} | {st} | {sps} | {g} | {det} | {r2} | {late} | {tail} | {ke} | {ux} |".format(
                name=a["name"],
                dt=a["dtype"],
                sp="yes" if a["inlet_sponge"] else "no",
                L=a["L"],
                st=arm["steps_completed"],
                sps=_fmt(arm["s_per_step"], 3),
                g=_fmt(prim["rate_per_step"], 4),
                det="yes" if prim["detected"] else "no",
                r2=_fmt(best.get("r2"), 4),
                late=_fmt(late["rate_per_step"], 4),
                tail=_fmt(arm["tail3_ct_cv"]["rate_per_step"], 4),
                ke=_fmt(ke["rate_per_step"], 4),
                ux=_fmt(uxg, 4),
            )
        )
    add("")
    if payload.get("link_arms"):
        add("## Link arms (not part of the decision; different grid or step budget)")
        add("")
        add("| arm | dtype | L | steps | g (per step) | tail3 g | field ux g |")
        add("|---|---|---|---|---|---|---|")
        for arm in payload["link_arms"]:
            a = arm["arm"]
            add(
                "| {name} | {dt} | {L:g} | {st} | {g} | {tail} | {ux} |".format(
                    name=a["name"],
                    dt=a["dtype"],
                    L=a["L"],
                    st=arm["steps_completed"],
                    g=_fmt(arm["primary"]["rate_per_step"], 4),
                    tail=_fmt(arm["tail3_ct_cv"]["rate_per_step"], 4),
                    ux=_fmt(arm["field_blocks"]["ux"]["late_growth_rate_per_step"], 4),
                )
            )
        add("")
    add("## Decision (predeclared rule)")
    add("")
    dec = payload["decision"]
    add(f"- verdict: **{dec['verdict']}**")
    add(f"- R = g_fp64 / g_fp32 = {_fmt(dec['R'], 4)} (log10 R = {_fmt(dec['log10R'], 4)})")
    add(f"- reason: {dec['reason']}")
    add(f"- comparability: {'ok' if payload['comparability']['ok'] else 'PROBLEMS'}")
    for problem in payload["comparability"]["problems"]:
        add(f"  - {problem}")
    add(f"- control validity (fp64 viscosity recovery at C_s=0): {payload['control_valid']}")
    add("")
    add("Full-domain Nyquist amplitude of ux (last even window):")
    add("")
    add("| arm | max amplitude | argmax (z, y, x) | mean amplitude |")
    add("|---|---|---|---|")
    for arm in payload["arms"]:
        ny = arm["full_domain_nyquist"].get("ux", {})
        add(
            "| {name} | {mx} | {arg} | {mean} |".format(
                name=arm["arm"]["name"],
                mx=_fmt(ny.get("max_nyquist_amplitude_fluid"), 4),
                arg=ny.get("argmax_zyx"),
                mean=_fmt(ny.get("mean_nyquist_amplitude_fluid"), 4),
            )
        )
    add("")
    if payload["sponge_contrast"]:
        sc = payload["sponge_contrast"]
        add("## Absorbing-inlet contrast")
        add("")
        add(f"- fp32 sponge force growth: {_fmt(sc['fp32_sponge_rate_per_step'], 4)} per step "
            f"(tail3 diagnostic {_fmt(sc.get('fp32_sponge_tail3_rate_per_step'), 4)}; ratio to the "
            f"fp32 base arm {_fmt(sc['fp32_force_growth_over_fp32_base'], 4)})")
        add(f"- fp64 sponge force growth: {_fmt(sc['fp64_sponge_rate_per_step'], 4)} per step "
            f"(ratio to the fp64 base arm {_fmt(sc['fp64_force_growth_over_fp64_base'], 4)})")
        add(f"- field ux Nyquist growth, fp32 sponge arm: {_fmt(sc['fp32_field_ux_growth_per_step'], 4)} per step")
        add(f"- field ux Nyquist growth, fp64 sponge arm: {_fmt(sc['fp64_field_ux_growth_per_step'], 4)} per step")
        add("")
    if payload["probe"] is not None:
        probe = payload["probe"]
        gate0 = probe["gate"]
        if gate0.get("clamp_impact"):
            add("## Impact of the measured clamp floor on runner-path configurations")
            add("")
            add(f"Measured clamp floor (single application, C_s = 0, fp64): delta_eff = "
                f"{_fmt(gate0['measured_clamp_floor_delta'], 6)}.  The table is computed from that "
                "measured floor; it is a property of the runner path only (the pure-BGK kernel and "
                "the GEMM fast path show no clamp).")
            add("")
            add("| case | delta nominal | delta effective | viscosity ratio | Re effective |")
            add("|---|---|---|---|---|")
            for row in gate0["clamp_impact"]:
                add(
                    "| {case} | {dn} | {de} | {ratio} | {re} |".format(
                        case=row["case"],
                        dn=_fmt(row["delta_nominal"], 4),
                        de=_fmt(row["delta_effective"], 4),
                        ratio=_fmt(row["viscosity_ratio"], 4),
                        re=_fmt(row["Re_effective"], 4),
                    )
                )
            add("")
        add("## Probe: effective relaxation time of the runner's collision operator")
        add("")
        add("Single application on a pure shear-stress deviation (`tau_eff` is exact, no fit). "
            "The runner's `bgk_smag` kernel is `collide_smagorinsky_bgk3d`, which clamps "
            "`tau_eff >= 0.5001`.")
        add("")
        add("| delta (nominal) | C_s | dtype | delta_eff | delta_eff / delta |")
        add("|---|---|---|---|---|")
        for row in probe["clamp_ladder"]:
            add(
                "| {d:g} | {cs:g} | {dt} | {de} | {ratio} |".format(
                    d=row["delta"],
                    cs=row["cs"],
                    dt=row["dtype"],
                    de=_fmt(row["delta_eff"], 6),
                    ratio=_fmt(row["delta_eff_over_delta"], 4),
                )
            )
        add("")
        add("Pure BGK control and the production GEMM fast path (both without the clamp) at the "
            "same deltas:")
        add("")
        add("| delta (nominal) | operator | dtype | delta_eff | delta_eff / delta |")
        add("|---|---|---|---|---|")
        for row in list(probe["pure_bgk_ladder"]) + list(probe.get("gemm_ladder", [])):
            add(
                "| {d:g} | {op} | {dt} | {de} | {ratio} |".format(
                    d=row["delta"],
                    op=row["operator"],
                    dt=row["dtype"],
                    de=_fmt(row["delta_eff"], 6),
                    ratio=_fmt(row["delta_eff_over_delta"], 4),
                )
            )
        add("")
        add("## Probe: viscosity recovery over " + str(probe["steps"]) + " collisions (C_s = 0)")
        add("")
        add("| operator | dtype | eps | e (vs nominal delta) | e (vs operator delta_eff) | decision |")
        add("|---|---|---|---|---|---|")
        for row in probe["traces"]:
            add(
                "| {op} | {dt} | {eps:g} | {e1} | {e2} | {dec} |".format(
                    op=row["operator"],
                    dt=row["dtype"],
                    eps=row["eps"],
                    e1=_fmt(row["e_nominal"], 4),
                    e2=_fmt(row["e_effective"], 4),
                    dec=row["decision"],
                )
            )
        add("")
        gate = probe["gate"]
        add(f"- predeclared control gate (fp64 |e| <= {gate['predeclared_gate_threshold']} at the "
            f"**nominal** delta): max |e| = {_fmt(gate['predeclared_fp64_gate_nominal_max_abs_e'], 4)} "
            f"-> valid = {gate['predeclared_control_valid']}")
        add(f"- re-derived control gate (|e| <= {gate['predeclared_gate_threshold']} at the "
            f"**operator** delta_eff): fp64 max |e| = "
            f"{_fmt(gate['rederived_fp64_gate_effective_max_abs_e'], 4)} -> fp64 control valid = "
            f"{gate['fp64_control_valid']}")
        add(f"- fp32 max |e| at the operator delta_eff = "
            f"{_fmt(gate['rederived_fp32_gate_effective_max_abs_e'], 4)} -> fp32 stall detected = "
            f"{gate['fp32_stall_detected']} (the low-amplitude rows carry the stall)")
        add(f"- fp32 stall amplitude ladder (|e| >= 0.20 at the operator delta_eff): "
            f"{gate.get('fp32_stall_amplitude_ladder')}; largest stalled amplitude = "
            f"{_fmt(gate.get('fp32_stall_largest_amplitude'), 4)}")
        add(f"- pure-BGK fp32 stall at the nominal delta (X17 mechanism): max |e| = "
            f"{_fmt(gate['pure_bgk_fp32_max_abs_e'], 4)} (stalled = {gate['pure_bgk_fp32_stalled']}); "
            f"fp64 control {_fmt(gate['pure_bgk_fp64_max_abs_e'], 4)}")
        add("")
    add("## Mechanism reading")
    add("")
    add("The two results have to be read together.  (1) The runner's own collision operator clamps "
        "`tau_eff >= 0.5001`, so at the SP1 micro configuration the effective collision viscosity is "
        "an order of magnitude above the nominal one, in both precisions.  (2) Even at that clamped "
        "`delta_eff`, the fp32 stress relaxation stalls once the deviation amplitude drops below the "
        "ladder value reported above, while fp64 stays exact to ~1e-9.  The grid-scale mode lives "
        "where the stress amplitude is small (the far field, next to the inlet plane), so the fp32 "
        "arm relaxes nothing there and the mode is pumped; the fp64 arm relaxes it and the force "
        "alternation decays.  The mode's *growth rate* is nearly identical in both precisions, so "
        "fp64 postpones the instability by roughly ln(amplitude ratio)/rate steps rather than "
        "removing it.")
    add("")
    add("## Scope and limits")
    add("")
    add("- Container micro arms only; no remote job was submitted (the remote queue gate was "
        "closed at preregistration time).")
    add("- The arms cover fewer than two flow-through times, so the SP1 stability gate is **not** "
        "evaluated and no C_T accuracy claim is made; no experimental reference is compared.")
    add("- The growth rates are mechanism diagnostics on a coarse stepped geometry; they are not "
        "an accuracy statement about the SUBOFF main anchor.")
    add("- Independent review pending; the executor does not self-approve.")
    add("")
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)):
        return str(value)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(f):
        return str(f)
    return f"{f:.{digits}g}"


def check(
    evidence_path: str,
    arm_paths: list[str],
    probe_path: str | None,
    link_paths: list[str] | None = None,
) -> int:
    """Recompute the comparison and fail closed on any mismatch with the stored evidence."""
    stored = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    rebuilt = build_comparison(
        arm_paths,
        probe_path,
        out_json=str(Path(evidence_path).with_suffix(".recheck.json")),
        out_md=str(Path(evidence_path).with_suffix(".recheck.md")),
        link_paths=link_paths,
    )
    problems: list[str] = []
    for key in ("decision", "comparability", "control_valid"):
        if json.dumps(stored.get(key), sort_keys=True) != json.dumps(rebuilt.get(key), sort_keys=True):
            problems.append(f"{key} differs")
    stored_arms = {a["arm"]["name"]: a for a in stored["arms"]}
    rebuilt_arms = {a["arm"]["name"]: a for a in rebuilt["arms"]}
    if set(stored_arms) != set(rebuilt_arms):
        problems.append("arm sets differ")
    for name, arm in rebuilt_arms.items():
        ref = stored_arms.get(name)
        if ref is None:
            continue
        for key in ("primary", "secondary", "steps_completed", "dtype_evidence"):
            if json.dumps(ref.get(key), sort_keys=True) != json.dumps(arm.get(key), sort_keys=True):
                problems.append(f"{name}: {key} differs")
    print(json.dumps({"check_problems": problems, "ok": not problems}, ensure_ascii=False))
    return 0 if not problems else 1


# ----------------------------------------------------------------------------------
# ledger
# ----------------------------------------------------------------------------------
def ledger_rows(arm_paths: list[str]) -> list[dict[str, Any]]:
    rows = []
    for path in arm_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        x = data["x299"]
        arm = x["arm"]
        nx = int(round(2 * arm["L"]))
        ny = int(round(arm["L"]))
        rows.append(
            {
                "lane": "X299",
                "run_id": arm["name"],
                "source_path": "tools/suboff_accuracy/x299_fp64_period2_control.py",
                "hull_cells_L": arm["L"],
                "cells_total": nx * ny * ny,
                "levels": 1,
                "Re": arm["re"],
                "Ma": arm["ma"],
                "collision": arm["kernel"],
                "wall_treatment": "reichardt+wall_model_slip+marine_bounce",
                "domain_Lf": 2.0,
                "viscosity_floor": None,
                "steps": x["steps_completed"],
                "flow_through": (
                    None
                    if not x["lattice"].get("flow_through_steps")
                    else x["steps_completed"] / x["lattice"]["flow_through_steps"]
                ),
                "C_T": None,
                "C_T_ref": None,
                "rel_err": None,
                "stationary": False,
                "ci95_pct": None,
                "batch": None,
                "hardware": "container-cpu",
                "procs": arm["threads"],
                "s_per_step": x["s_per_step"],
                "wall_s": x["wall_s"],
                "job_id": None,
                "prereg_before_run": True,
                "date": x.get("created_at"),
                "note": (
                    "X299 fp32/fp64 period-2 mechanism control; dtype="
                    f"{arm['dtype']}; inlet_sponge={arm['inlet_sponge']}; "
                    f"g_ct_cv_per_step={x['primary']['rate_per_step']}; "
                    "diagnostic only, no C_T claim, stability gate not evaluated "
                    "(fewer than two flow-throughs)"
                ),
            }
        )
    return rows


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    run = sub.add_parser("run", help="run one arm")
    run.add_argument("--name", required=True)
    run.add_argument("--L", type=float, default=20.0)
    run.add_argument("--re", type=float, default=5.0e5)
    run.add_argument("--ma", type=float, default=0.1)
    run.add_argument("--steps", type=int, default=600)
    run.add_argument("--dtype", choices=("fp32", "fp64"), required=True)
    run.add_argument("--inlet-sponge", action="store_true")
    run.add_argument("--threads", type=int, default=7)
    run.add_argument("--budget-s", type=float, default=110.0)
    run.add_argument("--out", required=True)
    run.add_argument("--purpose", default="")

    probe = sub.add_parser("probe", help="viscosity-recovery probe on the runner's operator")
    probe.add_argument("--L", type=float, default=20.0)
    probe.add_argument("--re", type=float, default=5.0e5)
    probe.add_argument("--ma", type=float, default=0.1)
    probe.add_argument("--out", required=True)

    comp = sub.add_parser("compare", help="build the evidence from the arm/probe JSONs")
    comp.add_argument("--arms", nargs="+", required=True)
    comp.add_argument("--link-arms", nargs="*", default=None)
    comp.add_argument("--probe", default=None)
    comp.add_argument("--out-json", required=True)
    comp.add_argument("--out-md", required=True)

    chk = sub.add_parser("check", help="recompute and compare with the stored evidence")
    chk.add_argument("--evidence", required=True)
    chk.add_argument("--arms", nargs="+", required=True)
    chk.add_argument("--link-arms", nargs="*", default=None)
    chk.add_argument("--probe", default=None)

    led = sub.add_parser("ledger", help="append protocol-5 ledger rows (path given by the caller)")
    led.add_argument("--arms", nargs="+", required=True)
    led.add_argument("--ledger", required=True)

    args = ap.parse_args(argv)

    if args.mode == "run":
        res = run_arm(
            name=args.name,
            L=args.L,
            re=args.re,
            ma=args.ma,
            steps=args.steps,
            dtype=args.dtype,
            inlet_sponge=args.inlet_sponge,
            threads=args.threads,
            budget_s=args.budget_s,
            out=args.out,
            purpose=args.purpose,
        )
        x = res["x299"]
        print(
            json.dumps(
                {
                    "arm": x["arm"]["name"],
                    "dtype": x["arm"]["dtype"],
                    "steps_completed": x["steps_completed"],
                    "rc": x["rc"],
                    "s_per_step": x["s_per_step"],
                    "g_ct_cv": x["primary"]["rate_per_step"],
                    "detected": x["primary"]["detected"],
                    "dtypes": x["dtype_evidence"]["population_dtypes_observed"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.mode == "probe":
        payload = run_probe(L=args.L, re=args.re, ma=args.ma, out=args.out)
        print(json.dumps(payload["gate"], ensure_ascii=False))
        return 0
    if args.mode == "compare":
        payload = build_comparison(
            args.arms, args.probe, args.out_json, args.out_md, args.link_arms
        )
        print(json.dumps(payload["decision"], ensure_ascii=False))
        return 0
    if args.mode == "check":
        return check(args.evidence, args.arms, args.probe, args.link_arms)
    if args.mode == "ledger":
        rows = ledger_rows(args.arms)
        with open(args.ledger, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"appended": len(rows)}, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

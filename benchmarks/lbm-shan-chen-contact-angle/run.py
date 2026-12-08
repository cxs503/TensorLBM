#!/usr/bin/env python3
"""LBM Shan-Chen contact angle vs Young's law verification (T2 r2).

Sweep target contact angles theta = 30/60/90/120/150 deg with a sessile drop
relaxing on a no-slip wall (SC94 + D2Q9, BGK tau=1, G=5, coexistence
rho_l=1.957 / rho_v=0.1596, 128x64 channel, R=15).

Arm A (primary, task literal): the wall pseudopotential is set by the naive
Young relation  cos(theta) = (psi_w - psi_v) / (psi_l - psi_v).
Arm B (cross-check): the wall is set by the Huang-2007 calibration-based
inversion (tensorlbm.contact_angle_inversion) on the same grid.

Criteria (task): R^2 > 0.99 (measured vs target), per-stage relative error
< 5%, mass conservation < 2%.

Conservation metric: total mass over all cells (the scheme conserves it to
~1e-4; the fluid-only mass is not conserved by construction because
sessile_drop_state initialises solid cells at rho_l and they relax).

Chunked execution (each simulation stage is one short call, resumable):
    python run.py one A <theta_deg>     # one Arm A stage
    python run.py one CAL <fw>          # one calibration point
    python run.py one B <theta_deg>     # one Arm B stage (needs all CAL points)
    python run.py assemble              # results.json + verdict.json + figures

Outputs (all programmatic, zero hand-copied numbers):
    stages/*.json, results.json, verdict.json, figures/*.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.contact_angle_inversion import (  # noqa: E402
    CalibrationResult,
    invert,
)
from tensorlbm.contact_angle_inversion.calibration import CalibrationPoint  # noqa: E402
from tensorlbm.contact_line.engine import (  # noqa: E402
    RHO_L_DEFAULT,
    RHO_V_DEFAULT,
    Channel,
    WallStepper,
    sessile_drop_state,
)
from tensorlbm.sc_surface_tension import contact_angle_from_mask, psi_exp  # noqa: E402

CASE = json.loads((HERE / "case.json").read_text())
THREADS = 8
STAGES = HERE / "stages"


def young_fw(theta_deg: float, pl: float, pv: float) -> float:
    """Naive Young relation inverted for the wall fraction f_w = psi_w/psi_l."""
    return (math.cos(math.radians(theta_deg)) * (pl - pv) + pv) / pl


def run_stage(channel: Channel, fw: float, steps: int, sample_interval: int) -> dict:
    """Relax one sessile drop and measure the equilibrium contact angle."""
    f, _ = sessile_drop_state(channel, radius=CASE["model"]["radius"], height=0.0)
    stepper = WallStepper(
        channel,
        G=CASE["model"]["G"],
        tau=CASE["model"]["tau"],
        rho_l=RHO_L_DEFAULT,
        rho_v=RHO_V_DEFAULT,
        psi_fn=psi_exp,
        wall_fraction=fw,
    )
    solid = channel.solid_mask()
    mid = 0.5 * (RHO_L_DEFAULT + RHO_V_DEFAULT)
    rho0 = stepper.density(f)
    m0 = float(rho0.sum())  # total mass: the conserved quantity

    hist = []
    for step in range(1, steps + 1):
        f = stepper.step(f)
        if step % sample_interval == 0:
            rho = stepper.density(f)
            meas = contact_angle_from_mask(rho, solid, mid=mid)
            if meas.get("status") == "ok":
                hist.append((step, meas["theta_deg"]))

    rho = stepper.density(f)
    meas = contact_angle_from_mask(rho, solid, mid=mid)
    m1 = float(rho.sum())
    drift = abs(hist[-1][1] - hist[-4][1]) if len(hist) >= 4 else float("nan")
    status = "ok"
    if meas.get("status") != "ok":
        status = meas.get("status", "not_measured")
    elif not math.isfinite(drift) or drift > CASE["drift_limit_deg"]:
        status = "unconverged"
    return {
        "fw": float(fw),
        "theta_meas": float(meas.get("theta_deg", float("nan"))),
        "status": status,
        "n_contour": int(meas.get("n_contour", 0)),
        "drift_deg": float(drift),
        "mass_rel_change": (m1 - m0) / m0,
        "rho": rho,
    }


def save_stage(tag: str, theta: float, st: dict) -> None:
    STAGES.mkdir(exist_ok=True)
    rho_file = None
    if st["rho"] is not None:
        rho_file = f"{tag}.npy"
        np.save(STAGES / rho_file, st["rho"].numpy())
    rec = {k: v for k, v in st.items() if k != "rho"}
    rec.update({"theta_target": theta, "rho_file": rho_file})
    (STAGES / f"{tag}.json").write_text(json.dumps(rec, indent=2))


def load_calibration() -> CalibrationResult:
    """Rebuild the CalibrationResult from the saved CAL_*.json points."""
    pl = float(psi_exp(torch.tensor(RHO_L_DEFAULT)))
    pv = float(psi_exp(torch.tensor(RHO_V_DEFAULT)))
    points = []
    for jf in sorted(STAGES.glob("CAL_*.json")):
        r = json.loads(jf.read_text())
        points.append(
            CalibrationPoint(
                f_w=r["fw"],
                theta_measured=r["theta_meas"],
                cos_measured=(
                    math.cos(math.radians(r["theta_meas"]))
                    if math.isfinite(r["theta_meas"])
                    else float("nan")
                ),
                status=r["status"],
                n_contour=r["n_contour"],
                drift_deg=r["drift_deg"],
            )
        )
    valid = sorted(
        (p for p in points if p.status == "ok" and math.isfinite(p.cos_measured)),
        key=lambda p: p.f_w,
    )
    fw_vals = [p.f_w for p in valid]
    cos_vals = [p.cos_measured for p in valid]
    young_slope = pl / (pl - pv) if abs(pl - pv) > 1e-12 else 0.0
    measured_slope = 0.0
    if len(valid) >= 2:
        n = len(valid)
        fw_mean = sum(fw_vals) / n
        cos_mean = sum(cos_vals) / n
        ss_xx = sum((fw - fw_mean) ** 2 for fw in fw_vals)
        ss_xy = sum((fw - fw_mean) * (c - cos_mean) for fw, c in zip(fw_vals, cos_vals))
        measured_slope = ss_xy / ss_xx if ss_xx > 0 else 0.0
    return CalibrationResult(
        nx=CASE["model"]["nx"],
        ny=CASE["model"]["ny"],
        radius=CASE["model"]["radius"],
        steps=CASE["calibration"]["steps"],
        wall_rows=CASE["model"]["wall_rows"],
        psi_l=pl,
        psi_v=pv,
        points=points,
        fw_values=fw_vals,
        cos_values=cos_vals,
        valid_range=(fw_vals[0], fw_vals[-1]) if fw_vals else (0.0, 1.0),
        young_slope=young_slope,
        measured_slope=measured_slope,
        slope_ratio=(measured_slope / young_slope) if young_slope else 0.0,
        neutral_fw_young=pv / pl if pl > 0 else 0.0,
        neutral_fw_measured=0.5,
    )


def cmd_one(arm: str, value: float, steps_override: int | None = None) -> None:
    torch.set_num_threads(THREADS)
    pl = float(psi_exp(torch.tensor(RHO_L_DEFAULT)))
    pv = float(psi_exp(torch.tensor(RHO_V_DEFAULT)))
    channel = Channel(
        nx=CASE["model"]["nx"],
        ny=CASE["model"]["ny"],
        wall_rows=CASE["model"]["wall_rows"],
        device="cpu",
    )
    steps = CASE["steps_per_stage"] if arm in ("A", "B") else CASE["calibration"]["steps"]
    if steps_override is not None:
        steps = steps_override

    if arm == "A":
        fw = young_fw(value, pl, pv)
        if fw < 0.0:
            st = {
                "fw": float(fw),
                "theta_meas": float("nan"),
                "status": "not_settable_young_fw_negative",
                "n_contour": 0,
                "drift_deg": float("nan"),
                "mass_rel_change": float("nan"),
                "rho": None,
            }
            print(f"[A] theta={value:.1f} fw={fw:+.4f} -> NOT SETTABLE (engine requires fw>=0)")
        else:
            t0 = time.time()
            st = run_stage(channel, fw, steps, CASE["sample_interval"])
            print(
                f"[A] theta={value:.1f} fw={fw:+.4f} -> theta_meas={st['theta_meas']:.3f} "
                f"({st['status']}) mass={st['mass_rel_change']:+.3e} in {time.time() - t0:.1f}s"
            )
        save_stage(f"A_{value:g}", value, st)
    elif arm == "CAL":
        t0 = time.time()
        st = run_stage(channel, value, steps, CASE["sample_interval"])
        print(
            f"[CAL] fw={value:+.4f} -> theta_meas={st['theta_meas']:.3f} "
            f"({st['status']}) mass={st['mass_rel_change']:+.3e} in {time.time() - t0:.1f}s"
        )
        save_stage(f"CAL_{value:g}", value, st)
    elif arm == "B":
        cal = load_calibration()
        if len(cal.fw_values) < 2:
            raise SystemExit("not enough valid calibration points; run all CAL stages first")
        fw = invert(cal, value)
        if not math.isfinite(fw):
            raise SystemExit(f"theta={value} outside calibration cos range {cal.valid_range}")
        t0 = time.time()
        st = run_stage(channel, fw, steps, CASE["sample_interval"])
        print(
            f"[B] theta={value:.1f} fw={fw:+.4f} -> theta_meas={st['theta_meas']:.3f} "
            f"({st['status']}) mass={st['mass_rel_change']:+.3e} in {time.time() - t0:.1f}s"
        )
        save_stage(f"B_{value:g}", value, st)
    else:
        raise SystemExit(f"unknown arm {arm}")


def r_squared(x: list[float], y: list[float]) -> float:
    """R^2 of the least-squares line y = a + b x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def summarize_arm(targets: list[float], stages: list[dict]) -> dict:
    finite = [s for s in stages if math.isfinite(s["theta_meas"])]
    tm = [s["theta_meas"] for s in finite]
    tf = [t for t, s in zip(targets, stages) if math.isfinite(s["theta_meas"])]
    cos_t = [math.cos(math.radians(t)) for t in tf]
    cos_m = [math.cos(math.radians(t)) for t in tm]
    rel = [abs(m - t) / t for t, m in zip(tf, tm)]
    cons = [abs(s["mass_rel_change"]) for s in stages if math.isfinite(s["mass_rel_change"])]
    n_not_settable = sum(1 for s in stages if not math.isfinite(s["theta_meas"]))
    return {
        "stages": [
            {
                "theta_target_deg": t,
                "fw": s["fw"],
                "theta_meas_deg": s["theta_meas"],
                "rel_error": (abs(s["theta_meas"] - t) / t)
                if math.isfinite(s["theta_meas"])
                else None,
                "mass_rel_change": s["mass_rel_change"],
                "drift_deg": s["drift_deg"],
                "status": s["status"],
                "n_contour": s["n_contour"],
            }
            for t, s in zip(targets, stages)
        ],
        "n_not_settable": n_not_settable,
        "r2_theta": r_squared(tf, tm),
        "r2_cos": r_squared(cos_t, cos_m),
        "max_rel_error": max(rel) if rel else float("nan"),
        "max_mass_rel_change": max(cons) if cons else float("nan"),
        "all_converged": all(s["status"] == "ok" for s in finite) and n_not_settable == 0,
    }


def cmd_assemble() -> None:
    torch.set_num_threads(THREADS)
    targets = CASE["theta_targets_deg"]
    pl = float(psi_exp(torch.tensor(RHO_L_DEFAULT)))
    pv = float(psi_exp(torch.tensor(RHO_V_DEFAULT)))

    def load_arm(prefix: str) -> list[dict]:
        out = []
        for t in targets:
            jf = STAGES / f"{prefix}_{t:g}.json"
            if not jf.exists():
                raise SystemExit(f"missing stage {jf.name}; run it first")
            out.append(json.loads(jf.read_text()))
        return out

    arm_a = load_arm("A")
    arm_b = load_arm("B")

    # calibration record
    cal_points = []
    for jf in sorted(STAGES.glob("CAL_*.json")):
        r = json.loads(jf.read_text())
        cal_points.append(
            {
                "fw": r["fw"],
                "theta_measured": r["theta_meas"],
                "status": r["status"],
            }
        )
    cal = load_calibration()

    # ---------------- figures ----------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = HERE / "figures"
    figdir.mkdir(exist_ok=True)

    def field_figure(stages, fname, title):
        rows = []
        for t, s in zip(targets, stages):
            if s.get("rho_file"):
                rows.append((f"target {t:.0f}\u00b0", np.load(STAGES / s["rho_file"])))
        n = len(rows)
        if n == 0:
            return
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
        axes = np.atleast_1d(axes)
        for ax, (lab, r) in zip(axes, rows):
            im = ax.imshow(r, origin="lower", cmap="viridis", aspect="auto")
            ax.set_title(lab, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(figdir / fname, dpi=140)
        plt.close(fig)

    field_figure(
        arm_a, "fields_armA.png", "Arm A (naive Young wall): density field at relaxation end"
    )
    field_figure(
        arm_b,
        "fields_armB.png",
        "Arm B (Huang-2007 calibrated wall): density field at relaxation end",
    )

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    meas_all = [s["theta_meas"] for s in arm_a + arm_b if math.isfinite(s["theta_meas"])]
    lo = min(min(targets), min(meas_all)) - 10
    hi = max(max(targets), max(meas_all)) + 10
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="identity")
    for stages, mk, lab in (
        (arm_a, "o", "Arm A: naive Young wall"),
        (arm_b, "s", "Arm B: calibrated wall"),
    ):
        pts = [
            (s["theta_meas"], t) for t, s in zip(targets, stages) if math.isfinite(s["theta_meas"])
        ]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, s=42, label=lab)
    ax.set_xlabel("measured contact angle (deg)")
    ax.set_ylabel("target contact angle (deg)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(fontsize=8)
    ax.set_title("Sessile drop: measured vs target (SC-LBM, 128x64, R=15)")
    fig.tight_layout()
    fig.savefig(figdir / "measured_vs_target.png", dpi=140)
    plt.close(fig)

    # ---------------- results + verdict ----------------
    crit = CASE["criteria"]
    arm_a_sum = summarize_arm(targets, arm_a)
    arm_b_sum = summarize_arm(targets, arm_b)

    def verdict_of(s: dict) -> dict:
        ok_r2 = math.isfinite(s["r2_theta"]) and s["r2_theta"] > crit["r2_min"]
        ok_stage = (
            s["n_not_settable"] == 0
            and math.isfinite(s["max_rel_error"])
            and s["max_rel_error"] < crit["per_stage_rel_error_max"]
        )
        ok_cons = (
            math.isfinite(s["max_mass_rel_change"])
            and s["max_mass_rel_change"] < crit["mass_conservation_max"]
        )
        return {
            "r2_theta": s["r2_theta"],
            "r2_cos": s["r2_cos"],
            "max_rel_error": s["max_rel_error"],
            "max_mass_rel_change": s["max_mass_rel_change"],
            "n_not_settable": s["n_not_settable"],
            "all_converged": s["all_converged"],
            "pass_r2": ok_r2,
            "pass_per_stage": ok_stage,
            "pass_conservation": ok_cons,
            "PASS": bool(ok_r2 and ok_stage and ok_cons and s["all_converged"]),
        }

    results = {
        "task": CASE["task"],
        "mission_id": CASE["mission_id"],
        "model": CASE["model"],
        "psi_l": pl,
        "psi_v": pv,
        "steps_per_stage": CASE["steps_per_stage"],
        "conservation_metric": CASE["conservation_metric"],
        "arm_A_young_naive": arm_a_sum,
        "arm_B_huang2007_calibrated": arm_b_sum,
        "calibration": {
            "points": cal_points,
            "valid_fw_values": cal.fw_values,
            "valid_cos_values": cal.cos_values,
            "slope_ratio": cal.slope_ratio,
            "valid_range": list(cal.valid_range),
        },
        "verdict": {
            "arm_A_young_naive": verdict_of(arm_a_sum),
            "arm_B_huang2007_calibrated": verdict_of(arm_b_sum),
            "primary_arm": "arm_A_young_naive",
            "overall_PASS": bool(verdict_of(arm_a_sum)["PASS"]),
        },
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    (HERE / "verdict.json").write_text(json.dumps(results["verdict"], indent=2))
    print(json.dumps(results["verdict"], indent=2))


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "one":
        steps_ov = int(sys.argv[4]) if len(sys.argv) >= 5 else None
        cmd_one(sys.argv[2], float(sys.argv[3]), steps_ov)
    elif len(sys.argv) >= 2 and sys.argv[1] == "assemble":
        cmd_assemble()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

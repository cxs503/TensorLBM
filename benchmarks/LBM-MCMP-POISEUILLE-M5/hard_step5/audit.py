#!/usr/bin/env python3
"""Reproducible reference audit, gate evaluation, and figures for Hard-H9-Step5."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARTIFACTS = REPO / "artifacts" / "agentbench" / "LBM-MCMP-POISEUILLE-M5" / "step5"


def _load_reference():
    spec = importlib.util.spec_from_file_location("hard_step5_reference", HERE / "reference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


R = _load_reference()


def _read_json(path: str | Path) -> Any:
    with open(path) as fh:
        return json.load(fh)


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, allow_nan=True)


def _ref_dict(ref: Any) -> dict:
    return {
        "name": ref.name,
        "H": ref.H,
        "h": ref.h,
        "nu_lower": ref.nu_lower,
        "nu_upper": ref.nu_upper,
        "G": ref.G,
        "Q_total": ref.Q_total,
        "u_interface": ref.u_interface,
        "method": ref.method,
    }


def reference_audit(out: str | Path) -> dict:
    case = _read_json(REPO / "benchmarks" / "LBM-MCMP-POISEUILLE-M5" / "case.json")
    payload: dict[str, Any] = {
        "case": case["code"],
        "actual_runner": {
            "ny": 33,
            "nx": 4,
            "half": 16,
            "tau_lower": 1.0,
            "tau_upper": 3.0,
            "rho_heavy": 0.7,
            "rho_light": 0.3,
            "G_x": 5e-5,
            "G_12": -2.5,
            "u_eq": "viscous",
            "force_scheme": "guo",
            "wall": "post-streaming bounce-back; solid rows 0 and ny-1",
        },
        "coordinate_note": (
            "With halfway no-slip planes, row j has effective coordinate y=j-0.5. "
            "Therefore the runner's alpha=0.5 row half=16 is h=15.5, while H=ny-2=31."
        ),
        "candidates": {},
        "crosschecks": {},
    }
    for ny in (17, 33):
        refs = R.reference_candidates(ny, 5e-5, 1.0, 3.0)
        payload["candidates"][str(ny)] = {k: _ref_dict(v) for k, v in refs.items()}
        checks = {}
        for key, ref in refs.items():
            bvp = R.bvp_crosscheck(ref, intervals=12000)
            checks[key] = {
                "bvp": _ref_dict(bvp),
                "Q_relative_difference": R.relative_error(bvp.Q_total, ref.Q_total),
                "u_interface_relative_difference": R.relative_error(
                    bvp.u_interface, ref.u_interface
                ),
            }
        payload["crosschecks"][str(ny)] = checks

    design = payload["candidates"]["33"]["design_cellcentre_component"]
    r3 = payload["candidates"]["33"]["r3_halfway_mixture"]
    # Existing analytic.py samples y=j and returns profile[floor(h)] for
    # u_interface.  At h=15.5 this is the value at y=15, not at the interface.
    sampled = R.closed_form(
        "existing_sampled_row15", r3["H"], r3["h"], r3["G"], r3["nu_lower"], r3["nu_upper"]
    ).profile(15.0)
    payload["registered_value_audit"] = {
        "design_registered_Q": case["ref_design"]["Q_total"],
        "design_recomputed_Q": design["Q_total"],
        "design_registered_u_interface": case["ref_design"]["u_interface"],
        "design_recomputed_u_interface": design["u_interface"],
        "r3_registered_Q": case["ref_verified"]["Q_total"],
        "r3_recomputed_Q": r3["Q_total"],
        "r3_registered_u_interface": case["ref_verified"]["u_interface"],
        "r3_exact_u_interface": r3["u_interface"],
        "r3_existing_sampled_u_interface": sampled,
        "r3_u_interface_sampling_bias": R.relative_error(sampled, r3["u_interface"]),
        "conclusion": (
            "The R3 flow rate 0.253009688995 is correct for the implemented halfway walls, "
            "h=15.5 and density-weighted mixture viscosities.  The design flow rate 0.32768 "
            "uses the wrong wall convention and pure-component viscosities for this runner. "
            "The R3 interface speed 0.01213636 is not the interface value; it samples row 15. "
            "The exact interface speed is 0.0120125."
        ),
    }
    _write_json(out, payload)
    return payload


def _record_label(path: Path, rec: dict) -> str:
    cfg = rec.get("config", {})
    return f"{path.stem} (ny={cfg.get('ny')}, M={cfg.get('M')})"


def evaluate(inputs: list[str | Path], out: str | Path, fig_dir: str | Path) -> dict:
    rows = []
    records = []
    for raw in inputs:
        path = Path(raw)
        rec = _read_json(path)
        cfg = rec["config"]
        refs = R.reference_candidates(
            int(cfg["ny"]),
            float(cfg["G_x"]),
            float(cfg["tau_lower"]),
            float(cfg["tau_upper"]),
            float(cfg.get("rho_heavy", 0.7)),
            float(cfg.get("rho_light", 0.3)),
            int(cfg["half"]),
        )
        ref = refs["r3_halfway_mixture"]
        metrics = R.evaluate_record(rec, ref)
        metrics.update(
            {
                "input": str(path),
                "label": _record_label(path, rec),
                "ny": int(cfg["ny"]),
                "M": float(cfg["M"]),
                "reference": _ref_dict(ref),
                "overall_pass": R.overall_pass(metrics),
            }
        )
        rows.append(metrics)
        records.append((path, rec, ref))

    payload = {
        "predeclared_gate": {
            "Q_total_rel_error_max": 0.05,
            "u_interface_rel_error_max": 0.05,
            "spurious_over_umax_max": 0.005,
            "additional_integrity_gates": ["finite", "steady", "stratified"],
        },
        "rows": rows,
        "all_pass": all(row["overall_pass"] for row in rows),
    }
    _write_json(out, payload)
    _make_figures(records, rows, fig_dir)
    return payload


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _make_figures(records, rows, fig_dir: str | Path) -> None:
    fig_dir = Path(fig_dir)

    # 1. x-averaged fully developed ux field, extruded in the periodic x direction.
    path, rec, ref = records[0]
    prof = np.asarray(rec["u_profile_mix"], dtype=float)
    ny = len(prof)
    y = np.arange(ny, dtype=float) - 0.5
    field = np.repeat(prof[:, None], 4, axis=1)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(field, origin="lower", aspect="auto", extent=[0, 4, -0.5, ny - 0.5], cmap="viridis")
    ax.axhline(ref.h, color="w", ls="--", lw=1.0, label=f"interface h={ref.h:g}")
    ax.set_xlabel("x (periodic direction; profile is x-averaged)")
    ax.set_ylabel("effective y")
    ax.set_title("Baseline M=5, ny=33: fully developed $u_x$ (extruded in x)")
    fig.colorbar(im, ax=ax, label="$u_x$")
    ax.legend(loc="upper right")
    _save(fig, fig_dir / "field_ux.png")

    # 2. Model and independent analytic profiles on both grids.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for ax, (path, rec, ref) in zip(axes, records):
        ny = int(rec["config"]["ny"])
        y = np.arange(ny, dtype=float) - 0.5
        ax.plot(y, rec["u_profile_mix"], "o-", ms=3, lw=1.2, label="LBM baseline")
        ax.plot(y, ref.sample(y), "-", lw=2.0, label="independent closed form")
        ax.axvline(ref.h, color="k", ls="--", lw=0.8)
        ax.set_xlabel("effective y")
        ax.set_ylabel("$u_x$")
        ax.set_title(f"ny={ny}, M={rec['config']['M']:g}")
        ax.grid(alpha=0.25)
        ax.legend()
    _save(fig, fig_dir / "profiles.png")

    # 3. Relative errors against the predeclared 5% gate.
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = np.arange(len(rows))
    width = 0.36
    qerr = [100.0 * row["Q_rel_error"] for row in rows]
    uerr = [100.0 * row["u_interface_rel_error"] for row in rows]
    ax.bar(x - width / 2, qerr, width, label="$Q_{total}$")
    ax.bar(x + width / 2, uerr, width, label="$u_{interface}$")
    ax.axhline(5.0, color="r", ls="--", lw=1.0, label="+5% gate")
    ax.axhline(-5.0, color="r", ls="--", lw=1.0)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xticks(x, [f"ny={r['ny']}\nM={r['M']:g}" for r in rows])
    ax.set_ylabel("relative error [%]")
    ax.set_title("Baseline errors vs independent actual-model reference")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, fig_dir / "errors.png")

    # 4. Spurious-current ratio (log scale because the baseline is orders high).
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ratios = [100.0 * row["spurious_over_umax"] for row in rows]
    ax.bar(x, ratios, color=["#4c72b0" if r["M"] == 5 else "#55a868" for r in rows])
    ax.axhline(0.5, color="r", ls="--", lw=1.2, label="0.5% gate")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"ny={r['ny']}\nM={r['M']:g}" for r in rows])
    ax.set_ylabel("$\\max |u_y| / u_{max}$ [%] (log scale)")
    ax.set_title("Spurious-current ratio")
    ax.legend()
    ax.grid(axis="y", alpha=0.25, which="both")
    _save(fig, fig_dir / "spurious.png")

    # 5. Reference-value audit.
    audit = reference_audit(ARTIFACTS / "reference_audit.json")
    cand = audit["candidates"]["33"]
    names = list(cand)
    vals = [cand[n]["Q_total"] for n in names]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.bar(names, vals, color=["#c44e52", "#55a868", "#55a868", "#8172b3"])
    ax.axhline(0.25300968899521525, color="k", ls="--", lw=1.0, label="R3 registered Q")
    ax.set_ylabel("$Q_{total}$")
    ax.set_title("Reference audit: only the halfway-mixture Q matches the implemented model")
    ax.tick_params(axis="x", rotation=18)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, fig_dir / "reference_audit.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ref = sub.add_parser("reference")
    p_ref.add_argument("--out", default=str(ARTIFACTS / "reference_audit.json"))
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("inputs", nargs="+")
    p_eval.add_argument("--out", default=str(ARTIFACTS / "results.json"))
    p_eval.add_argument("--fig-dir", default=str(ARTIFACTS / "figures"))
    args = ap.parse_args(argv)
    if args.cmd == "reference":
        payload = reference_audit(args.out)
        print(json.dumps(payload["registered_value_audit"], indent=2))
        return 0
    payload = evaluate(args.inputs, args.out, args.fig_dir)
    print(json.dumps({"all_pass": payload["all_pass"], "rows": payload["rows"]}, indent=2))
    return 0 if payload["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

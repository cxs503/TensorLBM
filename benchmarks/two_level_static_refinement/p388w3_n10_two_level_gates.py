#!/usr/bin/env python3
"""p388w3-n10: two-level (2:1) static local refinement -- verification node.

Re-runs the five independent capability gates of
:mod:`tensorlbm.two_level_amr2d` / :mod:`tensorlbm.two_level_gates` and maps
their measured numbers onto the machine acceptance criteria of campaign node
p388w3-n10 (local mesh refinement verification):

======================  ==========================================
criterion               source gate field
======================  ==========================================
mass_flux_residual      conservation.mass_residual_relative
poiseuille_error        poiseuille.profile_error_two_level
reflection_coeff        reflection.worst_reflection_coefficient
convergence_order       order.observed_order
C_D_error               cylinder.c_d_error_two_level
======================  ==========================================

Usage
-----
    python benchmarks/two_level_static_refinement/p388w3_n10_two_level_gates.py \
        --out artifacts/p388w3_n10_gates.json
    python benchmarks/two_level_static_refinement/p388w3_n10_two_level_gates.py \
        --fast   # skip the cylinder gate

All numbers in the artifact are written programmatically from the gate
dictionaries (zero hand copying).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.two_level_gates import (  # noqa: E402
    gate_conservation,
    gate_cylinder,
    gate_negative_controls,
    gate_order,
    gate_poiseuille,
    gate_reflection,
)

ACCEPTANCE = {
    "mass_flux_residual": {"op": "<=", "limit": 1.0e-12},
    "poiseuille_error": {"op": "<=", "limit": 0.01},
    "reflection_coeff": {"op": "<=", "limit": 0.01},
    "convergence_order": {"op": ">=", "limit": 1.8},
    "C_D_error": {"op": "<=", "limit": 0.02},
}


def _verdict(value: float, spec: dict) -> bool:
    if value != value:  # NaN
        return False
    return value <= spec["limit"] if spec["op"] == "<=" else value >= spec["limit"]


def build_acceptance(gates: dict) -> dict:
    mapping = {
        "mass_flux_residual": gates["conservation"]["mass_residual_relative"],
        "poiseuille_error": gates["poiseuille"]["profile_error_two_level"],
        "reflection_coeff": gates["reflection"]["worst_reflection_coefficient"],
        "convergence_order": gates["order"]["observed_order"],
        "C_D_error": gates["cylinder"]["c_d_error_two_level"],
    }
    out = {}
    for key, value in mapping.items():
        spec = ACCEPTANCE[key]
        out[key] = {
            "value": float(value),
            "criterion": f"{key} {spec['op']} {spec['limit']}",
            "passed": bool(_verdict(float(value), spec)),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/p388w3_n10_gates.json")
    parser.add_argument("--figures", default="figures/p388w3_n10")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("TP_TORCH_THREADS", "4")))
    parser.add_argument("--conservation-steps", type=int, default=200)
    parser.add_argument("--poiseuille-steps", type=int, default=4000)
    parser.add_argument("--reflection-steps", type=int, default=300)
    parser.add_argument("--order-resolutions", default="32,64,128")
    parser.add_argument("--cylinder-steps", type=int, default=12000)
    parser.add_argument("--fast", action="store_true", help="skip the cylinder gate")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(max(args.threads, 1))
    resolutions = tuple(int(v) for v in args.order_resolutions.split(","))

    gates: dict[str, dict] = {}
    timings: dict[str, float] = {}

    def _run(name: str, fn, **kw) -> None:
        t0 = time.time()
        gates[name] = fn(**kw)
        timings[name] = time.time() - t0
        print(f"[{name}] {timings[name]:8.1f}s passed={gates[name]['passed']}", flush=True)

    _run("conservation", gate_conservation, steps=args.conservation_steps)
    _run("poiseuille", gate_poiseuille, steps=args.poiseuille_steps)
    _run("reflection", gate_reflection, steps=args.reflection_steps)
    _run("order", gate_order, resolutions=resolutions)
    _run("negative_control", gate_negative_controls)
    if not args.fast:
        _run("cylinder", gate_cylinder, steps=args.cylinder_steps)

    acceptance = (
        build_acceptance(gates)
        if not args.fast
        else {
            k: {
                "value": None,
                "criterion": f"{k} {v['op']} {v['limit']}",
                "passed": None,
            }
            for k, v in ACCEPTANCE.items()
        }
    )
    if not args.fast:
        acceptance["C_D_error"]["passed"] = bool(
            acceptance["C_D_error"]["passed"] and gates["cylinder"]["passed"]
        )

    artifact = {
        "suite": "p388w3-n10 two-level static refinement verification",
        "module": "src/tensorlbm/two_level_amr2d.py",
        "gates": gates,
        "acceptance": acceptance,
        "all_passed": (
            all(v["passed"] for v in acceptance.values())
            and all(bool(g["passed"]) for g in gates.values())
            if not args.fast
            else None
        ),
        "timings_seconds": {k: float(v) for k, v in timings.items()},
        "torch_threads": torch.get_num_threads(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=1, default=float))
    print(f"wrote {out}  all_passed={artifact['all_passed']}", flush=True)

    if not args.no_figures:
        make_figures(artifact, Path(args.figures))
    return 0


def make_figures(artifact: dict, outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    gates = artifact["gates"]

    if "poiseuille" in gates:
        p = gates["poiseuille"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        y = list(range(len(p["profile_analytic"])))
        ax[0].plot(p["profile_analytic"], y, "k-", label="analytic")
        ax[0].plot(p["profile_uniform_coarse"], y, "o", ms=4, label="uniform coarse")
        ax[0].plot(p["profile_two_level"], y, "s", ms=4, label="two-level (refined band)")
        ax[0].set_xlabel("$u_x/u_{max}$")
        ax[0].set_ylabel("wall-normal cell index")
        ax[0].set_title("Poiseuille profile through the refined band")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        err_two = [
            abs(a - b) / max(abs(c) for c in p["profile_analytic"])
            for a, b in zip(p["profile_two_level"], p["profile_analytic"])
        ]
        err_uni = [
            abs(a - b) / max(abs(c) for c in p["profile_analytic"])
            for a, b in zip(p["profile_uniform_coarse"], p["profile_analytic"])
        ]
        ax[1].semilogy(y, [max(v, 1e-12) for v in err_two], "s-", label="two-level")
        ax[1].semilogy(y, [max(v, 1e-12) for v in err_uni], "o-", label="uniform coarse")
        ax[1].axhline(p["tolerance"], color="r", ls="--", label="1% gate")
        ax[1].set_xlabel("wall-normal cell index")
        ax[1].set_ylabel("relative profile error")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(outdir / "poiseuille_profile.png", dpi=150)
        plt.close(fig)

    if "reflection" in gates:
        r = gates["reflection"]
        tr = r.get("traces_sigma4") or {}
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        if tr:
            ax[0].plot(tr["incident"], label="incident (uniform reference)")
            ax[0].plot(tr["total"], label="two-level probe signal")
            ax[0].plot(tr["reflected"], label="difference = spurious reflection")
            ax[0].set_xlabel("time step")
            ax[0].set_ylabel(r"$\Delta\rho$ at probe")
            ax[0].set_title(r"Pulse $\sigma=4$, normal incidence on the 2:1 interface")
            ax[0].legend(fontsize=8)
            ax[0].grid(alpha=0.3)
        sigmas = [row["pulse_sigma"] for row in r["per_sigma"].values()]
        coeffs = [100.0 * row["reflection_coefficient"] for row in r["per_sigma"].values()]
        ax[1].semilogy(sigmas, coeffs, "o-")
        ax[1].axhline(100.0 * r["tolerance"], color="r", ls="--", label="1% gate")
        ax[1].set_xlabel(r"pulse width $\sigma$ [coarse cells]")
        ax[1].set_ylabel("spurious reflection R [%]")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(outdir / "acoustic_reflection.png", dpi=150)
        plt.close(fig)

    if "order" in gates:
        o = gates["order"]
        rows = o.get("rows") or o.get("measured_rows") or []
        n = [row["resolution"] for row in rows]
        e = [row["l2_error"] for row in rows]
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ax.loglog(n, e, "o-", label="two-level composite")
        ref = [e[0] * (n[0] / x) ** 2 for x in n]
        observed = o.get("observed_order", float("nan"))
        ax.loglog(n, ref, "k--", label="slope 2 reference")
        ax.set_xlabel("coarse resolution N")
        ax.set_ylabel(r"$L_2$ velocity error / $U_0$")
        ax.set_title(f"Taylor-Green decay: observed order {observed:.2f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(outdir / "order_convergence.png", dpi=150)
        plt.close(fig)

    if "conservation" in gates:
        c = gates["conservation"]
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        names = ["mass", "momentum"]
        vals = [
            max(c["mass_residual_relative"], 1e-18),
            max(c["momentum_residual_relative"], 1e-18),
        ]
        tols = [c["mass_tolerance"], c["momentum_tolerance"]]
        ax.bar(names, vals, color=["#4477aa", "#ee6677"])
        ax.bar(names, tols, color="none", edgecolor="k", linestyle="--", label="gate tolerance")
        ax.set_yscale("log")
        ax.set_ylabel("worst relative residual")
        ax.set_title("Composite-grid conservation over %d steps" % c["steps"])
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(outdir / "conservation.png", dpi=150)
        plt.close(fig)

    if "cylinder" in gates:
        cy = gates["cylinder"]
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        labels = ["uniform coarse", "equal-cost uniform", "two-level (refined wake)"]
        vals = [
            cy["uniform_coarse"]["c_d"],
            cy["equal_cost_uniform"]["c_d"],
            cy["two_level"]["c_d"],
        ]
        ref = cy["reference"]["c_d"]
        ax.bar(labels, vals, color=["#888888", "#ddbb77", "#4477aa"])
        ax.axhline(ref, color="r", ls="--", label=f"uniform fine reference {ref:.4f}")
        for i, v in enumerate(vals):
            ax.text(
                i, v, f"{v:.4f}\n(err {100 * abs(v - ref) / ref:.2f}%)", ha="center", fontsize=8
            )
        ax.set_ylabel("$C_D$")
        ax.set_title("Cylinder drag, Re=100, refined wake patch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(outdir / "cylinder_cd.png", dpi=150)
        plt.close(fig)

    print(f"figures written to {outdir}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

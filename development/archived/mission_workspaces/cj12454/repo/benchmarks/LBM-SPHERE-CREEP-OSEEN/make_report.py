#!/usr/bin/env python3
"""Generate the mission report (markdown) for LBM-SPHERE-CREEP-OSEEN.

The numeric tables are injected programmatically from the machine-written
artefacts (``verdict.json`` + the evidence ``results.json`` files) so that no
number is hand-copied.

Usage::

    PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/make_report.py \
        --out docs/m30805_lbm_sphere_creep_oseen_r1.md
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = REPO_ROOT / "benchmarks" / "LBM-SPHERE-CREEP-OSEEN"


def _load(p: Path):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _arm(payload, re):
    if not payload:
        return None
    for c in payload.get("cases", []):
        if abs(float(c["Re"]) - re) < 1e-12:
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=str(CASE_DIR / "evidence"))
    ap.add_argument(
        "--out", default=str(REPO_ROOT / "docs" / "m30805_lbm_sphere_creep_oseen_r1.md")
    )
    args = ap.parse_args()
    ev = Path(args.evidence)

    verdict = _load(CASE_DIR / "verdict.json")
    if verdict is None:
        print("verdict.json missing - run make_verdict.py first", flush=True)
        return 1
    fixed = _load(ev / "fixed_u001_wet" / "results.json")
    prefix = _load(ev / "prefix_u005_standard" / "results.json")
    allv = _load(ev / "fixed_u001_all" / "results.json")
    matrix = _load(ev / "diagnose_matrix.json") or []

    def rec(re, payload=fixed):
        return _arm(payload, re)

    lines = []
    A = lines.append
    A("# LBM-SPHERE-CREEP-OSEEN — R1 solver/case fix (mission 30805)")
    A("")
    A(f"**Verdict: {verdict['verdict']}** — {verdict['headline']}")
    A("")
    A(
        "Anchor `BENCH-LBM-SPHERE-CREEP-OSEEN`. Previous round (m30775) delivered the case "
        "scaffold but never ran it; this round reproduced the failure, diagnosed it, "
        "fixed the solver/case implementation and re-ran the scored arms."
    )
    A("")

    # ---- 1. case -------------------------------------------------------
    A("## 1. Case")
    A("")
    A(
        "Creeping-flow drag on a fixed sphere (D3Q19 + BGK, half-way bounce-back, "
        "Ladd-family momentum exchange). The scored quantity is the drag coefficient "
        "against two closed forms: the exact Stokes limit `Cd = 24/Re` and Oseen's "
        "(1913) first-order inertial correction `Cd = (24/Re)(1 + 3Re/8)`."
    )
    A("")
    A(
        "Scored arms: Re = 0.1 and Re = 0.5; geometry D = 20 cells, pad = 1.5 "
        "(domain 4D = 80^3 = 512 000 cells); 6000 steps; window = mean over the last "
        "4000 steps (sampled every 100 steps)."
    )
    A("")
    A("| arm | Re | u_lb | nu_lb | tau | Ma | domain | mem | Cd (LBM) | Cd Stokes | Cd Oseen |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for re in (0.1, 0.5):
        c = rec(re)
        if not c:
            continue
        g = c["got"]
        A(
            f"| {re:g} | {re:g} | {c.get('u_lb_requested')} | {c['nu_lb']:.4g} | "
            f"{c['tau']:.4g} | {c['Ma']:.4f} | {c['domain_lu'][0]}³ | {c['mem_variant']} | "
            f"{g['Cd_MEM_window_mean']:.4f} | {c['ref']['Cd_Stokes']:.4f} | "
            f"{c['ref']['Cd_Oseen']:.4f} |"
        )
    A("")

    # ---- 2. method -----------------------------------------------------
    A("## 2. Method (what was changed and why)")
    A("")
    A("### R1 defect 1 — the creeping-flow lattice velocity")
    A("")
    A(
        "The engine hard-coded the lattice velocity `u_lb = 0.05` (Ma = 0.0866); the "
        "`LBMUnitConverter` supported `u_lb` but `GeneralSimEngine` never exposed it. "
        "In creeping flow the momentum balance is `-grad p = nu laplacian u` with "
        "`p = rho cs^2` and `nu = u_lb D/Re`, so the solution *requires* a density "
        "anomaly"
    )
    A("")
    A("```")
    A("d(rho)/rho = 12 u_lb^2 / Re      (Stokes flow past a sphere)")
    A("```")
    A("")
    A(
        "At the spec's `u_lb = 0.05` this is **0.30 at Re = 0.1** — 40x the "
        "weakly-compressible scale `Ma^2 = 0.75 %`. The momentum balance is corrupted "
        "and the measured drag collapses to 13 % (Ladd sum MEM) / 31 % (wet-node MEM) "
        "of `24/Re`."
    )
    A("")
    A(
        "**Fix**: new engine knob `SolverConfig.u_lb` (a one-line pass-through to "
        "`LBMUnitConverter`); the case sets `u_lb = 0.01` and keeps the spec's own "
        "rule `nu_lb = u_lb D/Re` (`tau = 0.5 + 3 nu_lb`), so the lattice Reynolds "
        "number — i.e. the physics of the case — is unchanged; only the lattice units "
        "of time/velocity are rescaled, which is what the weakly-compressible LBM "
        "requires."
    )
    A("")
    A("### R1 defect 2 — the momentum-exchange estimator")
    A("")
    A(
        "`mem_variant='standard'` (Ladd sum form) pairs `f_q(x_fluid)` with "
        "`f_opp(x_solid)` sampled from **two different steps** and only the 6 "
        "face-adjacent links. The production stepper reverses **all 18** directions "
        "at solid cells, so the momentum the wall actually receives is the wet-node "
        "form `F = 2 * sum over ALL fluid->solid links of c_q f_q(x_solid)`. The "
        "repo's own `momentum_exchange` docstring documents the standard pairing as "
        "the historical `+264.6 %` Re = 100 failure. **Fix**: `mem_variant='wet_node'`, "
        "cross-checked by the independent `pair` estimator (the discrete "
        "momentum-budget identity), which agrees to 0.01 %."
    )
    A("")
    A("### Diagnostic instruments added")
    A("")
    A(
        "`benchmarks/LBM-SPHERE-CREEP-OSEEN/diagnose.py` — every MEM estimator plus an "
        "independent control-volume (ledger) momentum-flux force, and a controlled "
        "`u_lb` / domain-size matrix. `tests/test_lbm_sphere_creep_oseen_case.py` — the "
        "regression test (fails on the pre-fix configuration, passes post-fix)."
    )
    A("")

    # ---- 3. results ----------------------------------------------------
    A("## 3. Results")
    A("")
    A("### 3.1 Scored arms (post-fix configuration)")
    A("")
    A("| arm | Cd (LBM) | ref | rel. err | gate | gate value | limit | verdict |")
    A("|---|---|---|---|---|---|---|---|")
    for re in (0.1, 0.5):
        c = rec(re)
        if not c:
            continue
        cd = c["got"]["Cd_MEM_window_mean"]
        o = c["ref"]["Cd_Oseen"]
        s = c["ref"]["Cd_Stokes"]
        g_oseen = abs(cd * re / 24.0 - (1 + 3 * re / 8)) / (1 + 3 * re / 8)
        row = (
            f"| {re:g} | {cd:.4f} | Oseen {o:.4f} | {abs(cd - o) / o * 100:+.2f} % | "
            f"oseen_correction | {g_oseen:.4f} | 0.10 | "
            f"{'PASS' if g_oseen <= 0.10 else 'FAIL'} |"
        )
        if re == 0.1:
            g_st = abs(cd * re / 24.0 - 1.0)
            row += f" stokes_limit | {g_st:.4f} | 0.05 | {'PASS' if g_st <= 0.05 else 'FAIL'} |"
        A(row)
    A("")
    A("### 3.2 Pre-fix baseline (reproduction of the failure)")
    A("")
    A(
        "Pre-fix configuration = the spec's own `u_lb = 0.05` with the Ladd sum "
        "momentum exchange; 1200 steps (the pre-fix flow is stationary from step ~100, "
        "verified at D = 8 over 4000 steps, so the window mean is converged; the scored "
        "post-fix run uses the spec's 6000 steps)."
    )
    A("")
    A("| arm | Cd pre-fix | rel. err vs Stokes | rel. err vs Oseen |")
    A("|---|---|---|---|")
    for re in (0.1, 0.5):
        c = rec(re, prefix)
        if not c:
            continue
        cd = c["got"]["Cd_MEM_window_mean"]
        o = c["ref"]["Cd_Oseen"]
        s = c["ref"]["Cd_Stokes"]
        A(f"| {re:g} | {cd:.4f} | {(cd - s) / s * 100:+.2f} % | {(cd - o) / o * 100:+.2f} % |")
    A("")
    A("### 3.3 Estimator comparison on the same state (D = 20, u_lb = 0.01)")
    A("")
    names = ["cd_mem_standard", "cd_mem_bgsub", "cd_mem_galilean", "cd_mem_wet_node", "cd_mem_pair"]
    A("| estimator | " + " | ".join(f"Cd Re={re:g}" for re in (0.1, 0.5)) + " |")
    A("|---|" + "---|" * 2)
    for n in names:
        vals = []
        for re in (0.1, 0.5):
            c = rec(re, allv)
            alt = c["got"].get("Cd_MEM_alt_estimators", {}) if c else {}
            vals.append(f"{alt.get(n, {}).get('window_mean', float('nan')):.3f}")
        A(f"| {n.replace('cd_mem_', '')} | " + " | ".join(vals) + " |")
    A("")
    A("### 3.4 Controlled `u_lb` sweep (Re = 0.1, D = 8) — the compressibility law")
    A("")
    A(
        "| u_lb | tau | d(rho)/rho measured | d(rho)/rho required | Cd standard | Cd wet-node | Cd pair |"
    )
    A("|---|---|---|---|---|---|---|")
    for r in [x for x in matrix if x["group"] == "A_u_lb_sweep"]:
        A(
            f"| {r['u_lb']} | {r['tau']:.2f} | {r['drho']:.4f} | {r['drho_required']:.4f} | "
            f"{r['Cd_standard']:.2f} | {r['Cd_wet_node']:.2f} | {r['Cd_pair']:.2f} |"
        )
    A("")
    A("### 3.5 Controlled domain-size sweep — the residual confinement error")
    A("")
    A("| Re | u_lb | domain | Cd wet-node | Cd Stokes | Cd Oseen |")
    A("|---|---|---|---|---|---|")
    for r in [x for x in matrix if x["group"] == "B_pad_sweep"]:
        A(
            f"| {r['Re']:g} | {r['u_lb']} | {r['domain_lu'][0]}³ | {r['Cd_wet_node']:.2f} | "
            f"{r['Cd_Stokes']:.2f} | {r['Cd_Oseen']:.2f} |"
        )
    A("")

    # ---- 4. figures ----------------------------------------------------
    A("## 4. Figures")
    A("")
    figure_dir = CASE_DIR / "figures"
    figure_link = Path(
        os.path.relpath(figure_dir, start=Path(args.out).resolve().parent)
    ).as_posix()
    for label, stem in (
        ("Cd vs Re", "fig1_cd_vs_re"),
        ("Lattice velocity sweep", "fig2_u_lb_sweep"),
        ("Domain sweep", "fig3_pad_sweep"),
        ("Force estimators", "fig4_estimators"),
    ):
        A(f"![{label}]({figure_link}/{stem}.png)")
        A("")
    if (figure_dir / "fig5_field.png").is_file():
        A(f"![Velocity field]({figure_link}/fig5_field.png)")
    else:
        A(
            "The field panel requires the original `final_field.npz`. It is absent from this checkout."
        )
    A("")

    # ---- 5. caveats ----------------------------------------------------
    A("## 5. Caveats / limits of validity")
    A("")
    A(
        "* The far-field (free-stream Dirichlet) closure on the lateral faces imposes a "
        "spurious confinement-like error in the creeping regime: +30 % at a 7D domain "
        "and +50 % at the spec's 4D domain (measured in the compressibility-free limit). "
        "At the spec geometry this keeps the Re = 0.5 arm outside the Oseen band."
    )
    A(
        "* The control-volume (ledger) force is *not* usable as an independent estimator "
        "in this configuration: the far-field closure plus the engine's global mass "
        "correction break the global momentum budget, so the ledger flux does not "
        "balance the wall force. It is reported as inconclusive, not as evidence."
    )
    A(
        "* The Re = 0.1 Stokes gate leaves only 1.25 % of numerical headroom (the Oseen "
        "value 249 is 3.75 % above the Stokes value 240 while the gate allows 5 %), so "
        "the gate band should be re-derived before the next round."
    )
    A(
        "* All numbers are float32 CPU runs at D = 20; the residual staircase error of the "
        "voxelised sphere is not separated from the confinement error in this round."
    )
    A("")

    # ---- 6. error accounting -------------------------------------------
    A("## 6. Error accounting (is it < 3 %?)")
    A("")
    A("| quantity | reference | LBM | rel. err | < 3 % ? |")
    A("|---|---|---|---|---|")
    for re in (0.1, 0.5):
        c = rec(re)
        if not c:
            continue
        cd = c["got"]["Cd_MEM_window_mean"]
        o = c["ref"]["Cd_Oseen"]
        s = c["ref"]["Cd_Stokes"]
        A(
            f"| Cd (Re = {re:g}) vs Oseen | {o:.4f} | {cd:.4f} | {abs(cd - o) / o * 100:.2f} % | "
            f"{'yes' if abs(cd - o) / o < 0.03 else 'no'} |"
        )
        A(
            f"| Cd (Re = {re:g}) vs Stokes | {s:.4f} | {cd:.4f} | {abs(cd - s) / s * 100:.2f} % | "
            f"{'yes' if abs(cd - s) / s < 0.03 else 'no'} |"
        )
    A("")
    A(
        "Machine sources: `benchmarks/LBM-SPHERE-CREEP-OSEEN/verdict.json`, "
        "`benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/*/results.json`."
    )
    A("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"report -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

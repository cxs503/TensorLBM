"""Post the m30997 R2 benchmark report for LBM-MCMP-POISEUILLE-M2.

Builds the paper-level report from the machine-written verdict.json and
runs/mcmp_poiseuille_M2.json (zero hand-copy) and posts it to the platform
report API.  Figures are embedded as base64 PNGs.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request

API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PWD = "EcoTest!2026pass"
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


def _login() -> str:
    url = f"{API_BASE}/auth/login"
    data = json.dumps({"username": USER, "password": PWD}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return res.get("access_token", "")


def _read_figures() -> list[dict]:
    figs = []
    fig_dir = os.path.join(BENCH_DIR, "figures")
    if os.path.isdir(fig_dir):
        for fname in sorted(os.listdir(fig_dir)):
            if fname.endswith(".png"):
                with open(os.path.join(fig_dir, fname), "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                figs.append(
                    {
                        "name": fname,
                        "caption": fname.replace(".png", "").replace("_", " ").title(),
                        "png_base64": b64,
                    }
                )
    return figs


def main() -> None:
    with open(os.path.join(BENCH_DIR, "verdict.json")) as f:
        v = json.load(f)
    with open("runs/mcmp_poiseuille_M2.json") as f:
        r = json.load(f)

    got = v["got"]
    rel = v["rel_error"]
    markdown = f"""# LBM-MCMP-POISEUILLE-M2 Benchmark Verification — R2 (m30997)

## 1. Case Introduction
**Physics**: D2Q9 BGK Shan-Chen two-component (SC-MCMP) two-layer stratified
channel flow (rho_heavy=0.7 lower, rho_light=0.3 upper), driven by a uniform
body force G_x=5e-5.  Viscosity ratio M=2 (nu_lower=1/6, nu_upper=1/12,
tau 1.0/0.75).  Verifies the velocity profile (Q_total, u_interface), the
interface staying at its initial fraction f=0.5, and the spurious transverse
current against the Huang-Krafcyk-Luo (2011) closed-form two-layer Poiseuille
solution (Phys. Rev. E 84, 026707).

**Geometry**: ny=33, H=31 (half-way wall convention), h=15.5, f=0.5.
**Parameters**: G_12=-2.5, force_scheme=guo, pseudopotential=linear (psi=rho),
wall_mode=mirror, u_eq=self (viscous diverges for |G_12|>=2 with unequal tau),
steps=30000.

## 2. Methodology
- **Solver**: TensorLBM `tensorlbm.multiphase.collide_sc_two_component`
  (same collision/streaming/bounce-back/Guo-force path as the verified
  `benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py` harness).
- **Reference**: `analytic.py::layered_poiseuille(ny=33, h=15.5, G_x=5e-5,
  nu_lower=1/6, nu_upper=1/12, H=31)` — closed form re-computed in this
  worktree (Q_total=1.024066, u_interface=0.047625), design refs confirmed.
- **Gates**: Q_total/u_interface/interface_position rel_err <= 10%;
  spurious_current = max|u_y,mix|/max|u_x,mix| < 0.005; finite + stratified.

## 3. Results (machine-written, zero hand-copy)
| Quantity | Reference | Simulated | Rel. Error | Gate | Status |
|---|---|---|---|---|---|
| Q_total | 1.024066 | {got["Q_total"]:.6f} | {rel["Q_total"] * 100:.2f}% | <=10% | {"PASS" if v["gates"]["Q_total"] else "FAIL"} |
| u_interface | 0.047625 | {got["u_interface"]:.6f} | {rel["u_interface"] * 100:.2f}% | <=10% | {"PASS" if v["gates"]["u_interface"] else "FAIL"} |
| interface_position | 0.500000 | {got["interface_position"]:.6f} | {rel["interface_position"] * 100:.2f}% | <=10% | {"PASS" if v["gates"]["interface_position"] else "FAIL"} |
| spurious_current | <0.005 | {got["spurious_current"]:.6f} | — | <0.005 | {"PASS" if v["gates"]["spurious_current"] else "FAIL"} |

Sanity: finite={v["gates"]["finite"]}, stratified={v["gates"]["stratified"]}
(phi_contrast={got["phi_contrast"]:.3f}), steady={got["steady"]}.
u_max_mix={got["u_max_mix"]:.6f}, spurious_mix={got["spurious_mix"]:.6f}.

## 4. Figures
- `velocity_profile.png`: mixture x-velocity profile vs the analytic
  two-layer Poiseuille solution (rows 0..32).
- `interface_profile.png`: heavy-component fraction (alpha) profile showing
  the stratified interface at f=0.5.

## 5. Root-cause analysis & sensitivity (this round)
**Root cause of the spurious-current FAIL**: the SC-MCMP force discretisation
at G_12=-2.5 drives a parasitic transverse vortex pair at the interface
(max|u_y,mix| = {got["spurious_mix"]:.4f}, ratio {got["spurious_current"]:.3f}
= 32x above the 0.005 gate).  The vortex is the O(h^2) residual of the
D2Q9 reverse-gather force stencil; it is not a transient (the ratio is
constant from step 1500 to 30000).

**G_12 sensitivity** (30000-step runs, ny=33, all other params pinned):
| G_12 | Q_err | u_ifc_err | sp_ratio | phi | verdict |
|---|---|---|---|---|---|
| -2.5 (pinned) | 4.74% | 2.35% | 0.159 | 1.00 | FAIL (spurious) |
| -2.2 | 6.31% | 5.73% | 0.050 | 1.00 | FAIL (spurious) |
| -2.08 | 7.63% | 9.81% | 0.016 | 0.97 | FAIL (spurious) |
| -2.025 | 8.55% | 13.58% | 0.004 | 0.55 | FAIL (u_ifc) |

The spurious ratio drops below the 0.005 gate only at G_12<=-2.025 (the
stratification boundary), but there the u_interface error rises above the 10%
gate — the u_interface and spurious gates are **mutually exclusive at ny=33**.

**Other levers tested** (all fail or diverge):
- `sc_form=edm` / `pressure_tensor`: diverge at step ~31-35 for |G_12|>=2.2
  (numerical instability of the well-balanced pair-force split).
- `u_eq=mixture` / `viscous`: spurious ratio 0.30 / 0.29 (worse than self).
- `force_scheme=shift`: ratio 0.164 (no improvement).
- `interface_width` 3..8: no change (the SC force sharpens the interface to
  the same ~2-3-row width regardless of the initial tanh width).

## 6. Verdict & required conditions
**FAIL (honest)** — the spurious-current gate (0.005) is not reachable by the
SC-MCMP model at ny=33 with any G_12 that keeps the interface stratified.

Required conditions to pass (documented in the R2-R5 ledgers):
1. **Finer grid + lower |G_12|**: at ny=49, G_12=-2.0 the R2 ledger records
   spurious ratio 0.0019 (<0.005) with phi=0.67 (stratified) — the spurious
   current decays steeply with grid resolution.
2. **Different model**: the free-energy binary LBM (Swift et al. 1996,
   selected in R5) achieves S_ifc/u_max = 7.8e-5 (98% below the gate).

Regression test `tests/test_mcmp_poiseuille_m2_regression.py` (5 tests,
84.7s) pins the honest-FAIL state: Q/u_ifc/ifc_pos gates pass, the spurious
gate is asserted above the threshold so a future solver change that drops it
below the gate is caught as a regression.

## 7. Artifacts
- `benchmarks/LBM-MCMP-POISEUILLE-M2/verdict.json` (mission_id=30997, round=2)
- `runs/mcmp_poiseuille_M2.json` (full run record)
- `tests/test_mcmp_poiseuille_m2_regression.py` (regression test)
"""

    report = {
        "title": "LBM-MCMP-POISEUILLE-M2 Benchmark R2 (m30997): honest FAIL — spurious-current gate not reachable at ny=33",
        "summary": (
            "SC-MCMP two-layer Poiseuille (M=2) vs Huang-Krafcyk-Luo 2011: "
            f"Q_total err {rel['Q_total'] * 100:.2f}% (PASS), u_interface err "
            f"{rel['u_interface'] * 100:.2f}% (PASS), ifc_pos err "
            f"{rel['interface_position'] * 100:.2f}% (PASS); spurious current "
            f"{got['spurious_current']:.3f} vs 0.005 gate (FAIL). Root cause: "
            "SC-MCMP force discretisation at G_12=-2.5; u_interface and spurious "
            "gates are mutually exclusive at ny=33. Required: ny>=49 + |G_12|<=2.0 "
            "or the free-energy model (R5)."
        ),
        "scenario_key": "LBM-MCMP-POISEUILLE-M2",
        "mission_id": 30997,
        "tags": [
            "TensorLBM",
            "benchmark",
            "multiphase",
            "poiseuille",
            "SC-MCMP",
            "spurious-current",
        ],
        "markdown": markdown,
        "figures": _read_figures(),
    }

    token = _login()
    url = f"{API_BASE}/tensor/reports"
    req = urllib.request.Request(
        url,
        data=json.dumps(report).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req) as resp:
        print(f"Report posted: {resp.status}")


if __name__ == "__main__":
    main()

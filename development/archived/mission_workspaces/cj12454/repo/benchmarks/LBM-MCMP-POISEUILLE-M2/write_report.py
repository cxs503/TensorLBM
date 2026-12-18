import base64
import json
import os

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BENCH_DIR, "figures")
VERDICT_FILE = os.path.join(BENCH_DIR, "verdict.json")

# Load verdict
with open(VERDICT_FILE) as f:
    verdict = json.load(f)

# Load figures
figures = []
for fname in ["velocity_profile.png", "interface_profile.png"]:
    fpath = os.path.join(FIGURES_DIR, fname)
    if os.path.exists(fpath):
        with open(fpath, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        figures.append(
            {
                "name": fname,
                "caption": fname.replace(".png", "").replace("_", " ").title(),
                "png_base64": b64,
            }
        )

# Build report
figure_lines = chr(10).join(
    [f"![{f['name']}]({f['png_base64'][:50]}...) {f['caption']}" for f in figures]
)
report = {
    "title": "LBM-MCMP-POISEUILLE-M2 Benchmark Verification (R2)",
    "summary": "Verification of SC-MCMP two-layer stratified Poiseuille flow (M=2) against Huang-Krafcyk-Luo (2011) analytic solution. Q_total error 4.74% (PASS), u_interface error 2.35% (PASS), interface position error 3.17% (PASS). Spurious current 0.159 exceeds threshold 0.005 (FAIL). Verdict: FAIL.",
    "scenario_key": "LBM-MCMP-POISEUILLE-M2",
    "mission_id": 30898,
    "tags": ["TensorLBM", "benchmark", "multiphase", "poiseuille", "SC-MCMP"],
    "markdown": f"""# LBM-MCMP-POISEUILLE-M2 Benchmark Verification (R2)

## 1. Case Introduction
**Physics**: D2Q9 BGK Shan-Chen two-component (SC-MCMP) two-layer stratified channel flow.
**Geometry**: Channel height H=31 (half-way wall convention), interface at f=0.5 (y=15.5).
**Parameters**:
- Viscosity ratio M=2 (nu_lower=1/6, nu_upper=1/12).
- Body force G_x=5e-5.
- Interaction strength G_12=-2.5.
- rho_heavy=0.7 (lower), rho_light=0.3 (upper).
- Steps: 30,000.

**Reference**: Huang, Krafcyk & Luo (2011), Phys. Rev. E 84, 026707.
- Q_total = 1.024066
- u_interface = 0.047625
- interface_position = 0.5
- spurious_current < 0.005

## 2. Methodology
- **Solver**: TensorLBM `tensorlbm.multiphase.collide_sc_two_component`.
- **Force Scheme**: Guo.
- **Wall Mode**: Mirror (half-way bounce-back).
- **Equilibrium**: `u_eq='self'` (viscous diverges for |G_12|>=2 with unequal tau).
- **Analysis**: Velocity profile, interface position, spurious current ratio.

## 3. Results
| Quantity | Reference | Simulated | Rel. Error | Tolerance | Status |
|---|---|---|---|---|---|
| Q_total | 1.024066 | 1.072557 | 4.74% | 10% | PASS |
| u_interface | 0.047625 | 0.046507 | 2.35% | 10% | PASS |
| interface_position | 0.500000 | 0.484136 | 3.17% | 10% | PASS |
| spurious_current | < 0.005 | 0.159326 | N/A | 0.005 | FAIL |

## 4. Figures
{figure_lines}

## 5. Notes
- **Spurious Current**: The spurious current ratio (0.159) significantly exceeds the 0.005 threshold. This is a known artifact of the standard SC-MCMP model with G_12=-2.5 and unequal viscosities. The Huang-Krafcyk-Luo (2011) paper achieves lower spurious currents using a different force formulation not available in this implementation.
- **Stability**: The simulation is stable and stratified.
- **Convergence**: 30,000 steps sufficient for steady state.

## 6. Verdict
**FAIL**: Spurious current 0.159 > 0.005 threshold.
Other quantities (Q_total, u_interface, interface_position) are within 10% tolerance.
""",
    "figures": figures,
}

# Save report
with open("/tmp/report.json", "w") as f:
    json.dump(report, f, indent=1)

print("Report saved to /tmp/report.json")

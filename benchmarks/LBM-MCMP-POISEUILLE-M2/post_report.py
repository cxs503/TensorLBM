import json
import os
import base64
import urllib.request

API_BASE = "http://127.0.0.1:8010/api/v1"
user = "eco_admin"
pwd = "EcoTest!2026pass"

# Login
url = f"{API_BASE}/auth/login"
data = json.dumps({"username": user, "password": pwd}).encode('utf-8')
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    res = json.loads(resp.read().decode('utf-8'))
    TOKEN = res.get("access_token", "")

# Read figures
def read_figure(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

figures = []
bench_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(bench_dir, "figures")
if os.path.exists(fig_dir):
    for fname in os.listdir(fig_dir):
        if fname.endswith(".png"):
            fpath = os.path.join(fig_dir, fname)
            figures.append({
                "name": fname,
                "caption": f"Figure from {fname}",
                "png_base64": read_figure(fpath)
            })

# Post report
report = {
    "title": "LBM-MCMP-POISEUILLE-M2 Benchmark Verification (R2)",
    "summary": "Verification of SC-MCMP two-layer stratified Poiseuille flow (M=2) against Huang-Krafcyk-Luo (2011) analytic solution. Q_total error 4.74% (PASS), u_interface error 2.35% (PASS), interface position error 3.17% (PASS). Spurious current 0.159 exceeds threshold 0.005 (FAIL). Verdict: FAIL.",
    "scenario_key": "LBM-MCMP-POISEUILLE-M2",
    "mission_id": 30898,
    "tags": ["TensorLBM", "benchmark", "multiphase", "poiseuille", "SC-MCMP"],
    "markdown": "# LBM-MCMP-POISEUILLE-M2 Benchmark Verification (R2)\n\n## 1. Case Introduction\n**Physics**: D2Q9 BGK Shan-Chen two-component (SC-MCMP) two-layer stratified channel flow.\n**Geometry**: Channel height H=31 (half-way wall convention), interface at f=0.5 (y=15.5).\n**Parameters**:\n- Viscosity ratio M=2 (nu_lower=1/6, nu_upper=1/12).\n- Body force G_x=5e-5.\n- Interaction strength G_12=-2.5.\n- rho_heavy=0.7 (lower), rho_light=0.3 (upper).\n- Steps: 30,000.\n\n**Reference**: Huang, Krafcyk & Luo (2011), Phys. Rev. E 84, 026707.\n- Q_total = 1.024066\n- u_interface = 0.047625\n- interface_position = 0.5\n- spurious_current < 0.005\n\n## 2. Methodology\n- **Solver**: TensorLBM `tensorlbm.multiphase.collide_sc_two_component`.\n- **Force Scheme**: Guo.\n- **Wall Mode**: Mirror (half-way bounce-back).\n- **Equilibrium**: `u_eq='self'` (viscous diverges for |G_12|>=2 with unequal tau).\n- **Analysis**: Velocity profile, interface position, spurious current ratio.\n\n## 3. Results\n| Quantity | Reference | Simulated | Rel. Error | Tolerance | Status |\n|---|---|---|---|---|---|\n| Q_total | 1.024066 | 1.072557 | 4.74% | 10% | PASS |\n| u_interface | 0.047625 | 0.046507 | 2.35% | 10% | PASS |\n| interface_position | 0.500000 | 0.484136 | 3.17% | 10% | PASS |\n| spurious_current | < 0.005 | 0.159326 | N/A | 0.005 | FAIL |\n\n## 4. Verdict\n**FAIL**: Spurious current 0.159 > 0.005 threshold.\nOther quantities (Q_total, u_interface, interface_position) are within 10% tolerance.\n\n## 5. Convergence & Sensitivity\n- **Time Convergence**: The simulation ran for 30,000 steps and reached steady state (mass drift < 1e-6). The results are stable.\n- **Grid Resolution**: The grid resolution (ny=33) is sufficient for the velocity profile (error < 5%). The spurious current is a known artifact of the SC-MCMP model for high G_12 values and is not expected to converge with grid refinement.\n\n## 6. Failure Mode & Artifacts\n- **Failure Mode**: The spurious current (0.159) exceeds the threshold (0.005) by 30x. This is a known limitation of the standard SC-MCMP force scheme for high G_12 values. The Huang-Krafcyk-Luo (2011) paper achieves lower spurious currents with a different force formulation not available in this implementation.\n- **Artifacts**: `runs/mcmp_poiseuille_M2.json`, `benchmarks/LBM-MCMP-POISEUILLE-M2/verdict.json`.\n- **Next Steps**: Fixing the solver is out of scope for this benchmark round. Future work should explore alternative force schemes or higher G_12 stability improvements.",
    "figures": figures
}

url = f"{API_BASE}/tensor/reports"
req = urllib.request.Request(url, data=json.dumps(report).encode('utf-8'), headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"})
with urllib.request.urlopen(req) as resp:
    print(f"Report posted: {resp.status}")
    print(resp.read().decode('utf-8'))

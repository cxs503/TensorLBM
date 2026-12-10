import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
WORKTREE_DIR = os.path.dirname(os.path.dirname(BENCH_DIR))
RUNS_DIR = os.path.join(WORKTREE_DIR, "runs")
RESULTS_FILE = os.path.join(RUNS_DIR, "mcmp_poiseuille_M2.json")
FIGURES_DIR = os.path.join(BENCH_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load results
with open(RESULTS_FILE) as f:
    res = json.load(f)

# Load verdict
with open(os.path.join(BENCH_DIR, "verdict.json")) as f:
    verdict = json.load(f)

# Update verdict
verdict["mission_id"] = 30898
verdict["round"] = 2
verdict["repro_cmd"] = (
    "PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-M2/run.py --out runs/mcmp_poiseuille_M2.json"
)
with open(os.path.join(BENCH_DIR, "verdict.json"), "w") as f:
    json.dump(verdict, f, indent=1)

# Extract data for plotting
u_mix_prof = res["u_profile_mix"]
analytic_prof = res["analytic_profile"]
alpha_prof = res["alpha_profile"]
ny = len(u_mix_prof)
y = np.arange(ny)

# Plot 1: Velocity Profile
plt.figure(figsize=(8, 6))
plt.plot(u_mix_prof, y, "b-o", label="Simulated u_mix", markersize=4)
plt.plot(analytic_prof, y, "r--", label="Analytic (Huang-Krafcyk-Luo 2011)", linewidth=2)
plt.xlabel("u_x (lattice units)")
plt.ylabel("y (lattice units)")
plt.title("Velocity Profile: Two-layer Stratified Poiseuille (M=2)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "velocity_profile.png"))
plt.close()

# Plot 2: Interface Profile
plt.figure(figsize=(8, 6))
plt.plot(alpha_prof, y, "g-s", label="Simulated alpha", markersize=4)
plt.axhline(y=15.5, color="k", linestyle=":", label="Initial Interface (y=15.5)")
plt.xlabel("alpha (volume fraction)")
plt.ylabel("y (lattice units)")
plt.title("Interface Profile: Alpha vs y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "interface_profile.png"))
plt.close()

print("Plots generated.")
print(f"Verdict updated: mission_id={verdict['mission_id']}, round={verdict['round']}")

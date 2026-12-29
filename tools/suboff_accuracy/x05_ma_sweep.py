"""X05: Ma 阶梯热力学一致性验证工具。

针对 Ma=0.025/0.05/0.1，在 D3Q19 周期盒中验证密度相对波动
(std(rho)/mean(rho)) 与 Ma² 成正比（R²≥0.95）。

用法:
    PYTHONPATH=src python tools/suboff_accuracy/x05_ma_sweep.py [--nx 20] [--steps 200]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d, C
from tensorlbm._lattice3d_primitives import stream_permute


def run_ma_sweep(
    nx: int = 20,
    ny: int = 20,
    nz: int = 20,
    ma_values: list[float] | None = None,
    steps: int = 200,
    warmup: int = 50,
    device: str = "cpu",
    output_dir: str = "/tmp/x05_ma_sweep",
) -> dict:
    """Run Ma sweep and return results dict."""
    if ma_values is None:
        ma_values = [0.025, 0.05, 0.1]

    device = torch.device(device)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Precompute shifts for D3Q19
    shifts = [(0, 0, 0)] + [(c[0].item(), c[1].item(), c[2].item()) for c in C[1:]]

    results = {"ma_values": ma_values, "grid": f"{nx}x{ny}x{nz}", "steps": steps, "points": []}

    for ma in ma_values:
        cs = 1.0 / math.sqrt(3.0)
        u_amp = ma * cs
        tau = 0.6  # fixed tau for stability

        # Taylor-Green vortex initial condition to generate density fluctuations
        x = torch.arange(nx, dtype=torch.float64, device=device).view(1, 1, -1).expand(nz, ny, nx) * 2 * math.pi / nx
        y = torch.arange(ny, dtype=torch.float64, device=device).view(1, -1, 1).expand(nz, ny, nx) * 2 * math.pi / ny
        z = torch.arange(nz, dtype=torch.float64, device=device).view(-1, 1, 1).expand(nz, ny, nx) * 2 * math.pi / nz

        rho0 = torch.ones(nz, ny, nx, device=device, dtype=torch.float64)
        ux0 = u_amp * torch.sin(x) * torch.cos(y) * torch.cos(z)
        uy0 = -u_amp * torch.cos(x) * torch.sin(y) * torch.cos(z)
        uz0 = -u_amp * torch.cos(x) * torch.cos(y) * torch.sin(z)
        f = equilibrium3d(rho0, ux0, uy0, uz0, device=device)

        spatial_std_history = []

        for step in range(steps):
            # Collision
            rho, ux, uy, uz = macroscopic3d(f, device=device)
            f_eq = equilibrium3d(rho, ux, uy, uz, device=device)
            f = f - (f - f_eq) / tau

            # Streaming
            f = stream_permute(f, shifts)

            # Record spatial std of density
            if step >= warmup:
                spatial_std_history.append(rho.std().item())

        # Analyze
        std_arr = np.array(spatial_std_history)
        mean_std = std_arr.mean()
        mean_rho_ref = 1.0
        rel_fluct = mean_std / mean_rho_ref

        results["points"].append({
            "ma": ma,
            "ma_sq": ma ** 2,
            "mean_rho_ref": float(mean_rho_ref),
            "mean_spatial_std": float(mean_std),
            "rel_fluct": float(rel_fluct),
            "n_samples": len(spatial_std_history),
        })

    # Fit log(rel_fluct) vs log(Ma^2)
    ma_sq = np.array([p["ma_sq"] for p in results["points"]])
    rel_fluct = np.array([p["rel_fluct"] for p in results["points"]])
    log_ma_sq = np.log(ma_sq)
    log_rf = np.log(rel_fluct)

    # Linear fit
    n = len(log_ma_sq)
    sum_x = log_ma_sq.sum()
    sum_y = log_rf.sum()
    sum_xy = (log_ma_sq * log_rf).sum()
    sum_x2 = (log_ma_sq ** 2).sum()
    denom = n * sum_x2 - sum_x ** 2
    if abs(denom) < 1e-12:
        slope = 0.0
        intercept = 0.0
        r2 = 0.0
    else:
        slope = (n * sum_xy - sum_x * sum_y) / denom
        intercept = (sum_y - slope * sum_x) / n
        y_pred = slope * log_ma_sq + intercept
        ss_res = ((log_rf - y_pred) ** 2).sum()
        ss_tot = ((log_rf - log_rf.mean()) ** 2).sum()
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    results["fit"] = {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}
    results["pass"] = bool(r2 >= 0.95)

    # Save
    json_path = out / "x05_ma_sweep.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {json_path}")
    print(f"R² = {r2:.4f}, slope = {slope:.4f}, pass = {results['pass']}")

    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nx", type=int, default=20)
    p.add_argument("--ny", type=int, default=20)
    p.add_argument("--nz", type=int, default=20)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="/tmp/x05_ma_sweep")
    args = p.parse_args()
    sys.exit(0 if run_ma_sweep(
        nx=args.nx, ny=args.ny, nz=args.nz,
        steps=args.steps, warmup=args.warmup,
        device=args.device, output_dir=args.output
    )["pass"] else 1)

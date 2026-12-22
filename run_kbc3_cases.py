"""Run KBC3 channel flow simulations for all required cases."""
import json
import os
import sys
import torch
import numpy as np
from src.tensorlbm.channel_kbc3 import run_channel_simulation, validate_against_dns

def main():
    cases = [
        # (nx, ny, nz, re_tau, tau, omega_b, num_steps, warmup_steps, label, alpha_fixed)
        (64, 33, 32, 180, 0.8, 1.0, 20000, 5000, "Re180_NY33", None),
        (64, 49, 32, 395, 0.8, 1.0, 20000, 5000, "Re395_NY49", None),
        (64, 65, 32, 590, 0.8, 1.0, 20000, 5000, "Re590_NY65", None),
        (64, 33, 32, 180, 0.8, 1.0, 20000, 5000, "Re180_NY33_alpha1", 1.0),  # Negative control
    ]

    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)

    for nx, ny, nz, re_tau, tau, omega_b, num_steps, warmup_steps, label, alpha_fixed in cases:
        print(f"Running {label}...")
        try:
            res = run_channel_simulation(
                nx=nx, ny=ny, nz=nz, re_tau=re_tau, tau=tau, omega_b=omega_b,
                num_steps=num_steps, warmup_steps=warmup_steps, device="cpu",
                alpha_fixed=alpha_fixed
            )
            # Validate
            if re_tau in [180, 395, 590] and alpha_fixed is None:
                val = validate_against_dns(res, re_tau)
                res["validation"] = val
            
            # Save
            out_path = os.path.join(results_dir, f"{label}.json")
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)
            print(f"Saved {out_path}")
        except Exception as e:
            print(f"Failed {label}: {e}")
            import traceback
            traceback.print_exc()

    print("All done.")

if __name__ == "__main__":
    main()

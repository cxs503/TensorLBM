"""X290 H4 Domain Sensitivity Micro-Run.

This script runs a container micro-example for the H4 lane (domain size sensitivity).
It uses the existing `run_suboff_domain_convergence_study` runner with three domain levels.
"""

import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tensorlbm.suboff_domain_convergence_study import (
    DomainConvergenceStudyConfig,
    DomainLevel,
    run_suboff_domain_convergence_study,
)


def main():
    # Define three domain levels for L=20/30/40
    # nx=48/64/80 (approx 2.4L/2.13L/2L), ny=nz=20
    levels = (
        DomainLevel(level_id="L20_d48", nx=48, ny=20, nz=20),
        DomainLevel(level_id="L20_d64", nx=64, ny=20, nz=20),
        DomainLevel(level_id="L20_d80", nx=80, ny=20, nz=20),
    )

    config = DomainConvergenceStudyConfig(
        domain_levels=levels,
        hull_length=20.0,
        n_steps=100,
        warmup=20,
        u_in=0.06,
        re=200.0,
        device="cpu",
    )

    print(f"Running H4 domain sensitivity study with config: {config}")
    result = run_suboff_domain_convergence_study(config)

    # Save results
    output_path = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy" / "X290_h4_domain_sensitivity.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_path}")
    print(f"Status: {result.get('status')}")
    print(f"Per-level Ct: {[r['ct_mean'] for r in result.get('per_level_results', [])]}")

    # Compute relative changes
    ct_values = [r['ct_mean'] for r in result.get('per_level_results', [])]
    if len(ct_values) >= 2:
        rel_changes = [abs(ct_values[i+1] - ct_values[i]) / abs(ct_values[i]) for i in range(len(ct_values)-1)]
        print(f"Relative Ct changes: {rel_changes}")
        max_rel_change = max(rel_changes)
        if max_rel_change < 0.05:
            print("PASS: Max relative change < 5%")
        else:
            print(f"FAIL: Max relative change {max_rel_change} >= 5%")

    return result


if __name__ == "__main__":
    main()

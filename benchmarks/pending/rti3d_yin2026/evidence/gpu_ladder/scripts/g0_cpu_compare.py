"""Compare GPU preflight receipts with the deterministic CPU receipts under evidence/p1.

Usage: python g0_cpu_compare.py <preflight.json> <cpu evidence/p1 dir> [<preflight.json> <dir> ...]
Prints the differences of the gated quantities (max Mach, mode amplitude, mixing width, sigma
relative error) against the tolerances gpu_preflight.py applies: FP64 1e-6 absolute on max Mach
and 1e-5*max(|ref|, 0.1) elsewhere; FP32 2e-4 and 1e-2.
"""

import json
import os
import sys

GATED = ("mode_amplitude", "mixing_width_over_w", "sigma_relative_error")
EXTRA = (
    "spike_z_over_w",
    "bubble_z_over_w",
    "kinetic",
    "c_dsm",
    "nu_t_max",
    "dp",
    "sigma_recovered",
)


def compare(pre_path, cpu_dir):
    pre = json.load(open(pre_path))
    fp64 = pre["dtype"] == "fp64"
    ma_tol = 1e-6 if fp64 else 2e-4
    rel_tol = 1e-5 if fp64 else 1e-2
    print(
        f"== {os.path.basename(os.path.dirname(pre_path))}: dtype {pre['dtype']}"
        f" preflight_pass {pre['preflight_pass']} scientific_verified {pre['scientific_verified']}"
    )
    for name, v in pre["runs"].items():
        ref = json.load(open(os.path.join(cpu_dir, name, "result.json")))
        act = v["result"]
        if act is None:
            print(f"{name:14s} runner produced no result; issues {v['issues']}")
            continue
        dma = abs(act["max_ma"] - ref["max_ma"])
        worst = dma / ma_tol
        parts = [f"max|dMa| {dma:.3e} (tol {ma_tol:.0e}, |d|/tol {worst:.2e})"]
        for k in GATED:
            if k in ref["final"]:
                d = abs(act["final"][k] - ref["final"][k])
                tol = rel_tol * max(abs(ref["final"][k]), 0.1)
                worst = max(worst, d / tol)
                parts.append(
                    f"{k} {act['final'][k]:.12g} vs {ref['final'][k]:.12g} (|d|/tol {d / tol:.2e})"
                )
        extra = ", ".join(
            f"{k} {act['final'][k] - ref['final'][k]:+.3e}"
            for k in EXTRA
            if k in ref["final"] and k in act["final"]
        )
        print(
            f"{name:14s} steps {act['actual_steps']}/{ref['actual_steps']} health {act['health_pass']}; "
            + "; ".join(parts)
        )
        print(
            f"{'':14s} worst |d|/tol {worst:.3e}; GPU-CPU final deltas: {extra}; issues {v['issues']}"
        )


def main():
    args = sys.argv[1:]
    if len(args) < 2 or len(args) % 2:
        raise SystemExit(__doc__)
    for i in range(0, len(args), 2):
        compare(args[i], args[i + 1])


if __name__ == "__main__":
    main()

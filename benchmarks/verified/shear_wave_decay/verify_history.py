"""Replay two periodic shear grids and compare full histories with viscous decay."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from run import judge, run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = []
    for size in (64, 128):
        scale = (size // 64) ** 2
        case = run_case(size, 0.8, 0.05, 2048 * scale, 32 * scale,
                        dtype="float64", threads=1, compile_mode=None)
        del case["wall_sec"]  # Archive reproducible observables only.
        t = np.asarray(case["times"])
        attenuation = np.exp(-0.1 * (2 * math.pi / size) ** 2 * t)
        amplitude = np.asarray(case["umaxs"]) / 0.05
        energy = np.asarray(case["energies"]) / (0.05**2 / 4)
        case["max_amplitude_error_over_initial"] = float(np.max(abs(amplitude - attenuation)))
        case["max_energy_error_over_initial"] = float(np.max(abs(energy - attenuation**2)))
        cases.append(case)
    judgement = judge(cases)
    passed = judgement["verified"] and all(
        c["max_amplitude_error_over_initial"] < 0.01
        and c["max_energy_error_over_initial"] < 0.01
        and math.isclose(c["e0_meas"], c["e0_theory"], rel_tol=1e-12)
        for c in cases
    )
    args.output.write_text(json.dumps(dict(cases=cases, judgement=judgement, passed=passed),
                                      indent=2, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

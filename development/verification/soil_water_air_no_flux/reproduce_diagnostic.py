"""Reproduce the conservative-wall repair diagnostic; this is not a physics gate.

From the repository root, with torch installed::

    PYTHONPATH=src python development/verification/soil_water_air_no_flux/reproduce_diagnostic.py

The original solver is loaded read-only from Git.  This allows replay of its
actual numerical defect without changing the working tree or approximating
the old algorithm with the repaired solver.  Git object ``6ffe3fd`` is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import torch

from tensorlbm import cac_lbm2d as cac
from tensorlbm.wetting import ladder

ROOT = Path(__file__).resolve().parents[3]
BASE = "6ffe3fd561bcc516c6b0d4655cbb09ac715748bd"


def baseline_solver():
    dependency = subprocess.check_output(["git", "show", f"{BASE}:src/tensorlbm/d2q9.py"], cwd=ROOT)
    if dependency != (ROOT / "src/tensorlbm/d2q9.py").read_bytes():
        raise RuntimeError("baseline d2q9 dependency differs; replay from the pinned checkout")
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:src/tensorlbm/cac_lbm2d.py"], cwd=ROOT, text=True
    )
    module = types.ModuleType("tensorlbm._original_cac_wetting_diagnostic")
    module.__package__ = "tensorlbm"
    sys.modules[module.__name__] = module
    exec(compile(source, f"git:{BASE}:cac_lbm2d.py", "exec"), module.__dict__)
    return module, hashlib.sha256(source.encode()).hexdigest()


def wall_mass_case(module, closure, label):
    shape = (40, 48)
    mask = module.solid_plate(shape, 2, "bottom") | module.solid_plate(shape, 2, "top")
    sim = module.CAC2D(
        shape,
        rho_l=1.0,
        rho_g=0.1,
        mu_l=0.1,
        mu_g=0.01,
        sigma=0.02,
        width=4.0,
        mobility=0.05,
        axes="wp",
        wall_mask=mask,
        wall_phi_policy="contact",
        contact_angle_deg=60.0,
        wall_contact_closure=closure,
        dtype=torch.float64,
    )
    sim.initialize(
        module.init_phi_droplet(shape, 10.0, 4.0, center=(-3.5, 24), dtype=torch.float64)
    )
    mass_initial = float(sim.f.sum(0)[sim.fluid_mask].sum())
    start = time.perf_counter()
    for _ in range(200):
        sim.step()
    wall_seconds = time.perf_counter() - start
    mass_final = float(sim.f.sum(0)[sim.fluid_mask].sum())
    result = {
        "label": label,
        "shape": list(shape),
        "radius": 10,
        "center": [-3.5, 24],
        "steps": 200,
        "parameters": {
            "rho_l": 1,
            "rho_g": 0.1,
            "mu_l": 0.1,
            "mu_g": 0.01,
            "sigma": 0.02,
            "width": 4,
            "mobility": 0.05,
            "angle_deg": 60,
            "axes": "wp",
            "dtype": "float64",
        },
        "mass_initial": mass_initial,
        "mass_final": mass_final,
        "mass_drift_rel": (mass_final - mass_initial) / mass_initial,
        "diagnostics": module.diagnostics(sim),
        "wall_seconds": wall_seconds,
    }
    print(label, result["mass_drift_rel"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/soil_water_air_capillary/jurin_diagnostic.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    original, base_sha = baseline_solver()
    sources = ("src/tensorlbm/cac_lbm2d.py", "src/tensorlbm/wetting/ladder.py")
    report = {
        "status": "diagnostic_not_domain_validated",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": BASE,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cpu_threads": 1,
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources
        },
        "base_solver_sha256": base_sha,
        "wall_mass_diagnostic": [
            wall_mass_case(original, "population", "base_population"),
            wall_mass_case(original, "potential", "base_potential"),
            wall_mass_case(cac, "no_flux", "new_no_flux"),
        ],
        "jurin_diagnostic": [],
        "limitations": [
            "The CAC hydrodynamic phases are incompressible; no trapped-air pressure/EOS validation is claimed.",
            "Density ratio is 10, not a real ambient air-water density ratio.",
            "The finite periodic reservoir has its own meniscus curvature, so the infinite-reservoir Jurin formula is not the acceptance reference.",
            "Jurin is a diagnostic trajectory, not an accepted equilibrium or experimental benchmark.",
            "Legacy closures were executed from the base source, not emulated by the new boundary condition.",
        ],
    }
    for theta in (60.0, 90.0):
        result = ladder.jurin(
            theta_deg=theta,
            sigma=0.02,
            shape=(80, 64),
            gap=16,
            pool=16,
            gravity=2e-4,
            steps=3000,
            sample_every=500,
            mu_l=0.1,
            mu_g=0.01,
            headspace=8,
            immersion=8,
            closure="no_flux",
            dtype=torch.float64,
        )
        report["jurin_diagnostic"].append(result)
        print("jurin", theta, result["traj"][-1]["h"], result["mass_drift_rel"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()

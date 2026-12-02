#!/usr/bin/env python3
"""Evolve LBM fields and measure capillary pressure, wall angle and phase balance.

All measured values come from the CAC distributions.  Analytic references are
kept separate.  Every contact run starts at 90 degrees, including the 60 and
120 degree targets, so setting the initial cap is not the verification.
Grid studies use diffusive scaling: dx~1/s, dt~1/s**2, sigma_lattice~1/s.
Neither density ratio nor physical air compressibility is promoted by this test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm import cac_lbm2d as cac
from tensorlbm.wetting import metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE_PATHS = (
    "src/tensorlbm/cac_lbm2d.py",
    "src/tensorlbm/d2q9.py",
    "src/tensorlbm/wetting/metrics.py",
    "src/tensorlbm/verification/capillary_displacement.py",
    "benchmarks/soil_water_air_capillary/run.py",
    "benchmarks/soil_water_air_capillary/config.json",
)


def finite_json(value):
    """Make failure receipts JSON-compliant without changing their verdicts."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def scaled_inputs(config, case, scale):
    """Keep the same diffuse-interface problem under diffusive grid refinement."""
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("resolution scale must be finite and >= 1")
    common = dict(config["common"])
    common["sigma"] /= scale
    common["width"] *= scale
    spec = config[case]
    shape = tuple(round(n * scale) for n in spec["shape"])
    return common, shape, spec["radius"] * scale, round(spec["steps"] * scale**2)


def snapshot(sim):
    fields = cac.macro(sim)
    phi = fields["phi"][sim.fluid_mask]
    speed = torch.hypot(*fields["u"])[sim.fluid_mask]
    return {
        "step": sim.step_count,
        "liquid_volume": float(phi.sum()),
        "gas_volume": float((1.0 - phi).sum()),
        "phi_min": float(phi.min()),
        "phi_max": float(phi.max()),
        "max_speed": float(speed.max()),
        "finite": bool(
            torch.isfinite(sim.f).all()
            and torch.isfinite(sim.g).all()
            and torch.isfinite(phi).all()
            and torch.isfinite(speed).all()
            and torch.isfinite(fields["p"][sim.fluid_mask]).all()
        ),
    }


def balance(history):
    """Both phases in this closed/periodic box have exactly zero boundary flux."""
    out = {}
    for phase in ("liquid", "gas"):
        values = np.array([row[f"{phase}_volume"] for row in history])
        denominator = abs(float(values[0]))
        if denominator == 0:
            raise ValueError("the benchmark requires both phases initially present")
        out[phase] = {
            "initial_volume": float(values[0]),
            "final_volume": float(values[-1]),
            "max_relative_residual": float(np.max(np.abs(values - values[0])) / denominator),
            "boundary_flux": 0.0,
            "source": 0.0,
            "normalization": "initial volume of this phase",
        }
    return out


def integrate(sim, steps, sample_every, measure):
    if steps <= 0 or sample_every <= 0:
        raise ValueError("steps and sample_every must be positive")
    history = []
    while True:
        row = snapshot(sim)
        if row["finite"]:
            try:
                row.update(measure(sim))
            except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
                row["measurement_error"] = str(exc)
        history.append(row)
        if not row["finite"] or "measurement_error" in row or sim.step_count >= steps:
            break
        cac.run(sim, min(sample_every, steps - sim.step_count), sample_every=0)
    return history


def phase_gate(history, criteria):
    phase = balance(history)
    passed = all(
        math.isfinite(value["max_relative_residual"])
        and value["max_relative_residual"] <= criteria["phase_balance_relative"]
        for value in phase.values()
    )
    return phase, passed


def contact_case(config, target_angle, scale, closure):
    common, shape, radius, steps = scaled_inputs(config, "contact", scale)
    wall = round(2 * scale)
    mask = cac.solid_plate(shape, wall, "bottom") | cac.solid_plate(shape, wall, "top")
    y_wall = wall - 0.5
    sim = cac.CAC2D(
        shape,
        **common,
        axes="wp",
        wall_mask=mask,
        wall_phi_policy="contact",
        contact_angle_deg=target_angle,
        wall_contact_closure=closure,
        dtype=torch.float64,
    )
    initial_angle = config["contact"]["initial_angle_deg"]
    center = (y_wall - radius * math.cos(math.radians(initial_angle)), shape[1] / 2.0)
    sim.initialize(
        cac.init_phi_droplet(
            shape,
            radius,
            common["width"],
            center=center,
            dtype=torch.float64,
        )
    )

    def measure(state):
        phi = cac.macro(state)["phi"].numpy()
        fit = metrics.contact_angle_circle_fit(phi, y_wall)
        return {"angle_deg": fit.get("theta_deg", float("nan")), "circle_fit": fit}

    history = integrate(sim, steps, round(config["contact"]["sample_every"] * scale**2), measure)
    phase, mass_pass = phase_gate(history, config["criteria"])
    angle = history[-1].get("angle_deg", float("nan"))
    tail = np.array([row.get("angle_deg", float("nan")) for row in history[-3:]])
    error = abs(angle - target_angle)
    fit = history[-1].get("circle_fit", {})
    fit_error = fit.get("rms", math.inf) / fit.get("R_fit", 1.0)
    tail_ca = max(row["max_speed"] for row in history[-3:]) * common["mu_l"] / common["sigma"]
    checks = {
        "finite": all(row["finite"] for row in history),
        "completed_steps": history[-1]["step"] == steps,
        "phase_balance": mass_pass,
        "contact_angle": bool(error <= config["criteria"]["contact_absolute_error_deg"]),
        "circle_fit": bool(fit_error <= config["criteria"]["circle_fit_relative_rms"]),
        "stationary_flow": bool(tail_ca <= config["criteria"]["stationary_capillary_number"]),
        "stationary_tail": bool(
            len(history) >= 4 and np.ptp(tail) <= config["criteria"]["contact_tail_range_deg"]
        ),
    }
    return {
        "case": "contact",
        "closure": closure,
        "scale": scale,
        "inputs": {
            **common,
            "shape": list(shape),
            "steps": steps,
            "radius": radius,
            "initial_angle_deg": initial_angle,
            "target_angle_deg": target_angle,
        },
        "measurement": {
            "angle_deg": angle,
            "absolute_error_deg": error,
            "tail_range_deg": float(np.ptp(tail)),
            "circle_fit_relative_rms": fit_error,
            "tail_max_capillary_number": tail_ca,
        },
        "phase_balance": phase,
        "checks": checks,
        "passed": all(checks.values()),
        "history": history,
    }


def laplace_case(config, inclusion, scale):
    if inclusion not in {"droplet", "bubble"}:
        raise ValueError("inclusion must be droplet or bubble")
    common, shape, radius, steps = scaled_inputs(config, "laplace", scale)
    sim = cac.CAC2D(shape, **common, dtype=torch.float64, wall_contact_closure="no_flux")
    phi0 = cac.init_phi_droplet(shape, radius, common["width"], dtype=torch.float64)
    sim.initialize(phi0 if inclusion == "droplet" else 1.0 - phi0)

    def measure(state):
        fields = cac.macro(state)
        phi, pressure = fields["phi"], fields["p"]
        fraction = phi if inclusion == "droplet" else 1.0 - phi
        r_iso = math.sqrt(float((fraction > 0.5).sum()) / math.pi)
        inside, outside = pressure[fraction > 0.99], pressure[fraction < 0.01]
        if r_iso <= 0 or inside.numel() == 0 or outside.numel() == 0:
            raise ValueError(
                "both bulk-pressure bands and a positive inclusion radius are required"
            )
        dp = float(inside.mean() - outside.mean())
        reference = common["sigma"] / r_iso
        return {
            "radius_isocontour": r_iso,
            "pressure_jump": dp,
            "pressure_reference": reference,
            "relative_error": abs(dp / reference - 1.0),
        }

    history = integrate(sim, steps, round(config["laplace"]["sample_every"] * scale**2), measure)
    phase, mass_pass = phase_gate(history, config["criteria"])
    final = history[-1]
    tail = np.array([row.get("pressure_jump", float("nan")) for row in history[-3:]])
    ref = final.get("pressure_reference", float("nan"))
    tail_ca = max(row["max_speed"] for row in history[-3:]) * common["mu_l"] / common["sigma"]
    checks = {
        "finite": all(row["finite"] for row in history),
        "completed_steps": history[-1]["step"] == steps,
        "phase_balance": mass_pass,
        "stationary_flow": bool(tail_ca <= config["criteria"]["stationary_capillary_number"]),
        "laplace_pressure": bool(
            final.get("relative_error", math.inf) <= config["criteria"]["laplace_relative_error"]
        ),
        "stationary_tail": bool(
            len(history) >= 4
            and np.ptp(tail) / ref <= config["criteria"]["laplace_tail_range_over_reference"]
        ),
    }
    return {
        "case": "laplace",
        "inclusion": inclusion,
        "scale": scale,
        "inputs": {**common, "shape": list(shape), "steps": steps, "radius": radius},
        "measurement": {
            **{
                key: final.get(key)
                for key in (
                    "radius_isocontour",
                    "pressure_jump",
                    "pressure_reference",
                    "relative_error",
                )
            },
            "tail_max_capillary_number": tail_ca,
        },
        "phase_balance": phase,
        "checks": checks,
        "passed": all(checks.values()),
        "history": history,
    }


def provenance(config_path):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "base_commit": head,
        "source_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in SOURCE_PATHS
            if (ROOT / path).is_file()
        },
        "config_path": str(config_path.relative_to(ROOT))
        if config_path.is_relative_to(ROOT)
        else str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "dtype": "float64",
        "threads": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--case", choices=("all", "contact", "laplace"), default="all")
    parser.add_argument(
        "--scales", type=float, nargs="+", help="Explicit subset of resolution scales"
    )
    parser.add_argument(
        "--closure", choices=("no_flux", "population", "potential"), default="no_flux"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/soil_water_air_capillary/results.json"
    )
    parser.add_argument(
        "--require-pass", action="store_true", help="Exit nonzero on a physical gate failure"
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    if config.get("units") != "lattice" or config.get("schema_version") != 1:
        raise ValueError("this runner requires schema_version=1 and lattice units")
    torch.set_num_threads(1)
    start = time.monotonic()
    source_state = provenance(config_path)
    cases = []
    for case in ("laplace", "contact"):
        if args.case not in ("all", case):
            continue
        scales = args.scales or config[case]["resolution_scales"]
        variants = config[case]["target_angles_deg" if case == "contact" else "inclusions"]
        if not scales or not variants:
            raise ValueError(f"{case} must have at least one configured scale and variant")
        for scale in scales:
            for variant in variants:
                result = (
                    contact_case(config, variant, scale, args.closure)
                    if case == "contact"
                    else laplace_case(config, variant, scale)
                )
                cases.append(result)
                print(
                    json.dumps(
                        finite_json(
                            {
                                "case": case,
                                "variant": variant,
                                "scale": scale,
                                "passed": result["passed"],
                                "measurement": result["measurement"],
                            }
                        )
                    ),
                    flush=True,
                )
    if not cases:
        raise ValueError("no benchmark cases selected")
    sources_unchanged = source_state["source_sha256"] == provenance(config_path)["source_sha256"]
    passed = sources_unchanged and all(row["passed"] for row in cases)
    full_suite = (
        args.case == "all"
        and args.closure == "no_flux"
        and all(
            sorted(args.scales or config[case]["resolution_scales"])
            == sorted(config[case]["resolution_scales"])
            for case in ("contact", "laplace")
        )
    )
    report = finite_json(
        {
            "schema_version": 1,
            "evidence_kind": "evolved_lattice_boltzmann_fields",
            "scope": config["scope"],
            "criteria": config["criteria"],
            "provenance": source_state,
            "cases": cases,
            "acceptance": {
                "selected_cases_passed": passed,
                "selected_case_count": len(cases),
                "sources_unchanged_during_run": sources_unchanged,
                "full_configured_suite": full_suite,
                "soil_experiment_validated": False,
                "compressible_air_validated": False,
                "washburn_speed_validated": False,
            },
            "wall_time_seconds": time.monotonic() - start,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(str(args.output), flush=True)
    return 0 if passed or not args.require_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

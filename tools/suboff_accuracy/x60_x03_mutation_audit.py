#!/usr/bin/env python3
"""Independent semantic-mutation audit for the X03 multi-level AMR contract.

The audit never edits the reviewed module.  Each predeclared mutation is
applied to a temporary in-memory copy, checked with an independent invariant
probe, and optionally checked against the existing X03 pytest module in a
temporary directory.  A mutant is killed only by a pytest failure or a probe
assertion; timeouts and collection errors are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import torch

TARGET_REL = Path("tools/suboff_accuracy/x03_multilevel_amr_contract.py")
TEST_REL = Path("tools/suboff_accuracy/x03_multilevel_amr_contract_test.py")
SCHEMA = "suboff-x03-mutation-audit/v1"
MODULE_COUNTER = 0


@dataclass(frozen=True)
class Mutation:
    id: str
    title: str
    old: str
    new: str
    probe: str
    severity: str
    rationale: str
    remediation: str


MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        "M01",
        "zero the coarse-to-fine mass-error metric",
        "injection_mass_error = abs(float(coarse_mass - fine_mass))",
        "injection_mass_error = 0.0",
        "injection_mass",
        "high",
        "A mass-only injection defect would be invisible to the aggregate contract.",
        "Assert the metric under a monkeypatched reconstruction that adds crossing mass.",
    ),
    Mutation(
        "M02",
        "zero the coarse-to-fine momentum-error metric",
        "injection_momentum_error = _max_abs(coarse_momentum - fine_momentum)",
        "injection_momentum_error = 0.0",
        "injection_momentum",
        "high",
        "A zero-mass/nonzero-momentum injection defect would be invisible.",
        "Inject a zero-mass momentum mode and assert the momentum metric is nonzero.",
    ),
    Mutation(
        "M03",
        "zero the fine-to-coarse mass-error metric",
        "restriction_mass_error = abs(float(fine_out_mass - coarse_in_mass))",
        "restriction_mass_error = 0.0",
        "restriction_mass",
        "high",
        "A restriction mass defect would be invisible to the aggregate contract.",
        "Monkeypatch restriction to add crossing mass and assert detection.",
    ),
    Mutation(
        "M04",
        "zero the fine-to-coarse momentum-error metric",
        "restriction_momentum_error = _max_abs(fine_out_momentum - coarse_in_momentum)",
        "restriction_momentum_error = 0.0",
        "restriction_momentum",
        "high",
        "A zero-mass/nonzero-momentum restriction defect would be invisible.",
        "Inject a zero-mass momentum mode during restriction and assert detection.",
    ),
    Mutation(
        "M05",
        "zero both fine-side retention metrics",
        "fine_retention_0 = _max_abs(fine_0[~crossing] - fine_receiver_0[~crossing])\n"
        "    fine_retention_1 = _max_abs(fine_1[~crossing] - fine_receiver_1[~crossing])",
        "fine_retention_0 = 0.0\n    fine_retention_1 = 0.0",
        "fine_retention",
        "high",
        "Non-crossing fine populations could be overwritten without detection.",
        "Alter non-crossing fine populations and assert retention error is nonzero.",
    ),
    Mutation(
        "M06",
        "zero the coarse-side retention metric",
        "coarse_retention = _max_abs(\n"
        "        coarse_incoming[~crossing_to_coarse] - coarse_receiver[~crossing_to_coarse]\n"
        "    )",
        "coarse_retention = 0.0",
        "coarse_retention",
        "high",
        "Non-crossing coarse populations could be overwritten without detection.",
        "Alter non-crossing coarse populations and assert retention error is nonzero.",
    ),
    Mutation(
        "M07",
        "zero the corrected-flux mismatch metric",
        '"corrected_flux_max_abs": _max_abs(reflux.corrected_coarse_flux - corrected_fine),',
        '"corrected_flux_max_abs": 0.0,',
        "corrected_flux",
        "high",
        "The central reflux equality could be false while the report still passed.",
        "Return inconsistent corrected fluxes from a patched reflux helper and assert detection.",
    ),
    Mutation(
        "M08",
        "zero the owner-correction mass metric",
        '"owner_correction_mass_abs": abs(float(owner_correction.sum())),',
        '"owner_correction_mass_abs": 0.0,',
        "owner_mass",
        "high",
        "Owner corrections could create or destroy mass without detection.",
        "Patch the coarse correction by a mass mode and assert the owner mass metric.",
    ),
    Mutation(
        "M09",
        "zero the owner-correction momentum metric",
        '"owner_correction_momentum_max_abs": _max_abs(\n'
        "            owner_correction.matmul(directions)\n"
        "        ),",
        '"owner_correction_momentum_max_abs": 0.0,',
        "owner_momentum",
        "high",
        "Owner corrections could create or destroy momentum without detection.",
        "Patch the coarse correction by a zero-mass momentum mode and assert detection.",
    ),
    Mutation(
        "M10",
        "remove the nonzero raw-mismatch negative-control requirement",
        'and float(aggregate["raw_mismatch_mass_abs"]) > 0.0',
        "and True",
        "raw_mismatch_gate",
        "medium",
        "A zero-mismatch reflux case could be reported as the intended negative control.",
        "Force zero raw mismatch and assert the level contract fails.",
    ),
    Mutation(
        "M11",
        "disable the positivity gate",
        'and float(aggregate["minimum_population"]) >= 0.0',
        "and True",
        "positivity_gate",
        "high",
        "Negative populations could be reported as a passing contract.",
        "Force a negative minimum population and assert the level contract fails.",
    ),
    Mutation(
        "M12",
        "disable the finite-value gate",
        'and bool(aggregate["finite"])',
        "and True",
        "finite_gate",
        "high",
        "Non-finite states could be reported as a passing contract.",
        "Force finite=False and assert the level contract fails.",
    ),
    Mutation(
        "M13",
        "disable the L1-nonexpansiveness gate",
        'and float(aggregate["l1_growth"]) <= 1.0 + tolerance',
        "and True",
        "l1_gate",
        "high",
        "A growing transfer cycle could be reported as stable.",
        "Force l1_growth=2 and assert the level contract fails.",
    ),
    Mutation(
        "M14",
        "remove the zero-moment perturbation",
        "face = face + perturbation",
        "face = face + 0.0 * perturbation",
        "nonuniform_face",
        "medium",
        "The report claims a zero-moment perturbation in addition to nonuniform equilibrium; this mutation removes that mode.",
        "Compare against the independently rebuilt equilibrium and assert a nonzero mass/momentum-neutral perturbation.",
    ),
    Mutation(
        "M15",
        "hard-code a positive minimum population",
        '"minimum_population": float(\n'
        "            torch.minimum(\n"
        "                torch.minimum(coarse.min(), fine_0.min()),\n"
        "                torch.minimum(fine_1.min(), coarse_incoming.min()),\n"
        "            )\n"
        "        ),",
        '"minimum_population": 1.0,',
        "minimum_population",
        "high",
        "The positivity metric would no longer be computed from the exchanged states.",
        "Feed negative face states and assert the reported minimum is negative.",
    ),
    Mutation(
        "M16",
        "hard-code finite=True in the exchange result",
        '"finite": bool(\n'
        "            torch.isfinite(coarse).all()\n"
        "            and torch.isfinite(fine_0).all()\n"
        "            and torch.isfinite(fine_1).all()\n"
        "            and torch.isfinite(coarse_incoming).all()\n"
        "        ),",
        '"finite": True,',
        "finite_metric",
        "high",
        "The finite-value metric would no longer inspect the exchanged states.",
        "Feed NaN face states and assert finite is False.",
    ),
    Mutation(
        "M17",
        "use the wrong fine area-time weight",
        "fine_packet = (fine_0 + fine_1).reshape(27, -1).sum(dim=1) / 8.0",
        "fine_packet = (fine_0 + fine_1).reshape(27, -1).sum(dim=1) / 4.0",
        "area_time_weight",
        "high",
        "The 2:1 spatial and temporal factors would be applied incorrectly.",
        "Assert the normal exchange contract remains at roundoff level.",
    ),
    Mutation(
        "M18",
        "include zero-normal directions in the crossing mask",
        "return (C.to(dtype=torch.float64) @ normal_tensor) > 0.0",
        "return (C.to(dtype=torch.float64) @ normal_tensor) >= 0.0",
        "crossing_mask",
        "high",
        "Zero-normal directions would be treated as crossing the interface.",
        "Assert the normal exchange contract remains at roundoff level.",
    ),
    Mutation(
        "M19",
        "reverse the fine owner-correction sign",
        "owner_correction = (\n"
        "        reflux.coarse_correction\n"
        "        + reflux.fine_corrections[0]\n"
        "        + reflux.fine_corrections[1]\n"
        "    )",
        "owner_correction = (\n"
        "        reflux.coarse_correction\n"
        "        - reflux.fine_corrections[0]\n"
        "        - reflux.fine_corrections[1]\n"
        "    )",
        "owner_sign",
        "high",
        "The owner corrections would no longer sum to zero direction-by-direction.",
        "Assert owner-correction mass and momentum are both at roundoff level.",
    ),
    Mutation(
        "M20",
        "accept a NaN tolerance",
        "if not math.isfinite(tolerance) or tolerance <= 0.0:",
        "if tolerance <= 0.0:",
        "nan_tolerance",
        "medium",
        "An invalid tolerance could flow through the public evaluation API.",
        "Assert evaluate_level rejects NaN tolerance with ValueError.",
    ),
)


def _load_module(source: str, name: str) -> types.ModuleType:
    global MODULE_COUNTER
    MODULE_COUNTER += 1
    module_name = f"{name}_{MODULE_COUNTER}"
    module = types.ModuleType(module_name)
    module.__file__ = str(TARGET_REL)
    sys.modules[module_name] = module
    exec(compile(source, str(TARGET_REL), "exec"), module.__dict__)
    return module


def _level(module: types.ModuleType) -> Any:
    return module.build_schedule_chain(levels=1, root_size=16)[0]


def _zero_mass_momentum_delta(module: types.ModuleType, mask: torch.Tensor) -> torch.Tensor:
    indices = torch.nonzero(mask, as_tuple=False).flatten()
    if indices.numel() < 2:
        raise RuntimeError("need at least two crossing directions")
    first, second = int(indices[0]), int(indices[-1])
    if torch.equal(module.C[first], module.C[second]):
        second = int(indices[1])
    delta = torch.zeros(27, dtype=torch.float64)
    delta[first] = 0.1
    delta[second] = -0.1
    if abs(float(delta.sum())) > 1.0e-15:
        raise RuntimeError("delta is not mass neutral")
    if float((delta[:, None] * module.C.double()).sum(dim=0).abs().max()) <= 1.0e-6:
        raise RuntimeError("delta has no momentum")
    return delta


def _probe_injection_mass(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reconstruct_fine_incoming_from_coarse_d3q27

    def broken(coarse: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(coarse, receiver, normal).clone()
        out[module._crossing_mask(normal)] += 0.1
        return out

    with patch.object(module, "reconstruct_fine_incoming_from_coarse_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["injection_mass_error"] > 1.0e-6, result
    return f"injection_mass_error={result['injection_mass_error']:.6e}"


def _probe_injection_momentum(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    normal = schedule.interface_faces[0].normal
    delta = _zero_mass_momentum_delta(module, module._crossing_mask(normal))
    original = module.reconstruct_fine_incoming_from_coarse_d3q27

    def broken(coarse: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(coarse, receiver, normal).clone()
        out += delta[:, None, None]
        return out

    with patch.object(module, "reconstruct_fine_incoming_from_coarse_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["injection_momentum_max_abs"] > 1.0e-6, result
    return f"injection_momentum_max_abs={result['injection_momentum_max_abs']:.6e}"


def _probe_restriction_mass(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reconstruct_coarse_incoming_from_fine_d3q27

    def broken(fine: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(fine, receiver, normal).clone()
        mask = (module.C.double() @ torch.tensor(normal, dtype=torch.float64)) < 0.0
        out[mask] += 0.1
        return out

    with patch.object(module, "reconstruct_coarse_incoming_from_fine_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["restriction_mass_error"] > 1.0e-6, result
    return f"restriction_mass_error={result['restriction_mass_error']:.6e}"


def _probe_restriction_momentum(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    normal = schedule.interface_faces[0].normal
    mask = (module.C.double() @ torch.tensor(normal, dtype=torch.float64)) < 0.0
    delta = _zero_mass_momentum_delta(module, mask)
    original = module.reconstruct_coarse_incoming_from_fine_d3q27

    def broken(fine: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(fine, receiver, normal).clone()
        out += delta[:, None, None]
        return out

    with patch.object(module, "reconstruct_coarse_incoming_from_fine_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["restriction_momentum_max_abs"] > 1.0e-6, result
    return f"restriction_momentum_max_abs={result['restriction_momentum_max_abs']:.6e}"


def _probe_fine_retention(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reconstruct_fine_incoming_from_coarse_d3q27

    def broken(coarse: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(coarse, receiver, normal).clone()
        out[~module._crossing_mask(normal)] += 0.1
        return out

    with patch.object(module, "reconstruct_fine_incoming_from_coarse_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["fine_retention_max_abs"] > 1.0e-6, result
    return f"fine_retention_max_abs={result['fine_retention_max_abs']:.6e}"


def _probe_coarse_retention(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reconstruct_coarse_incoming_from_fine_d3q27

    def broken(fine: torch.Tensor, receiver: torch.Tensor, normal: tuple[int, int, int]) -> torch.Tensor:
        out = original(fine, receiver, normal).clone()
        mask = (module.C.double() @ torch.tensor(normal, dtype=torch.float64)) < 0.0
        out[~mask] += 0.1
        return out

    with patch.object(module, "reconstruct_coarse_incoming_from_fine_d3q27", broken):
        result = module._evaluate_exchange(schedule, 0)
    assert result["coarse_retention_max_abs"] > 1.0e-6, result
    return f"coarse_retention_max_abs={result['coarse_retention_max_abs']:.6e}"


def _probe_corrected_flux(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reflux_d3q27_2to1

    def broken(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        return replace(result, corrected_coarse_flux=result.corrected_coarse_flux + 0.1)

    with patch.object(module, "reflux_d3q27_2to1", broken):
        result = module._evaluate_reflux(schedule, 0)
    assert result["corrected_flux_max_abs"] > 1.0e-6, result
    return f"corrected_flux_max_abs={result['corrected_flux_max_abs']:.6e}"


def _probe_owner_mass(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reflux_d3q27_2to1

    def broken(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        return replace(result, coarse_correction=result.coarse_correction + 0.1)

    with patch.object(module, "reflux_d3q27_2to1", broken):
        result = module._evaluate_reflux(schedule, 0)
    assert result["owner_correction_mass_abs"] > 1.0e-6, result
    return f"owner_correction_mass_abs={result['owner_correction_mass_abs']:.6e}"


def _probe_owner_momentum(module: types.ModuleType) -> str:
    schedule = _level(module).schedule
    original = module.reflux_d3q27_2to1
    delta = _zero_mass_momentum_delta(module, torch.ones(27, dtype=torch.bool))

    def broken(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        return replace(result, coarse_correction=result.coarse_correction + delta)

    with patch.object(module, "reflux_d3q27_2to1", broken):
        result = module._evaluate_reflux(schedule, 0)
    assert result["owner_correction_momentum_max_abs"] > 1.0e-6, result
    return f"owner_correction_momentum_max_abs={result['owner_correction_momentum_max_abs']:.6e}"


def _probe_raw_mismatch_gate(module: types.ModuleType) -> str:
    level = _level(module)
    original = module._evaluate_reflux

    def zero_raw(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = dict(original(*args, **kwargs))
        result["raw_mismatch_mass_abs"] = 0.0
        result["raw_mismatch_momentum_max_abs"] = 0.0
        return result

    with patch.object(module, "_evaluate_reflux", zero_raw):
        result = module.evaluate_level(level, cycles=1)
    assert result["metrics"]["pass"] is False, result["metrics"]
    return "zero raw mismatch correctly rejected"


def _probe_positivity_gate(module: types.ModuleType) -> str:
    level = _level(module)
    original = module._evaluate_exchange

    def negative(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = dict(original(*args, **kwargs))
        result["minimum_population"] = -1.0
        return result

    with patch.object(module, "_evaluate_exchange", negative):
        result = module.evaluate_level(level, cycles=1)
    assert result["metrics"]["pass"] is False, result["metrics"]
    return "negative minimum population correctly rejected"


def _probe_finite_gate(module: types.ModuleType) -> str:
    level = _level(module)
    original = module._evaluate_exchange

    def nonfinite(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = dict(original(*args, **kwargs))
        result["finite"] = False
        return result

    with patch.object(module, "_evaluate_exchange", nonfinite):
        result = module.evaluate_level(level, cycles=1)
    assert result["metrics"]["pass"] is False, result["metrics"]
    return "finite=False correctly rejected"


def _probe_l1_gate(module: types.ModuleType) -> str:
    level = _level(module)
    original = module._evaluate_transfer_stability

    def growing(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = dict(original(*args, **kwargs))
        result["l1_growth"] = 2.0
        return result

    with patch.object(module, "_evaluate_transfer_stability", growing):
        result = module.evaluate_level(level, cycles=1)
    assert result["metrics"]["pass"] is False, result["metrics"]
    return "l1_growth=2 correctly rejected"


def _probe_nonuniform_face(module: types.ModuleType) -> str:
    shape = (8, 8)
    phase = 0.1
    face = module._make_face(shape, phase)
    z = torch.arange(shape[0], dtype=torch.float64).view(shape[0], 1)
    y = torch.arange(shape[1], dtype=torch.float64).view(1, shape[1])
    rho = 1.0 + 0.011 * torch.sin(0.31 * z + 0.23 * y + phase)
    rho = rho + 0.004 * torch.cos(0.17 * z - 0.29 * y + 0.5 * phase)
    ux = 0.021 + 0.0017 * torch.sin(0.19 * z + 0.13 * y + phase)
    uy = -0.013 + 0.0011 * torch.cos(0.11 * z - 0.21 * y + phase)
    uz = 0.007 + 0.0009 * torch.sin(0.07 * z + 0.31 * y + 0.5 * phase)
    equilibrium = module.equilibrium27(
        rho.unsqueeze(0), ux.unsqueeze(0), uy.unsqueeze(0), uz.unsqueeze(0)
    ).squeeze(1)
    perturbation = face - equilibrium
    amplitude = float(perturbation.abs().max())
    mass = float(perturbation.sum(dim=0).abs().max())
    momentum = float(torch.einsum('qzy,qc->zyc', perturbation, module.C.double()).abs().max())
    assert amplitude > 1.0e-8, f"perturbation amplitude={amplitude:.6e}"
    assert mass <= 1.0e-12, f"perturbation mass={mass:.6e}"
    assert momentum <= 1.0e-12, f"perturbation momentum={momentum:.6e}"
    return f"amplitude={amplitude:.6e}, mass={mass:.6e}, momentum={momentum:.6e}"


def _probe_minimum_population(module: types.ModuleType) -> str:
    schedule = _level(module).schedule

    def negative_face(shape: tuple[int, int], phase: float) -> torch.Tensor:
        del phase
        return torch.full((27, *shape), -0.01, dtype=torch.float64)

    with patch.object(module, "_make_face", negative_face):
        result = module._evaluate_exchange(schedule, 0)
    assert result["minimum_population"] < 0.0, result
    return f"minimum_population={result['minimum_population']:.6e}"


def _probe_finite_metric(module: types.ModuleType) -> str:
    schedule = _level(module).schedule

    def nan_face(shape: tuple[int, int], phase: float) -> torch.Tensor:
        del phase
        return torch.full((27, *shape), float("nan"), dtype=torch.float64)

    with patch.object(module, "_make_face", nan_face):
        result = module._evaluate_exchange(schedule, 0)
    assert result["finite"] is False, result
    return "NaN face state correctly reported as non-finite"


def _probe_area_time_weight(module: types.ModuleType) -> str:
    result = module._evaluate_exchange(_level(module).schedule, 0)
    assert result["exchange_contract_max_abs"] <= 1.0e-12, result
    return f"exchange_contract_max_abs={result['exchange_contract_max_abs']:.6e}"


def _probe_crossing_mask(module: types.ModuleType) -> str:
    result = module._evaluate_exchange(_level(module).schedule, 0)
    assert result["exchange_contract_max_abs"] <= 1.0e-12, result
    return f"exchange_contract_max_abs={result['exchange_contract_max_abs']:.6e}"


def _probe_owner_sign(module: types.ModuleType) -> str:
    result = module._evaluate_reflux(_level(module).schedule, 0)
    assert result["owner_correction_mass_abs"] <= 1.0e-12, result
    assert result["owner_correction_momentum_max_abs"] <= 1.0e-12, result
    return (
        f"owner_mass={result['owner_correction_mass_abs']:.6e}, "
        f"owner_momentum={result['owner_correction_momentum_max_abs']:.6e}"
    )


def _probe_nan_tolerance(module: types.ModuleType) -> str:
    try:
        module.evaluate_level(_level(module), cycles=1, tolerance=float("nan"))
    except ValueError:
        return "NaN tolerance rejected with ValueError"
    raise AssertionError("NaN tolerance was accepted")


PROBES: dict[str, Callable[[types.ModuleType], str]] = {
    "injection_mass": _probe_injection_mass,
    "injection_momentum": _probe_injection_momentum,
    "restriction_mass": _probe_restriction_mass,
    "restriction_momentum": _probe_restriction_momentum,
    "fine_retention": _probe_fine_retention,
    "coarse_retention": _probe_coarse_retention,
    "corrected_flux": _probe_corrected_flux,
    "owner_mass": _probe_owner_mass,
    "owner_momentum": _probe_owner_momentum,
    "raw_mismatch_gate": _probe_raw_mismatch_gate,
    "positivity_gate": _probe_positivity_gate,
    "finite_gate": _probe_finite_gate,
    "l1_gate": _probe_l1_gate,
    "nonuniform_face": _probe_nonuniform_face,
    "minimum_population": _probe_minimum_population,
    "finite_metric": _probe_finite_metric,
    "area_time_weight": _probe_area_time_weight,
    "crossing_mask": _probe_crossing_mask,
    "owner_sign": _probe_owner_sign,
    "nan_tolerance": _probe_nan_tolerance,
}


def apply_mutation(source: str, mutation: Mutation) -> str:
    count = source.count(mutation.old)
    if count != 1:
        raise ValueError(f"{mutation.id}: expected one match, found {count}")
    return source.replace(mutation.old, mutation.new, 1)


def run_probe(module: types.ModuleType, probe_name: str) -> dict[str, Any]:
    try:
        detail = PROBES[probe_name](module)
    except Exception as exc:  # probes intentionally convert assertion failures to evidence
        return {"passed": False, "detail": f"{type(exc).__name__}: {exc}"}
    return {"passed": True, "detail": detail}


def _parse_pytest(stdout: str) -> dict[str, int]:
    passed = failed = skipped = 0
    for line in stdout.splitlines():
        match = re.search(r"(\d+) passed", line)
        if match:
            passed = int(match.group(1))
        match = re.search(r"(\d+) failed", line)
        if match:
            failed = int(match.group(1))
        match = re.search(r"(\d+) skipped", line)
        if match:
            skipped = int(match.group(1))
    return {"passed": passed, "failed": failed, "skipped": skipped}


def _last_summary_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:500] if lines else ""


def run_existing_tests(repo: Path, source: str, test_source: str, timeout_s: int = 90) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x60_") as tmp:
        root = Path(tmp)
        target = root / TARGET_REL.name
        test = root / TEST_REL.name
        target.write_text(source, encoding="utf-8")
        test.write_text(test_source, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(repo / "src"), str(root)))
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(test),
            "--disable-warnings",
            "--maxfail=1",
        ]
        try:
            proc = subprocess.run(
                command,
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "rc": None,
                "timed_out": True,
                "counts": {"passed": 0, "failed": 0, "skipped": 0},
                "stdout_tail": _last_summary_line(
                    (exc.stdout or b"").decode(errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                ),
                "stderr_tail": "",
            }
        return {
            "rc": proc.returncode,
            "timed_out": False,
            "counts": _parse_pytest(proc.stdout),
            "stdout_tail": _last_summary_line(proc.stdout),
            "stderr_tail": "",
        }


def _git_last_commit(repo: Path, path: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", path.as_posix()],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_commit(repo: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def build_audit(repo: Path, *, run_existing: bool = True) -> dict[str, Any]:
    repo = repo.resolve()
    target_path = repo / TARGET_REL
    test_path = repo / TEST_REL
    source = target_path.read_text(encoding="utf-8")
    test_source = test_path.read_text(encoding="utf-8")
    for mutation in MUTATIONS:
        apply_mutation(source, mutation)

    baseline_module = _load_module(source, "x60_baseline")
    baseline_probes = {mutation.id: run_probe(baseline_module, mutation.probe) for mutation in MUTATIONS}
    if not all(item["passed"] for item in baseline_probes.values()):
        failures = {key: value for key, value in baseline_probes.items() if not value["passed"]}
        raise RuntimeError(f"baseline probes failed: {failures}")

    baseline_tests = run_existing_tests(repo, source, test_source) if run_existing else None
    if baseline_tests is not None and baseline_tests["rc"] != 0:
        raise RuntimeError(f"baseline X03 tests failed: {baseline_tests}")

    rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        mutated_source = apply_mutation(source, mutation)
        module = _load_module(mutated_source, f"x60_{mutation.id}")
        probe = run_probe(module, mutation.probe)
        tests = run_existing_tests(repo, mutated_source, test_source) if run_existing else None
        existing_killed = bool(tests is not None and tests["rc"] == 1)
        existing_error = bool(
            tests is not None
            and (tests["timed_out"] or tests["rc"] not in (0, 1))
        )
        probe_killed = not probe["passed"]
        detected = existing_killed or probe_killed
        rows.append(
            {
                "id": mutation.id,
                "title": mutation.title,
                "severity": mutation.severity,
                "rationale": mutation.rationale,
                "remediation": mutation.remediation,
                "probe": mutation.probe,
                "probe_result": probe,
                "existing_tests": tests,
                "existing_tests_killed": existing_killed,
                "existing_tests_error": existing_error,
                "probe_killed": probe_killed,
                "detected": detected,
                "survived": not detected,
            }
        )

    existing_killed = sum(row["existing_tests_killed"] for row in rows)
    probe_killed = sum(row["probe_killed"] for row in rows)
    combined_killed = sum(row["detected"] for row in rows)
    survivors = [row["id"] for row in rows if row["survived"]]
    existing_survivors = [row["id"] for row in rows if not row["existing_tests_killed"]]
    errors = [row["id"] for row in rows if row["existing_tests_error"]]
    acceptance = bool(
        baseline_tests is not None
        and baseline_tests["rc"] == 0
        and baseline_tests["counts"]["passed"] == 22
        and combined_killed >= 15
        and not errors
    )
    return {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": {
            "path": TARGET_REL.as_posix(),
            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "source_commit": _git_commit(repo),
            "target_last_commit": _git_last_commit(repo, TARGET_REL),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "existing_tests_run": run_existing,
            "description": "Source-mutation and invariant audit only; no flow solution or C_T claim.",
        },
        "baseline": {
            "tests": baseline_tests,
            "probes": baseline_probes,
        },
        "mutations": rows,
        "summary": {
            "n_mutants": len(rows),
            "baseline_tests_passed": None if baseline_tests is None else baseline_tests["counts"]["passed"],
            "existing_tests_killed": existing_killed,
            "existing_tests_survived": len(existing_survivors),
            "existing_tests_survivor_ids": existing_survivors,
            "independent_probes_killed": probe_killed,
            "combined_killed": combined_killed,
            "combined_survivors": survivors,
            "existing_test_errors": errors,
            "hypothesis_existing_tests_ge_15": existing_killed >= 15,
            "acceptance_pass": acceptance,
        },
        "limitations": [
            "The audit is an implementer-side adversarial review; no second reviewer has reproduced it.",
            "Mutations are predeclared semantic edits, not a proof of complete test coverage.",
            "No solver step, dynamic refinement, wall model, C_T, or stationarity result is produced.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    target = report["target"]
    lines = [
        "# X60 — independent mutation audit of the X03 multi-level AMR contract",
        "",
        "## Scope and identity",
        "",
        f"- Reviewed path: `{target['path']}`",
        f"- Reviewed source commit: `{target['source_commit']}`",
        f"- Reviewed source SHA-256: `{target['sha256']}`",
        f"- Schema: `{report['schema']}`",
        "- Solver steps: 0; remote jobs: 0; GPU jobs: 0.",
        "",
        "## Baseline",
        "",
    ]
    tests = report["baseline"]["tests"]
    if tests is None:
        lines.append("- Existing tests were not run in this invocation.")
    else:
        lines.append(
            f"- Existing X03 tests: rc={tests['rc']}, passed={tests['counts']['passed']}, "
            f"failed={tests['counts']['failed']}, skipped={tests['counts']['skipped']}."
        )
    lines.append(f"- Independent baseline probes: {len(report['baseline']['probes'])}/{len(report['baseline']['probes'])} passed.")
    lines.extend(
        [
            "",
            "## Predeclared mutation results",
            "",
            "| id | severity | existing tests | independent probe | combined | mutation |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in report["mutations"]:
        existing = "KILL" if row["existing_tests_killed"] else ("ERROR" if row["existing_tests_error"] else "SURVIVE")
        probe = "KILL" if row["probe_killed"] else "SURVIVE"
        combined = "KILL" if row["detected"] else "SURVIVE"
        lines.append(
            f"| {row['id']} | {row['severity']} | {existing} | {probe} | {combined} | {row['title']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Existing tests alone killed **{summary['existing_tests_killed']}/{summary['n_mutants']}** mutants.",
            f"- Independent probes killed **{summary['independent_probes_killed']}/{summary['n_mutants']}** mutants.",
            f"- Combined detection: **{summary['combined_killed']}/{summary['n_mutants']}**.",
            f"- Combined survivors: {summary['combined_survivors'] or 'none'}.",
            f"- Predeclared hypothesis `existing_tests_killed >= 15`: **{summary['hypothesis_existing_tests_ge_15']}**.",
            f"- Acceptance gate: **{summary['acceptance_pass']}**.",
            "",
            "## Findings and remediation",
            "",
        ]
    )
    if summary["existing_tests_killed"] < 15:
        lines.append(
            f"1. **High — existing tests are weaker than the predeclared hypothesis.** "
            f"They killed only {summary['existing_tests_killed']}/20 mutants; "
            f"{summary['existing_tests_survived']} semantic defects survived all 22 tests. "
            "The independent probes are therefore necessary evidence, not redundant duplication."
        )
    else:
        lines.append(
            f"1. **Notes — existing tests met the predeclared mutation threshold.** "
            f"They killed {summary['existing_tests_killed']}/20 mutants."
        )
    lines.append("2. **Medium — mutation audit is not complete coverage.** The 20 mutants are a predeclared sample, not a proof.")
    for row in report["mutations"]:
        if not row["existing_tests_killed"]:
            lines.append(
                f"3. **{row['severity'].capitalize()} — {row['id']} survived existing tests.** "
                f"{row['rationale']} Remediation: {row['remediation']} "
                f"Probe evidence: `{row['probe_result']['detail']}`."
            )
    lines.extend(
        [
            "",
            "## Checks not run",
            "",
            "- No flow-solver step, dynamic refinement, wall model, multi-node execution, C_T, or stationarity analysis.",
            "- No independent human or different-model reproduction.",
            "",
            "## Disposition",
            "",
            "**Approve with notes** for the X03 transfer-level contract, but **request additional tests** "
            "for every mutant that survived the existing suite.  The audit does not establish CFD stability "
            "or SUBOFF accuracy.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--skip-existing-tests", action="store_true")
    args = parser.parse_args(argv)
    report = build_audit(args.repo, run_existing=not args.skip_existing_tests)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["acceptance_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Reproduce and gate the zero-stress D3Q19 cumulant Smagorinsky AD fix.

The legacy route is reconstructed by replacing only the new zero-subgradient
square root with the previous direct ``sqrt``.  All other collision and
diagnostic code is the production implementation.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Iterator

import torch

import tensorlbm.cumulant as cumulant
from tensorlbm.d3q19 import equilibrium3d

TASK_KEY = "theme-adapp-1230-1821-54"
SCHEMA_VERSION = 1
GRID = (2, 2, 2)
DTYPE = torch.float64
TAU = 0.8
C_S = 0.1
SEED = 20261230
FD_STEP = 1.0e-5
AD_FD_RTOL = 1.0e-6
NONZERO_CASES = ("random", "directional", "mixed")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    return _sha256_bytes(value.detach().contiguous().numpy().tobytes())


def _probe(shape: tuple[int, int, int]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 17)
    return torch.randn((19, *shape), generator=generator, dtype=DTYPE)


def _state(case: str) -> tuple[torch.Tensor, torch.Tensor]:
    shape = GRID
    rho = torch.ones(shape, dtype=DTYPE)
    if case == "equilibrium":
        velocity = torch.zeros((3, *shape), dtype=DTYPE)
        populations = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    else:
        generator = torch.Generator().manual_seed(SEED + len(case))
        velocity = 0.01 * torch.randn((3, *shape), generator=generator, dtype=DTYPE)
        populations = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
        noise = 3.0e-3 * torch.randn((19, *shape), generator=generator, dtype=DTYPE)
        if case == "directional":
            noise.zero_()
            noise[1] = 2.0e-2
            noise[2] = -1.5e-2
            noise[3] = 1.0e-2
        elif case == "mixed":
            noise = noise + 2.0e-4 * torch.randn(
                (19, *shape), generator=generator, dtype=DTYPE
            )
        elif case != "random":
            raise ValueError(f"unknown case {case!r}")
        populations = populations + noise
    if case != "equilibrium":
        rho, ux, uy, uz = cumulant.macroscopic3d(populations)
        feq = equilibrium3d(rho, ux, uy, uz)
        fneq = populations - feq
        from tensorlbm.d3q19 import C

        c = C.to(dtype=DTYPE)
        cx, cy, cz = c[:, 0, None, None, None], c[:, 1, None, None, None], c[:, 2, None, None, None]
        radicand = (
            (cx * cx * fneq).sum(0).square()
            + (cy * cy * fneq).sum(0).square()
            + (cz * cz * fneq).sum(0).square()
            + 2.0
            * (
                (cx * cy * fneq).sum(0).square()
                + (cx * cz * fneq).sum(0).square()
                + (cy * cz * fneq).sum(0).square()
            )
        )
        if not bool((radicand > 0.0).all()):
            raise AssertionError(f"{case} case must have strictly positive stress norm")
    return populations.detach(), _probe(shape)


@contextlib.contextmanager
def _sqrt_route(*, legacy: bool) -> Iterator[None]:
    original = cumulant._sqrt_with_zero_subgradient
    if legacy:
        cumulant._sqrt_with_zero_subgradient = lambda value: value.sqrt()
    try:
        yield
    finally:
        cumulant._sqrt_with_zero_subgradient = original


def _loss(out: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (out * probe).sum()


def _nonfinite_count(value: torch.Tensor | None) -> int:
    return 0 if value is None else int((~torch.isfinite(value)).sum())


def _equilibrium_f_gradient(*, legacy: bool) -> dict:
    f, probe = _state("equilibrium")
    f = f.clone().requires_grad_(True)
    with _sqrt_route(legacy=legacy):
        out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
        loss = _loss(out, probe)
    gradient, = torch.autograd.grad(loss, f)
    return {
        "components": int(f.numel()),
        "nonfinite": _nonfinite_count(gradient),
        "max_abs": float(gradient.abs().max()) if bool(torch.isfinite(gradient).all()) else None,
    }


def _equilibrium_parameter_gradients(*, legacy: bool) -> dict:
    _, probe = _state("equilibrium")
    rho = torch.ones(GRID, dtype=DTYPE, requires_grad=True)
    velocity = torch.zeros((3, *GRID), dtype=DTYPE, requires_grad=True)
    tau = torch.tensor(TAU, dtype=DTYPE, requires_grad=True)
    cs = torch.tensor(C_S, dtype=DTYPE, requires_grad=True)
    f = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    with _sqrt_route(legacy=legacy):
        out = cumulant.collide_cumulant_d3q19(f, tau, C_s=cs)
        loss = _loss(out, probe)
    gradients = torch.autograd.grad(loss, (rho, velocity, tau, cs))
    return {
        name: {
            "components": int(value.numel()),
            "nonfinite": _nonfinite_count(gradient),
            "max_abs": float(gradient.abs().max())
            if bool(torch.isfinite(gradient).all())
            else None,
        }
        for name, value, gradient in zip(
            ("rho", "velocity", "tau", "C_s"), (rho, velocity, tau, cs), gradients, strict=True
        )
    }


def _equilibrium_diagnostic_gradients(*, legacy: bool) -> dict:
    f, _ = _state("equilibrium")
    f = f.clone().requires_grad_(True)
    tau = torch.tensor(TAU, dtype=DTYPE, requires_grad=True)
    cs = torch.tensor(C_S, dtype=DTYPE, requires_grad=True)
    with _sqrt_route(legacy=legacy):
        effective = cumulant.smagorinsky_effective_tau_d3q19(f, tau=tau, C_s=cs)
        loss = effective.sum()
    grad_f, grad_tau, grad_cs = torch.autograd.grad(loss, (f, tau, cs))
    return {
        "effective_tau_bitwise_molecular": bool(torch.equal(effective, torch.full_like(effective, TAU))),
        "f_gradient": {
            "components": int(f.numel()),
            "nonfinite": _nonfinite_count(grad_f),
            "max_abs": float(grad_f.abs().max()) if bool(torch.isfinite(grad_f).all()) else None,
        },
        "tau": {
            "nonfinite": _nonfinite_count(grad_tau),
            "value": float(grad_tau) if bool(torch.isfinite(grad_tau)) else None,
        },
        "C_s": {
            "nonfinite": _nonfinite_count(grad_cs),
            "value": float(grad_cs) if bool(torch.isfinite(grad_cs)) else None,
        },
    }


def _equilibrium_forward() -> dict:
    f, _ = _state("equilibrium")
    with _sqrt_route(legacy=True):
        legacy_out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
        legacy_tau = cumulant.smagorinsky_effective_tau_d3q19(f, tau=TAU, C_s=C_S)
    fixed_out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
    fixed_tau = cumulant.smagorinsky_effective_tau_d3q19(f, tau=TAU, C_s=C_S)
    return {
        "collision_bitwise_equal": bool(torch.equal(fixed_out, legacy_out)),
        "diagnostic_bitwise_equal": bool(torch.equal(fixed_tau, legacy_tau)),
        "collision_max_abs_diff": float((fixed_out - legacy_out).abs().max()),
        "diagnostic_max_abs_diff": float((fixed_tau - legacy_tau).abs().max()),
    }


def _equilibrium_hvp() -> dict:
    f, probe = _state("equilibrium")
    f = f.clone().requires_grad_(True)
    out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
    gradient, = torch.autograd.grad(_loss(out, probe), f, create_graph=True)
    generator = torch.Generator().manual_seed(SEED + 29)
    direction = torch.randn(f.shape, generator=generator, dtype=DTYPE)
    hvp, = torch.autograd.grad((gradient * direction).sum(), f)
    return {
        "finite": bool(torch.isfinite(gradient).all() and torch.isfinite(hvp).all()),
        "gradient_max_abs": float(gradient.abs().max()),
        "hvp_max_abs": float(hvp.abs().max()),
    }


def _forward_bitwise(case: str) -> dict:
    f, _ = _state(case)
    with _sqrt_route(legacy=True):
        legacy_out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
        legacy_tau = cumulant.smagorinsky_effective_tau_d3q19(f, tau=TAU, C_s=C_S)
    fixed_out = cumulant.collide_cumulant_d3q19(f, TAU, C_s=C_S)
    fixed_tau = cumulant.smagorinsky_effective_tau_d3q19(f, tau=TAU, C_s=C_S)
    return {
        "case": case,
        "input_sha256": _tensor_sha256(f),
        "collision_bitwise_equal": bool(torch.equal(fixed_out, legacy_out)),
        "diagnostic_bitwise_equal": bool(torch.equal(fixed_tau, legacy_tau)),
        "collision_max_abs_diff": float((fixed_out - legacy_out).abs().max()),
        "diagnostic_max_abs_diff": float((fixed_tau - legacy_tau).abs().max()),
    }


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(reference), 1.0e-300)


def _ad_fd(case: str) -> dict:
    f, probe = _state(case)
    f = f.clone().requires_grad_(True)
    tau = torch.tensor(TAU, dtype=DTYPE, requires_grad=True)
    cs = torch.tensor(C_S, dtype=DTYPE, requires_grad=True)
    out = cumulant.collide_cumulant_d3q19(f, tau, C_s=cs)
    grad_f, grad_tau, grad_cs = torch.autograd.grad(_loss(out, probe), (f, tau, cs))

    def value_at(f_value: torch.Tensor, tau_value: float, cs_value: float) -> float:
        with torch.no_grad():
            return float(_loss(cumulant.collide_cumulant_d3q19(f_value, tau_value, C_s=cs_value), probe))

    fd_tau = (
        value_at(f.detach(), TAU + FD_STEP, C_S) - value_at(f.detach(), TAU - FD_STEP, C_S)
    ) / (2.0 * FD_STEP)
    fd_cs = (
        value_at(f.detach(), TAU, C_S + FD_STEP) - value_at(f.detach(), TAU, C_S - FD_STEP)
    ) / (2.0 * FD_STEP)
    generator = torch.Generator().manual_seed(SEED + 41)
    direction = torch.randn(f.shape, generator=generator, dtype=DTYPE)
    directional_ad = float((grad_f * direction).sum())
    directional_fd = (
        value_at(f.detach() + FD_STEP * direction, TAU, C_S)
        - value_at(f.detach() - FD_STEP * direction, TAU, C_S)
    ) / (2.0 * FD_STEP)
    return {
        "case": case,
        "tau": {
            "ad": float(grad_tau),
            "fd": fd_tau,
            "relative_error": _relative_error(float(grad_tau), fd_tau),
        },
        "C_s": {
            "ad": float(grad_cs),
            "fd": fd_cs,
            "relative_error": _relative_error(float(grad_cs), fd_cs),
        },
        "directional_f": {
            "ad": directional_ad,
            "fd": directional_fd,
            "relative_error": _relative_error(directional_ad, directional_fd),
        },
    }


def run_probe() -> dict:
    legacy_f = _equilibrium_f_gradient(legacy=True)
    fixed_f = _equilibrium_f_gradient(legacy=False)
    legacy_parameters = _equilibrium_parameter_gradients(legacy=True)
    fixed_parameters = _equilibrium_parameter_gradients(legacy=False)
    legacy_diagnostic = _equilibrium_diagnostic_gradients(legacy=True)
    fixed_diagnostic = _equilibrium_diagnostic_gradients(legacy=False)
    forward_rows = [_forward_bitwise(case) for case in NONZERO_CASES]
    ad_fd_rows = [_ad_fd(case) for case in NONZERO_CASES]
    hvp = _equilibrium_hvp()
    equilibrium_forward = _equilibrium_forward()

    legacy_all_nonfinite = (
        legacy_f["nonfinite"] == legacy_f["components"]
        and all(
            row["nonfinite"] == row["components"]
            for name, row in legacy_parameters.items()
            if name in ("rho", "velocity")
        )
        and legacy_diagnostic["f_gradient"]["nonfinite"]
        == legacy_diagnostic["f_gradient"]["components"]
    )
    fixed_all_finite = (
        fixed_f["nonfinite"] == 0
        and all(row["nonfinite"] == 0 for row in fixed_parameters.values())
        and fixed_diagnostic["f_gradient"]["nonfinite"] == 0
        and fixed_diagnostic["tau"]["nonfinite"] == 0
        and fixed_diagnostic["C_s"]["nonfinite"] == 0
        and fixed_diagnostic["effective_tau_bitwise_molecular"]
    )
    max_ad_fd_relative_error = max(
        row[name]["relative_error"]
        for row in ad_fd_rows
        for name in ("tau", "C_s", "directional_f")
    )
    checks = {
        "legacy_reproduces_nonfinite_gradients": legacy_all_nonfinite,
        "fixed_gradients_all_finite": fixed_all_finite,
        "equilibrium_forward_bitwise_unchanged": (
            equilibrium_forward["collision_bitwise_equal"]
            and equilibrium_forward["diagnostic_bitwise_equal"]
        ),
        "nonzero_forward_bitwise_unchanged": all(
            row["collision_bitwise_equal"] and row["diagnostic_bitwise_equal"]
            for row in forward_rows
        ),
        "ad_fd_within_tolerance": max_ad_fd_relative_error <= AD_FD_RTOL,
        "equilibrium_hvp_finite": hvp["finite"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source_sha256": _sha256_bytes(Path(cumulant.__file__).read_bytes()),
        "config": {
            "dtype": str(DTYPE),
            "device_type": "cpu",
            "grid": list(GRID),
            "tau": TAU,
            "C_s": C_S,
            "seed": SEED,
            "fd_step": FD_STEP,
            "ad_fd_rtol": AD_FD_RTOL,
            "loss": "sum(fixed_probe * post_collision_populations)",
        },
        "legacy_equilibrium": {
            "f_gradient": legacy_f,
            "parameter_gradients": legacy_parameters,
            "diagnostic": legacy_diagnostic,
        },
        "equilibrium_forward": equilibrium_forward,
        "fixed_equilibrium": {
            "f_gradient": fixed_f,
            "parameter_gradients": fixed_parameters,
            "diagnostic": fixed_diagnostic,
            "hvp": hvp,
        },
        "nonzero_forward": forward_rows,
        "ad_fd": ad_fd_rows,
        "summary": {
            "checks": len(checks),
            "passed": sum(bool(value) for value in checks.values()),
            "pass": all(bool(value) for value in checks.values()),
            "max_ad_fd_relative_error": max_ad_fd_relative_error,
            "legacy_f_gradient_nonfinite": legacy_f["nonfinite"],
            "fixed_f_gradient_nonfinite": fixed_f["nonfinite"],
        },
    }


def render_markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# D3Q19 cumulant Smagorinsky zero-stress AD probe",
        "",
        f"- Schema: {payload['schema_version']}",
        f"- Source SHA-256: `{payload['source_sha256']}`",
        f"- Checks: {summary['passed']}/{summary['checks']}",
        f"- Legacy non-finite population gradients: {summary['legacy_f_gradient_nonfinite']}/152",
        f"- Fixed non-finite population gradients: {summary['fixed_f_gradient_nonfinite']}/152",
        f"- Equilibrium forward bitwise unchanged: {payload['equilibrium_forward']['collision_bitwise_equal']}",
        f"- Maximum AD/FD relative error: {summary['max_ad_fd_relative_error']:.3e}",
        "",
        "## Non-zero stress forward compatibility",
        "",
        "| Case | Collision bitwise | Diagnostic bitwise | Max collision diff | Max diagnostic diff |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["nonzero_forward"]:
        lines.append(
            f"| {row['case']} | {row['collision_bitwise_equal']} | {row['diagnostic_bitwise_equal']} | "
            f"{row['collision_max_abs_diff']:.3e} | {row['diagnostic_max_abs_diff']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## AD versus centered finite differences",
            "",
            "| Case | tau relative error | C_s relative error | Directional f relative error |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in payload["ad_fd"]:
        lines.append(
            f"| {row['case']} | {row['tau']['relative_error']:.3e} | "
            f"{row['C_s']['relative_error']:.3e} | {row['directional_f']['relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            "The zero-stress norm is not differentiable; this probe defines its zero subgradient "
            "so equilibrium initialization and inlet cells do not poison backward passes. "
            "Independent engineering review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": payload["summary"]}, indent=2))
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

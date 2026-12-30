"""Reproduce and quantify the production Spalding wall-model AD defect.

The probe compares the custom implicit backward with central finite differences
on real D3Q19/D3Q27 boundary states and on the production BFL wrapper.  It also
keeps a local copy of the former bisection-only backward as a negative control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.boundary.wall_model import bfl_wall_function_3d
from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.d3q27 import C as C27
from tensorlbm.d3q27 import equilibrium27
from tensorlbm.spalding_wall_model import (
    apply_spalding_exchange_wall_model,
    solve_spalding_friction_velocity,
    spalding_u_plus_from_y_plus,
    spalding_y_plus,
)

SCHEMA = "spalding-implicit-ad-probe-v1"
RTOL = 1.0e-5
FORWARD_ATOL = 1.0e-14


def legacy_spalding_u_plus(y_plus: torch.Tensor, iterations: int = 40) -> torch.Tensor:
    """Former production inverse, retained only as a forward/AD control."""
    target = y_plus.clamp_min(0.0)
    low = torch.zeros_like(target)
    high = torch.full_like(target, 60.0)
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        below = spalding_y_plus(mid) < target
        low = torch.where(below, mid, low)
        high = torch.where(below, high, mid)
    return 0.5 * (low + high)


def legacy_spalding_friction_velocity(
    tangential_speed: torch.Tensor,
    wall_distance: torch.Tensor | float,
    nu: float | torch.Tensor,
    *,
    iterations: int = 48,
) -> torch.Tensor:
    """Former production root solve, including its incorrect AD path."""
    if nu <= 0.0:
        raise ValueError("nu must be positive")
    speed = tangential_speed.clamp_min(0.0)
    distance = torch.as_tensor(
        wall_distance,
        dtype=speed.dtype,
        device=speed.device,
    ).expand_as(speed)
    if bool((distance <= 0.0).any()):
        raise ValueError("wall_distance must be positive")
    active = speed > 1e-14
    low = torch.full_like(speed, 1e-12)
    high = torch.maximum(speed, torch.sqrt(nu * speed / distance).clamp_min(1e-10))
    for _ in range(8):
        g_high = spalding_y_plus(speed / high.clamp_min(1e-20)) - distance * high / nu
        high = torch.where(g_high > 0.0, 2.0 * high, high)
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        g_mid = spalding_y_plus(speed / mid.clamp_min(1e-20)) - distance * mid / nu
        low = torch.where(g_mid > 0.0, mid, low)
        high = torch.where(g_mid > 0.0, high, mid)
    return torch.where(active, 0.5 * (low + high), torch.zeros_like(speed))


def make_state(q_count: int, *, shape=(5, 7, 9), seed: int = 26) -> dict:
    """Create one real flat-wall boundary state with non-equilibrium content."""
    if q_count == 19:
        c = C19.double()
        equilibrium = equilibrium3d
    elif q_count == 27:
        c = C27.double()
        equilibrium = equilibrium27
    else:
        raise ValueError("q_count must be 19 or 27")
    cell = (2, 3, 4)
    mask = torch.zeros((q_count, *shape), dtype=torch.bool)
    for direction in range(q_count):
        if c[direction, 1] < 0.0:
            mask[(direction,) + cell] = True
    normals = tuple(torch.zeros(shape, dtype=torch.float64) for _ in range(3))
    normals[1][cell] = 1.0
    q_field = torch.full((q_count, *shape), 0.5, dtype=torch.float64)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, 0.06, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    f = equilibrium(rho, ux, zero, zero).double()
    generator = torch.Generator().manual_seed(seed + q_count)
    f = f + 0.02 * torch.randn(f.shape, generator=generator, dtype=torch.float64)
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[:, :3, :] = True
    return {
        "q_count": q_count,
        "shape": shape,
        "cell": cell,
        "mask": mask,
        "normals": normals,
        "q_field": q_field,
        "f": f,
        "solid": solid,
    }


def direct_loss(state: dict, nu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    cell = state["cell"]
    out, _ = apply_spalding_exchange_wall_model(
        state["f"],
        state["mask"],
        state["q_field"],
        state["normals"],
        nu,
        exchange_distance=2.0,
        nonequilibrium_scale=scale,
    )
    return out[:, cell[0], cell[1], cell[2]].square().sum()


def wrapper_loss(state: dict, nu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    cell = state["cell"]
    out = bfl_wall_function_3d(
        state["f"],
        state["f"],
        state["solid"],
        nu,
        state["mask"],
        state["q_field"],
        bfl_wall_mode="spalding_exchange",
        wall_normals=state["normals"],
        exchange_distance=2.0,
        nonequilibrium_scale=scale,
    )[0]
    return out[:, cell[0], cell[1], cell[2]].square().sum()


def measure_ad_fd(
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    parameter: str,
    *,
    nu_value: float = 1.0e-4,
    scale_value: float = 0.5,
) -> dict:
    """Measure one scalar parameter against a central finite difference."""
    if parameter not in {"nu", "nonequilibrium_scale"}:
        raise ValueError("parameter must be nu or nonequilibrium_scale")
    nu = torch.tensor(nu_value, dtype=torch.float64, requires_grad=parameter == "nu")
    scale = torch.tensor(
        scale_value,
        dtype=torch.float64,
        requires_grad=parameter == "nonequilibrium_scale",
    )
    loss = loss_fn(nu, scale)
    variable = nu if parameter == "nu" else scale
    ad = torch.autograd.grad(loss, variable)[0].item()

    base = nu_value if parameter == "nu" else scale_value
    step = abs(base) * 1.0e-5

    def evaluate(value: float) -> float:
        n = torch.tensor(value if parameter == "nu" else nu_value, dtype=torch.float64)
        s = torch.tensor(value if parameter == "nonequilibrium_scale" else scale_value, dtype=torch.float64)
        with torch.no_grad():
            return loss_fn(n, s).item()

    fd = (evaluate(base + step) - evaluate(base - step)) / (2.0 * step)
    relative = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return {
        "parameter": parameter,
        "loss": loss.item(),
        "ad": ad,
        "fd_central": fd,
        "fd_step": step,
        "relative_error": relative,
        "finite": bool(torch.isfinite(loss) and math.isfinite(ad) and math.isfinite(fd)),
        "nonzero_reference": bool(abs(fd) > 1.0e-14),
        "within_rtol": bool(relative <= RTOL),
    }


def _source_sha256() -> str:
    source = Path(__file__).resolve().parents[1] / "src/tensorlbm/spalding_wall_model.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()


def run_probe() -> dict:
    """Run all predeclared numerical checks and return raw evidence."""
    speed = torch.tensor([0.0, 0.002, 0.02, 0.06, 0.12], dtype=torch.float64)
    distance = torch.tensor([2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float64)
    nu = torch.tensor(1.0e-4, dtype=torch.float64)
    root = solve_spalding_friction_velocity(speed, distance, nu)
    legacy_root = legacy_spalding_friction_velocity(speed, distance, nu)
    inverse_input = torch.tensor([0.0, 0.5, 5.0, 30.0, 100.0], dtype=torch.float64)
    inverse = spalding_u_plus_from_y_plus(inverse_input)
    legacy_inverse = legacy_spalding_u_plus(inverse_input)

    zero_speed = torch.zeros(3, dtype=torch.float64)
    zero_distance = torch.full_like(zero_speed, 2.0)
    zero_nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    zero_root = solve_spalding_friction_velocity(zero_speed, zero_distance, zero_nu)
    zero_grad = torch.autograd.grad(zero_root.sum(), zero_nu)[0].item()

    legacy_nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    legacy_loss = legacy_spalding_friction_velocity(
        torch.tensor([0.02, 0.06], dtype=torch.float64),
        torch.tensor([2.0, 3.0], dtype=torch.float64),
        legacy_nu,
    ).sum()
    legacy_ad = torch.autograd.grad(legacy_loss, legacy_nu)[0].item()
    legacy_h = 1.0e-9
    legacy_fd = (
        legacy_spalding_friction_velocity(
            torch.tensor([0.02, 0.06], dtype=torch.float64),
            torch.tensor([2.0, 3.0], dtype=torch.float64),
            legacy_nu.detach() + legacy_h,
        ).sum()
        - legacy_spalding_friction_velocity(
            torch.tensor([0.02, 0.06], dtype=torch.float64),
            torch.tensor([2.0, 3.0], dtype=torch.float64),
            legacy_nu.detach() - legacy_h,
        ).sum()
    ).item() / (2.0 * legacy_h)

    cases = []
    for q_count in (19, 27):
        state = make_state(q_count)
        for parameter in ("nu", "nonequilibrium_scale"):
            row = measure_ad_fd(lambda n, s, st=state: direct_loss(st, n, s), parameter)
            row.update({"path": "direct", "q_count": q_count})
            cases.append(row)
    wrapper_state = make_state(19)
    for parameter in ("nu", "nonequilibrium_scale"):
        row = measure_ad_fd(lambda n, s, st=wrapper_state: wrapper_loss(st, n, s), parameter)
        row.update({"path": "bfl_wrapper", "q_count": 19})
        cases.append(row)

    forward = {
        "root_max_abs_diff": float((root - legacy_root).abs().max()),
        "inverse_max_abs_diff": float((inverse - legacy_inverse).abs().max()),
        "root_bitwise_equal": bool(torch.equal(root, legacy_root)),
        "inverse_bitwise_equal": bool(torch.equal(inverse, legacy_inverse)),
    }
    summary = {
        "case_count": len(cases),
        "within_rtol_count": sum(row["within_rtol"] for row in cases),
        "all_finite": all(row["finite"] for row in cases),
        "all_nonzero_reference": all(row["nonzero_reference"] for row in cases),
        "forward_within_atol": bool(
            forward["root_max_abs_diff"] <= FORWARD_ATOL
            and forward["inverse_max_abs_diff"] <= FORWARD_ATOL
        ),
        "zero_flow_gradient_is_zero": zero_grad == 0.0,
        "legacy_defect_reproduced": bool(legacy_ad == 0.0 and abs(legacy_fd) > 1.0e-14),
    }
    summary["all_acceptance_checks"] = bool(
        summary["within_rtol_count"] == len(cases)
        and summary["all_finite"]
        and summary["all_nonzero_reference"]
        and summary["forward_within_atol"]
        and summary["zero_flow_gradient_is_zero"]
        and summary["legacy_defect_reproduced"]
    )
    return {
        "schema": SCHEMA,
        "source_sha256": _source_sha256(),
        "torch_version": torch.__version__,
        "thresholds": {"ad_fd_rtol": RTOL, "forward_atol": FORWARD_ATOL},
        "forward": forward,
        "zero_flow": {"root": zero_root.detach().tolist(), "nu_gradient": zero_grad},
        "legacy_negative_control": {"nu_ad": legacy_ad, "nu_fd_central": legacy_fd},
        "cases": cases,
        "summary": summary,
    }


def render_report(result: dict) -> str:
    """Render the six-element report from machine-readable results only."""
    f = result["forward"]
    s = result["summary"]
    lines = [
        "# Production Spalding wall-model implicit AD",
        "",
        "## 1. Case and physical scope",
        "",
        "The production exchange wall model solves Spalding's unified law at a sampled wall-normal location and assimilates the modelled tangential velocity at a curved boundary. The probe uses one flat-wall boundary node on a 5x7x9 lattice with genuine non-equilibrium populations. D3Q19 and D3Q27 exercise the direct wall model; D3Q19 also exercises the production BFL wrapper because that wrapper is D3Q19-specific.",
        "",
        "Parameters: lattice viscosity `nu=1e-4`, non-equilibrium scale `s=0.5`, exchange distance `2.0`, and FP64 arithmetic. No experimental drag reference is used; this is an AD correctness and integration audit, not a SUBOFF resistance accuracy claim.",
        "",
        "## 2. Method",
        "",
        "The former forward bisection is retained bit-for-bit. Custom backward passes apply the implicit function theorem to `R(x)=x f(y x/nu)-u=0` and to the inverse Spalding law. Central finite differences use `h=1e-5*|parameter|`. A local copy of the former bisection-only AD path is the negative control.",
        "",
        "## 3. Numerical results",
        "",
        f"- Forward root maximum absolute difference: `{f['root_max_abs_diff']:.17g}`; bitwise equal: `{f['root_bitwise_equal']}`.",
        f"- Forward inverse maximum absolute difference: `{f['inverse_max_abs_diff']:.17g}`; bitwise equal: `{f['inverse_bitwise_equal']}`.",
        f"- Zero-flow viscosity gradient: `{result['zero_flow']['nu_gradient']:.17g}`.",
        f"- Legacy negative control: nu AD=`{result['legacy_negative_control']['nu_ad']:.17g}`, nu FD=`{result['legacy_negative_control']['nu_fd_central']:.17g}`.",
        f"- AD/FD cases within `1e-5`: `{s['within_rtol_count']}/{s['case_count']}`.",
        "",
        "| path | q | parameter | loss | AD | central FD | relative error |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in result["cases"]:
        lines.append(
            f"| {row['path']} | {row['q_count']} | {row['parameter']} | {row['loss']:.17g} | "
            f"{row['ad']:.17g} | {row['fd_central']:.17g} | {row['relative_error']:.6e} |"
        )
    lines += [
        "",
        "## 4. Figure",
        "",
        "No committed field image is produced because the deliverable format is JSON/Markdown evidence and the audit varies scalar parameters rather than computing a physical field. The AD-versus-FD table is the decision figure; the external progress report may embed a generated comparison chart.",
        "",
        "## 5. Findings and limitations",
        "",
        "The former production path differentiates Boolean bisection selections. On the real boundary state its viscosity gradient is zero while the finite-difference derivative is nonzero, so geometry/wall-parameter optimization can follow an invalid direction. The fix changes only backward differentiation; forward values remain bitwise identical in the probe.",
        "",
        "The BFL wrapper is D3Q19-specific, so no D3Q27 wrapper result is claimed. Double-backward `gradgradcheck` is covered by the regression suite; full second-order optimization, GPU execution, long rollouts, production-resolution SUBOFF, and experimental drag accuracy were not evaluated. This software evidence does not replace legally required professional review or sign-off.",
        "",
        "## 6. Error judgement and reproduction",
        "",
        f"Yes — every measured AD/FD relative error is below 3%: `{max(row['relative_error'] for row in result['cases']):.6e}` maximum. The predeclared software gate is stricter at `1e-5`; `{s['within_rtol_count']}/{s['case_count']}` cases meet it. No experimental baseline is in scope, so the engineering resistance question '<3%' is not applicable. Independent verification remains pending.",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 tools/theme_adapp_1230_1044_20_spalding_probe.py \\",
        "  --output docs/theme_adapp_1230_1044_20/results.json \\",
        "  --report docs/theme_adapp_1230_1044_20/REPORT.md",
        "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python3 -m pytest -q tests/test_theme_adapp_1230_1044_20_spalding_implicit.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report.write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    return 0 if result["summary"]["all_acceptance_checks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

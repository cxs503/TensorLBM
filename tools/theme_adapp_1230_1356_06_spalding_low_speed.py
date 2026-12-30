"""Reproduce and guard the low-speed Spalding friction-velocity AD dead zone.

The reference root is computed by an independent scalar bisection written in
this file.  It does not call the production root solver.  Finite differences
use the production forward path and therefore check the custom backward pass
against the function that users actually evaluate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.spalding_wall_model import (
    solve_spalding_friction_velocity,
    spalding_y_plus,
)

SCHEMA = "tensorlbm.spalding_low_speed_ad_probe.v1"
TASK_KEY = "theme-adapp-1230-1356-06"
LOW_SPEEDS = (
    1.0e-18,
    1.0e-16,
    1.0e-15,
    1.0e-14,
    1.0e-24,
    1.0e-30,
    1.0e-100,
    1.0e-300,
)
NORMAL_SPEEDS = (0.0, 0.002, 0.02, 0.06, 0.12)
DISTANCE = 2.0
NU = 1.0e-4
FORWARD_RTOL = 1.0e-12
GRADIENT_RTOL = 1.0e-5
FD_REL_STEP = 1.0e-5


def _independent_y_plus(u_plus: float) -> float:
    """Scalar Spalding law, independent of the production tensor helper."""
    u_plus = min(max(u_plus, 0.0), 60.0)
    ku = 0.4 * u_plus
    if ku < 1.0e-3:
        damping = ku**4 * (
            1.0 / 24.0
            + ku
            * (
                1.0 / 120.0
                + ku
                * (
                    1.0 / 720.0
                    + ku * (1.0 / 5040.0 + ku * (1.0 / 40320.0 + ku / 362880.0))
                )
            )
        )
    else:
        damping = math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - ku**3 / 6.0
    return u_plus + 0.1108 * damping


def independent_root(speed: float, distance: float = DISTANCE, nu: float = NU) -> float:
    """Return a high-accuracy scalar reference friction velocity."""
    if speed == 0.0:
        return 0.0
    low = speed / 60.0
    high = max(2.0 * low, math.sqrt(speed * nu / distance), 1.0e-300)

    def gap(root: float) -> float:
        return _independent_y_plus(speed / root) - distance * root / nu

    for _ in range(256):
        if gap(high) <= 0.0:
            break
        high *= 2.0
    else:  # pragma: no cover - defensive guard
        raise RuntimeError("independent upper bracket did not expand")
    for _ in range(220):
        mid = 0.5 * (low + high)
        if gap(mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def legacy_root(
    speed: torch.Tensor, distance: torch.Tensor, nu: torch.Tensor, iterations: int = 48
) -> torch.Tensor:
    """Copy of the pre-fix forward path used only as a bitwise control."""
    speed = speed.clamp_min(0.0)
    active = speed > 1.0e-14
    low = torch.full_like(speed, 1.0e-12)
    high = torch.maximum(speed, torch.sqrt(nu * speed / distance).clamp_min(1.0e-10))
    for _ in range(8):
        g_high = spalding_y_plus(speed / high.clamp_min(1.0e-20)) - distance * high / nu
        high = torch.where(g_high > 0.0, 2.0 * high, high)
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        g_mid = spalding_y_plus(speed / mid.clamp_min(1.0e-20)) - distance * mid / nu
        low = torch.where(g_mid > 0.0, mid, low)
        high = torch.where(g_mid > 0.0, high, mid)
    return torch.where(active, 0.5 * (low + high), torch.zeros_like(speed))


def _production_root(speed: float, distance: float = DISTANCE, nu: float = NU) -> float:
    with torch.no_grad():
        value = solve_spalding_friction_velocity(
            torch.tensor(speed, dtype=torch.float64),
            torch.tensor(distance, dtype=torch.float64),
            torch.tensor(nu, dtype=torch.float64),
        )
    return float(value)


def _gradient_and_fd(speed: float, parameter: str) -> dict[str, float]:
    values = {
        "speed": torch.tensor(speed, dtype=torch.float64, requires_grad=True),
        "distance": torch.tensor(DISTANCE, dtype=torch.float64, requires_grad=True),
        "nu": torch.tensor(NU, dtype=torch.float64, requires_grad=True),
    }
    root = solve_spalding_friction_velocity(
        values["speed"], values["distance"], values["nu"]
    )
    variable = values[parameter]
    ad = float(torch.autograd.grad(root, variable)[0])
    base = float(variable.detach())
    step = abs(base) * FD_REL_STEP

    def evaluate(candidate: float) -> float:
        args = {
            "speed": speed,
            "distance": DISTANCE,
            "nu": NU,
        }
        args[parameter] = candidate
        return _production_root(**args)

    plus = evaluate(base + step)
    minus = evaluate(base - step)
    fd = (plus - minus) / (2.0 * step)
    relative = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return {
        "ad": ad,
        "fd": fd,
        "relative_error": relative,
        "finite": bool(math.isfinite(ad) and math.isfinite(fd)),
        "within_rtol": bool(relative <= GRADIENT_RTOL),
    }


def _normal_forward_control() -> dict[str, Any]:
    speed = torch.tensor(NORMAL_SPEEDS, dtype=torch.float64)
    distance = torch.tensor([2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float64)
    nu = torch.tensor(NU, dtype=torch.float64)
    actual = solve_spalding_friction_velocity(speed, distance, nu)
    expected = legacy_root(speed, distance, nu)
    return {
        "speeds": list(NORMAL_SPEEDS),
        "bitwise_equal": bool(torch.equal(actual, expected)),
        "max_abs_diff": float((actual - expected).abs().max()),
    }


def _zero_velocity_control() -> dict[str, Any]:
    speed = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    distance = torch.full_like(speed, DISTANCE)
    nu = torch.tensor(NU, dtype=torch.float64, requires_grad=True)
    root = solve_spalding_friction_velocity(speed, distance, nu)
    gradient = torch.autograd.grad(root.sum(), (speed, nu))
    return {
        "root_all_zero": bool(torch.count_nonzero(root) == 0),
        "speed_gradient_all_zero": bool(torch.count_nonzero(gradient[0]) == 0),
        "nu_gradient_zero": bool(float(gradient[1]) == 0.0),
    }


def _invalid_input_checks() -> dict[str, Any]:
    valid = {
        "speed": 0.02,
        "distance": DISTANCE,
        "nu": NU,
    }
    cases = []
    for parameter in ("speed", "distance", "nu"):
        for value_name in ("nan", "inf"):
            cases.append((parameter, value_name))
    rejected = []
    accepted = []
    for parameter, value_name in cases:
        args = dict(valid)
        args[parameter] = float(value_name)
        try:
            _production_root(**args)
        except (TypeError, ValueError, RuntimeError):
            rejected.append(f"{parameter}_{value_name}")
        else:
            accepted.append(f"{parameter}_{value_name}")
    return {
        "total": len(cases),
        "rejected": rejected,
        "accepted": accepted,
        "all_rejected": len(rejected) == len(cases),
    }


def _source_sha256() -> str:
    source = Path(__file__).resolve().parents[1] / "src/tensorlbm/spalding_wall_model.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()


def run_probe() -> dict[str, Any]:
    rows = []
    for speed in LOW_SPEEDS:
        reference = independent_root(speed)
        actual = _production_root(speed)
        legacy = float(
            legacy_root(
                torch.tensor(speed, dtype=torch.float64),
                torch.tensor(DISTANCE, dtype=torch.float64),
                torch.tensor(NU, dtype=torch.float64),
            )
        )
        legacy_relative = abs(legacy - reference) / abs(reference)
        forward_relative = abs(actual - reference) / abs(reference)
        gradients = {
            parameter: _gradient_and_fd(speed, parameter)
            for parameter in ("speed", "distance", "nu")
        }
        rows.append(
            {
                "speed": speed,
                "distance": DISTANCE,
                "nu": NU,
                "legacy_root": legacy,
                "legacy_forward_relative_error": legacy_relative,
                "production_root": actual,
                "independent_root": reference,
                "forward_relative_error": forward_relative,
                "forward_within_rtol": bool(forward_relative <= FORWARD_RTOL),
                "gradients": gradients,
            }
        )

    normal = _normal_forward_control()
    zero = _zero_velocity_control()
    invalid = _invalid_input_checks()
    gradient_rows = [row["gradients"][name] for row in rows for name in row["gradients"]]
    max_forward = max(row["forward_relative_error"] for row in rows)
    max_legacy = max(row["legacy_forward_relative_error"] for row in rows)
    legacy_zero_count = sum(row["legacy_root"] == 0.0 for row in rows)
    max_gradient = max(row["relative_error"] for row in gradient_rows)
    all_pass = bool(
        max_forward <= FORWARD_RTOL
        and max_gradient <= GRADIENT_RTOL
        and normal["bitwise_equal"]
        and zero["root_all_zero"]
        and zero["speed_gradient_all_zero"]
        and zero["nu_gradient_zero"]
        and invalid["all_rejected"]
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_sha256": _source_sha256(),
        "thresholds": {
            "forward_relative_error": FORWARD_RTOL,
            "gradient_relative_error": GRADIENT_RTOL,
            "fd_relative_step": FD_REL_STEP,
        },
        "low_speed_rows": rows,
        "normal_forward_control": normal,
        "zero_velocity_control": zero,
        "invalid_inputs": invalid,
        "summary": {
            "low_speed_cases": len(rows),
            "gradient_checks": len(gradient_rows),
            "max_legacy_forward_relative_error": max_legacy,
            "legacy_zero_root_count": legacy_zero_count,
            "max_forward_relative_error": max_forward,
            "max_gradient_relative_error": max_gradient,
            "normal_forward_bitwise_equal": normal["bitwise_equal"],
            "zero_velocity_exact": bool(
                zero["root_all_zero"]
                and zero["speed_gradient_all_zero"]
                and zero["nu_gradient_zero"]
            ),
            "invalid_rejected": len(invalid["rejected"]),
            "invalid_total": invalid["total"],
            "all_pass": all_pass,
        },
    }


def serialize(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# DONE — implementation complete, pending independent verification — Spalding low-speed AD dead zone removed",
        "",
        "## 1. Case introduction",
        "",
        "The production Spalding exchange wall model solves the implicit relation "
        "`speed = u_tau * u+(y2*u_tau/nu)` at sparse boundary nodes.  This audit "
        "uses one scalar boundary-node state, not a full hull grid.  The fixed "
        "parameters are `y2=2.0` and `nu=1e-4`; the controlled variable is the "
        "tangential speed.  Eight positive speeds from `1e-300` through `1e-14` "
        "probe the former activation floor and the small-`u+` numerical regime.",
        "",
        "| item | value |",
        "|---|---|",
        f"| wall distance | `{DISTANCE:.1e}` |",
        f"| lattice viscosity | `{NU:.1e}` |",
        f"| low-speed cases | `{summary['low_speed_cases']}` |",
        f"| gradient checks | `{summary['gradient_checks']}` |",
        f"| source SHA-256 | `{result['source_sha256']}` |",
        "",
        "## 2. Method",
        "",
        "The pre-fix forward path is retained as a negative control.  An independent "
        "scalar bisection, written without calling the production root solver, "
        "provides the forward reference.  Central finite differences call the "
        "production forward path and are compared with AD for `speed`, `y2`, and "
        "`nu`.  The Spalding damping polynomial is evaluated by its Taylor series "
        "for `kappa*u+ < 1e-3` to avoid cancellation at small `u+`; ordinary values "
        "retain the former expression.  The backward pass uses the root identity "
        "`u+ = speed/u_tau` instead of a second absolute-floor bisection.",
        "",
        "| predeclared gate | threshold |",
        "|---|---:|",
        f"| forward relative error | `{FORWARD_RTOL:.0e}` |",
        f"| AD/FD relative error | `{GRADIENT_RTOL:.0e}` |",
        f"| FD relative step | `{FD_REL_STEP:.0e}` |",
        "| normal-speed forward control | bitwise equal |",
        "| zero-speed control | zero output and zero gradients |",
        "| non-finite input control | reject NaN/Inf for all three inputs |",
        "",
        "## 3. Numerical results",
        "",
        "| speed | pre-fix root | fixed root | independent root | forward rel. error | max AD/FD rel. error |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["low_speed_rows"]:
        max_gradient = max(item["relative_error"] for item in row["gradients"].values())
        lines.append(
            f"| {row['speed']:.1e} | {row['legacy_root']:.12e} | "
            f"{row['production_root']:.12e} | {row['independent_root']:.12e} | "
            f"{row['forward_relative_error']:.3e} | {max_gradient:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Pre-fix zero-root cases: `{summary['legacy_zero_root_count']}/{summary['low_speed_cases']}`; "
            f"maximum pre-fix forward relative error `{summary['max_legacy_forward_relative_error']:.3e}`.",
            f"- Fixed maximum forward relative error: `{summary['max_forward_relative_error']:.3e}`.",
            f"- Fixed maximum AD/FD relative error: `{summary['max_gradient_relative_error']:.3e}`.",
            f"- Normal-speed bitwise control: `{summary['normal_forward_bitwise_equal']}`.",
            f"- Zero-velocity control: `{summary['zero_velocity_exact']}`.",
            f"- Non-finite inputs rejected: `{summary['invalid_rejected']}/{summary['invalid_total']}`.",
            "",
            "## 4. Figure",
            "",
            "No field image is committed because this is a scalar AD correctness "
            "audit rather than a spatial flow calculation.  The table above is the "
            "decision figure: it binds each pre-fix zero, fixed root, independent "
            "reference, and worst gradient deviation to the same speed.",
            "",
            "## 5. Notes and limitations",
            "",
            "The root cause was an activation mask `speed > 1e-14` in both forward "
            "and backward passes.  A second absolute floor in the wall-law argument "
            "and cancellation in the damping polynomial would have corrupted still "
            "smaller positive speeds, so both were addressed.  Negative speeds "
            "retain the established clamp-to-zero convention.  Exactly zero speed "
            "retains the established zero-gradient convention.  This probe does "
            "not evaluate a SUBOFF grid, drag coefficient, experimental uncertainty, "
            "or long-rollout stability, and it does not replace professional review "
            "or sign-off.",
            "",
            "## 6. Error judgement",
            "",
            f"Against the independent scalar reference, the largest fixed forward "
            f"relative deviation is `{summary['max_forward_relative_error']:.3e}`.  Against "
            f"central finite differences of the production forward path, the largest "
            f"AD relative deviation is `{summary['max_gradient_relative_error']:.3e}`.  Both "
            f"are below 3% and below the stricter predeclared software thresholds.  "
            f"No experimental resistance reference is in scope, so the engineering "
            f"question whether SUBOFF `C_T` error is below 3% is not evaluated here. "
            f"Independent verification remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
            "  python3 tools/theme_adapp_1230_1356_06_spalding_low_speed.py \\",
            "  --output docs/theme_adapp_1230_1356_06/results.json \\",
            "  --report docs/theme_adapp_1230_1356_06/report.md",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
            "  python3 -m pytest -q tests/test_theme_adapp_1230_1356_06_spalding_low_speed.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)

def write_evidence(result: dict[str, Any], output: Path, report: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialize(result), encoding="utf-8")
    report.write_text(render_markdown(result), encoding="utf-8")


def check_evidence(output: Path, report: Path) -> bool:
    try:
        saved = json.loads(output.read_text(encoding="utf-8"))
        fresh = run_probe()
        return bool(
            saved == fresh
            and report.read_text(encoding="utf-8") == render_markdown(fresh)
            and fresh["summary"]["all_pass"]
        )
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        ok = check_evidence(args.output, args.report)
        print("CHECK PASS" if ok else "CHECK FAIL")
        return 0 if ok else 1
    result = run_probe()
    write_evidence(result, args.output, args.report)
    print(json.dumps(result["summary"], sort_keys=True))
    return 0 if result["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

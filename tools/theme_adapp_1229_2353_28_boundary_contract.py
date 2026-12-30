"""Reproducible audit for differentiable boundary-spec numeric validation.

Run from the repository root::

    PYTHONPATH=src python3 tools/theme_adapp_1229_2353_28_boundary_contract.py \
        --output docs/theme_adapp_1229_2353_28_boundary_contract.json --check

The audit uses only deterministic, small CPU tensors.  It checks that invalid
specifications fail at construction, that valid Python-scalar and 0-dim tensor
forms are bitwise equivalent in the boundary phase, and that representative
boundary-parameter gradients agree with central finite differences.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, apply_boundaries

TASK_KEY = "theme-adapp-1229-2353-28"
GRADIENT_TOLERANCE = 1e-6
FD_STEP = 1e-5


def invalid_cases() -> list[tuple[str, type, dict]]:
    """Return the predeclared malformed boundary-specification cases."""
    return [
        ("inlet.ux=True", InletSpec, {"ux": True}),
        ("inlet.ux=False", InletSpec, {"ux": False}),
        ("inlet.ux=complex", InletSpec, {"ux": 0.1 + 0.0j}),
        ("inlet.ux=tensor[1]", InletSpec, {"ux": torch.tensor([0.1])}),
        ("inlet.ux=tensor[1,1]", InletSpec, {"ux": torch.tensor([[0.1]])}),
        ("inlet.ux=bool-tensor", InletSpec, {"ux": torch.tensor(True)}),
        ("inlet.ux=complex-tensor", InletSpec, {"ux": torch.tensor(0.1 + 0.0j)}),
        ("inlet.ux=nan", InletSpec, {"ux": math.nan}),
        ("inlet.ux=inf", InletSpec, {"ux": math.inf}),
        ("inlet.ux=-inf", InletSpec, {"ux": -math.inf}),
        ("inlet.ux=str", InletSpec, {"ux": "0.1"}),
        ("inlet.rho0=True", InletSpec, {"rho0": True}),
        ("inlet.rho0=0", InletSpec, {"rho0": 0.0}),
        ("inlet.rho0=-1", InletSpec, {"rho0": -1.0}),
        ("inlet.rho0=nan", InletSpec, {"rho0": math.nan}),
        ("inlet.rho0=inf", InletSpec, {"rho0": math.inf}),
        ("inlet.rho0=tensor[1]", InletSpec, {"rho0": torch.tensor([1.0])}),
        ("inlet.uy=complex", InletSpec, {"uy": 0.1 + 0.0j}),
        ("inlet.uz=nan", InletSpec, {"uz": math.nan}),
        ("inlet.zouhe.ux=1", InletSpec, {"method": "zouhe", "ux": 1.0}),
        ("inlet.zouhe.ux>1", InletSpec, {"method": "zouhe", "ux": 1.1}),
        ("inlet.zouhe.ux=tensor(1)", InletSpec, {"method": "zouhe", "ux": torch.tensor(1.0)}),
        ("outlet.u_conv=True", OutletSpec, {"method": "convective", "u_conv": True}),
        ("outlet.u_conv=False", OutletSpec, {"method": "convective", "u_conv": False}),
        ("outlet.u_conv=complex", OutletSpec, {"method": "convective", "u_conv": 0.1 + 0.0j}),
        ("outlet.u_conv=tensor[1]", OutletSpec, {"method": "convective", "u_conv": torch.tensor([0.1])}),
        ("outlet.u_conv=bool-tensor", OutletSpec, {"method": "convective", "u_conv": torch.tensor(True)}),
        ("outlet.u_conv=nan", OutletSpec, {"method": "convective", "u_conv": math.nan}),
        ("outlet.u_conv=inf", OutletSpec, {"method": "convective", "u_conv": math.inf}),
        ("outlet.u_conv=str", OutletSpec, {"method": "convective", "u_conv": "0.1"}),
        ("outlet.u_conv=0", OutletSpec, {"method": "convective", "u_conv": 0.0}),
        ("outlet.u_conv<0", OutletSpec, {"method": "convective", "u_conv": -0.1}),
        ("outlet.u_conv=1", OutletSpec, {"method": "convective", "u_conv": 1.0}),
        ("outlet.u_conv>1", OutletSpec, {"method": "convective", "u_conv": 1.1}),
        ("outlet.u_conv=tensor(1)", OutletSpec, {"method": "convective", "u_conv": torch.tensor(1.0)}),
        ("wall.rho0=True", WallSpec, {"method": "freestream", "rho0": True}),
        ("wall.rho0=0", WallSpec, {"method": "freestream", "rho0": 0.0}),
        ("wall.rho0=-1", WallSpec, {"method": "freestream", "rho0": -1.0}),
        ("wall.rho0=nan", WallSpec, {"method": "freestream", "rho0": math.nan}),
        ("wall.rho0=inf", WallSpec, {"method": "freestream", "rho0": math.inf}),
        ("wall.rho0=tensor[1]", WallSpec, {"method": "freestream", "rho0": torch.tensor([1.0])}),
        ("wall.ux=True", WallSpec, {"method": "freestream", "ux": True}),
        ("wall.ux=complex", WallSpec, {"method": "freestream", "ux": 0.1 + 0.0j}),
        ("wall.ux=tensor[1]", WallSpec, {"method": "freestream", "ux": torch.tensor([0.1])}),
        ("wall.ux=nan", WallSpec, {"method": "freestream", "ux": math.nan}),
        ("wall.uy=inf", WallSpec, {"method": "freestream", "uy": math.inf}),
        ("wall.uz=-inf", WallSpec, {"method": "freestream", "uz": -math.inf}),
        ("wall.uz=str", WallSpec, {"method": "freestream", "uz": "0.1"}),
    ]


def valid_specs() -> list[tuple[str, object]]:
    """Return valid scalar and tensor specifications used by the audit."""
    return [
        ("inlet.default", InletSpec()),
        ("inlet.equilibrium.float", InletSpec(ux=0.05, uy=0.01, uz=-0.02, rho0=1.02)),
        (
            "inlet.equilibrium.tensor",
            InletSpec(
                ux=torch.tensor(0.05, dtype=torch.float64),
                uy=torch.tensor(0.01, dtype=torch.float64),
                uz=torch.tensor(-0.02, dtype=torch.float64),
                rho0=torch.tensor(1.02, dtype=torch.float64),
            ),
        ),
        ("inlet.zouhe.float", InletSpec(method="zouhe", ux=0.05, rho0=1.02)),
        (
            "inlet.zouhe.tensor",
            InletSpec(method="zouhe", ux=torch.tensor(0.05, dtype=torch.float64)),
        ),
        ("outlet.default", OutletSpec()),
        ("outlet.copy.explicit", OutletSpec(method="copy", u_conv=0.1)),
        ("outlet.convective.float", OutletSpec(method="convective", u_conv=0.06)),
        (
            "outlet.convective.tensor",
            OutletSpec(method="convective", u_conv=torch.tensor(0.06, dtype=torch.float64)),
        ),
        ("wall.default", WallSpec()),
        ("wall.free-slip.float", WallSpec(method="free-slip", ux=0.05)),
        (
            "wall.freestream.float",
            WallSpec(method="freestream", rho0=1.02, ux=0.05, uy=0.01, uz=-0.02),
        ),
        (
            "wall.freestream.tensor",
            WallSpec(
                method="freestream",
                rho0=torch.tensor(1.02, dtype=torch.float64),
                ux=torch.tensor(0.05, dtype=torch.float64),
            ),
        ),
        (
            "wall.per-face.float",
            WallSpec(method="free-slip", overrides={"+z": WallSpec(method="freestream", ux=0.05)}),
        ),
        (
            "wall.per-face.tensor",
            WallSpec(
                method="free-slip",
                overrides={
                    "+z": WallSpec(
                        method="freestream", ux=torch.tensor(0.05, dtype=torch.float64)
                    )
                },
            ),
        ),
    ]


def valid_pairs() -> list[tuple[str, dict, dict]]:
    """Return equivalent Python-scalar and 0-dim tensor boundary kwargs."""
    return [
        (
            "inlet.equilibrium",
            {"inlet": InletSpec(ux=0.05, uy=0.01, uz=-0.02, rho0=1.02)},
            {
                "inlet": InletSpec(
                    ux=torch.tensor(0.05, dtype=torch.float64),
                    uy=torch.tensor(0.01, dtype=torch.float64),
                    uz=torch.tensor(-0.02, dtype=torch.float64),
                    rho0=torch.tensor(1.02, dtype=torch.float64),
                )
            },
        ),
        (
            "inlet.zouhe",
            {"inlet": InletSpec(method="zouhe", ux=0.05, rho0=1.02)},
            {
                "inlet": InletSpec(
                    method="zouhe",
                    ux=torch.tensor(0.05, dtype=torch.float64),
                    rho0=torch.tensor(1.02, dtype=torch.float64),
                )
            },
        ),
        (
            "outlet.convective",
            {"outlet": OutletSpec(method="convective", u_conv=0.06)},
            {
                "outlet": OutletSpec(
                    method="convective", u_conv=torch.tensor(0.06, dtype=torch.float64)
                )
            },
        ),
        (
            "wall.freestream",
            {"walls": WallSpec(method="freestream", rho0=1.02, ux=0.05, uy=0.01)},
            {
                "walls": WallSpec(
                    method="freestream",
                    rho0=torch.tensor(1.02, dtype=torch.float64),
                    ux=torch.tensor(0.05, dtype=torch.float64),
                    uy=torch.tensor(0.01, dtype=torch.float64),
                )
            },
        ),
        (
            "wall.per-face",
            {
                "walls": WallSpec(
                    method="free-slip",
                    overrides={"+z": WallSpec(method="freestream", ux=0.05)},
                )
            },
            {
                "walls": WallSpec(
                    method="free-slip",
                    overrides={
                        "+z": WallSpec(
                            method="freestream", ux=torch.tensor(0.05, dtype=torch.float64)
                        )
                    },
                )
            },
        ),
        (
            "combined",
            {
                "inlet": InletSpec(method="zouhe", ux=0.05),
                "outlet": OutletSpec(method="convective", u_conv=0.06),
                "walls": WallSpec(method="freestream", rho0=1.02, ux=0.04),
            },
            {
                "inlet": InletSpec(method="zouhe", ux=torch.tensor(0.05, dtype=torch.float64)),
                "outlet": OutletSpec(
                    method="convective", u_conv=torch.tensor(0.06, dtype=torch.float64)
                ),
                "walls": WallSpec(
                    method="freestream",
                    rho0=torch.tensor(1.02, dtype=torch.float64),
                    ux=torch.tensor(0.04, dtype=torch.float64),
                ),
            },
        ),
    ]


def gradient_cases() -> list[tuple[str, float, object]]:
    """Return representative differentiable boundary-parameter factories."""
    return [
        ("inlet.equilibrium.ux", 0.05, lambda value: InletSpec(ux=value)),
        ("inlet.zouhe.ux", 0.05, lambda value: InletSpec(method="zouhe", ux=value)),
        ("inlet.equilibrium.rho0", 1.02, lambda value: InletSpec(rho0=value)),
        (
            "outlet.convective.u_conv",
            0.06,
            lambda value: OutletSpec(method="convective", u_conv=value),
        ),
        ("wall.freestream.ux", 0.05, lambda value: WallSpec(method="freestream", ux=value)),
        (
            "wall.freestream.rho0",
            1.02,
            lambda value: WallSpec(method="freestream", rho0=value),
        ),
    ]


def _mutation_checks() -> list[dict[str, object]]:
    """Check that use-time revalidation catches tensors mutated after construction."""
    f_str, outlet_prev, _weights = _tensors()
    results: list[dict[str, object]] = []

    def check(name: str, kwargs: dict) -> None:
        try:
            apply_boundaries(f_str, outlet_prev=outlet_prev, **kwargs)
        except ValueError:
            results.append({"case": name, "rejected": True})
        except Exception as error:
            results.append({"case": name, "rejected": False, "error": type(error).__name__})
        else:
            results.append({"case": name, "rejected": False})

    ux = torch.tensor(0.05, dtype=torch.float64)
    inlet = InletSpec(method="zouhe", ux=ux)
    ux.fill_(1.0)
    check("mutated.inlet.zouhe.ux", {"inlet": inlet})

    u_conv = torch.tensor(0.06, dtype=torch.float64)
    outlet = OutletSpec(method="convective", u_conv=u_conv)
    u_conv.fill_(1.0)
    check("mutated.outlet.u_conv", {"outlet": outlet})

    rho0 = torch.tensor(1.02, dtype=torch.float64)
    walls = WallSpec(method="freestream", rho0=rho0)
    rho0.fill_(0.0)
    check("mutated.wall.rho0", {"walls": walls})

    override_ux = torch.tensor(0.05, dtype=torch.float64)
    walls = WallSpec(
        method="free-slip",
        overrides={"+z": WallSpec(method="freestream", ux=override_ux)},
    )
    override_ux.fill_(math.nan)
    check("mutated.wall.override.ux", {"walls": walls})
    return results


def _tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(235328)
    f_str = torch.randn(19, 2, 3, 4, generator=generator, dtype=torch.float64)
    outlet_prev = torch.randn(19, 2, 3, 1, generator=generator, dtype=torch.float64)
    weights = torch.randn(f_str.shape, generator=generator, dtype=torch.float64)
    return f_str, outlet_prev, weights


def _gradient_error(factory, initial: float, f_str, outlet_prev, weights) -> tuple[float, float]:
    leaf = torch.tensor(initial, dtype=torch.float64, requires_grad=True)

    def objective(value: torch.Tensor) -> torch.Tensor:
        spec = factory(value)
        kwargs = {}
        if isinstance(spec, InletSpec):
            kwargs["inlet"] = spec
        elif isinstance(spec, OutletSpec):
            kwargs["outlet"] = spec
        else:
            kwargs["walls"] = spec
        out = apply_boundaries(f_str, outlet_prev=outlet_prev, **kwargs)
        return (out * weights).sum()

    ad = torch.autograd.grad(objective(leaf), leaf)[0]
    with torch.no_grad():
        fd = (objective(leaf + FD_STEP) - objective(leaf - FD_STEP)) / (2.0 * FD_STEP)
    ad_value = float(ad.detach())
    fd_value = float(fd.detach())
    scale = max(abs(ad_value), abs(fd_value), 1e-300)
    return abs(ad_value - fd_value) / scale, ad_value


def run_audit() -> dict:
    """Execute the deterministic audit and return JSON-compatible evidence."""
    invalid = invalid_cases()
    rejected = 0
    false_accepts: list[str] = []
    unexpected_errors: list[dict[str, str]] = []
    warning_cases: list[str] = []
    for name, spec_type, kwargs in invalid:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                spec_type(**kwargs)
            except ValueError:
                rejected += 1
            except Exception as error:  # evidence must record the exact failure class
                unexpected_errors.append({"case": name, "error": type(error).__name__})
            else:
                false_accepts.append(name)
        if caught:
            warning_cases.append(name)

    valid = valid_specs()
    f_str, outlet_prev, weights = _tensors()
    bitwise_pairs = []
    for name, scalar_kwargs, tensor_kwargs in valid_pairs():
        scalar_out = apply_boundaries(f_str, outlet_prev=outlet_prev, **scalar_kwargs)
        tensor_out = apply_boundaries(f_str, outlet_prev=outlet_prev, **tensor_kwargs)
        bitwise_pairs.append({"case": name, "equal": torch.equal(scalar_out, tensor_out)})

    mutations = _mutation_checks()
    gradients = []
    for name, initial, factory in gradient_cases():
        error, ad_value = _gradient_error(factory, initial, f_str, outlet_prev, weights)
        gradients.append(
            {
                "case": name,
                "ad": ad_value,
                "relative_error": error,
                "finite": math.isfinite(error) and math.isfinite(ad_value),
                "nonzero": ad_value != 0.0,
            }
        )

    invalid_pass = (
        rejected == len(invalid)
        and not false_accepts
        and not unexpected_errors
        and not warning_cases
    )
    valid_pass = len(valid) >= 12 and all(item["equal"] for item in bitwise_pairs)
    gradient_pass = all(
        item["finite"] and item["nonzero"] and item["relative_error"] <= GRADIENT_TOLERANCE
        for item in gradients
    )
    mutation_pass = len(mutations) == 4 and all(item["rejected"] for item in mutations)
    return {
        "schema_version": 1,
        "task_key": TASK_KEY,
        "summary": {
            "pass": invalid_pass and valid_pass and gradient_pass and mutation_pass,
            "invalid_rejected": rejected,
            "invalid_total": len(invalid),
            "false_accepts": false_accepts,
            "unexpected_errors": unexpected_errors,
            "warning_cases": warning_cases,
            "valid_specs": len(valid),
            "bitwise_pairs": len(bitwise_pairs),
            "bitwise_pairs_equal": sum(item["equal"] for item in bitwise_pairs),
            "mutation_cases": len(mutations),
            "mutation_cases_rejected": sum(item["rejected"] for item in mutations),
            "gradient_cases": len(gradients),
            "gradient_cases_pass": sum(
                item["finite"]
                and item["nonzero"]
                and item["relative_error"] <= GRADIENT_TOLERANCE
                for item in gradients
            ),
            "gradient_tolerance": GRADIENT_TOLERANCE,
            "fd_step": FD_STEP,
        },
        "invalid_cases": [
            {"case": name, "rejected": name not in false_accepts and name not in warning_cases}
            for name, _spec_type, _kwargs in invalid
        ],
        "bitwise_pairs": bitwise_pairs,
        "mutations": mutations,
        "gradients": gradients,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON evidence to this path")
    parser.add_argument("--check", action="store_true", help="exit nonzero unless the audit passes")
    args = parser.parse_args()
    result = run_audit()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if not args.check or result["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

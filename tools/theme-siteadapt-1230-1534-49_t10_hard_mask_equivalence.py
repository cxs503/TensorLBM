#!/usr/bin/env python3
"""FP64 hard-mask GEMM/eager equivalence for the Zou-He/convective-outlet chain.

The case is deliberately small and deterministic.  It compares the eager production
step with both GEMM collision forms on the same 20-step hard-solid rollout and records
raw final states plus per-step force, drag-coefficient, and kinetic-energy histories.
The eager discrete operator is the numerical reference; this is not an experimental or
engineering-acceptance claim.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    obstacle_force,
    rollout,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA_VERSION = 1
TOLERANCE = 1.0e-10
NEGATIVE_CONTROL_THRESHOLD = 1.0e-6
CASE: dict[str, Any] = {
    "name": "hard-mask-zouhe-convective-fp64",
    "grid": {"nz": 8, "ny": 10, "nx": 20},
    "steps": 20,
    "dtype": "float64",
    "device": "cpu",
    "threads": 1,
    "tau": 0.5036,
    "rho0": 1.0,
    "u_in": 0.08,
    "sphere": {"cx": 10.0, "cy": 5.0, "cz": 4.0, "radius": 2.3},
    "initial_noise_amplitude": 0.02,
    "seed": 23,
    "boundaries": {
        "inlet": "zouhe",
        "outlet": "convective",
        "walls": "free-slip",
    },
    "observables": {
        "cd": "force_x / (0.5 * rho0 * u_in**2 * pi * radius**2)",
        "energy": "sum_fluid 0.5 * rho * |u|**2",
        "final_state_relative_difference": "max_abs_diff / max_abs_reference",
        "history_relative_difference": "max_elementwise_abs_diff / max(abs_reference, 1e-300)",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _encode_final_state(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy().astype(np.float64, copy=False)
    return base64.b64encode(array.tobytes()).decode("ascii")


def _encode_mask(mask: torch.Tensor) -> str:
    return base64.b64encode(mask.detach().cpu().contiguous().numpy().tobytes()).decode("ascii")


def _decode_mask(payload: Any, shape: tuple[int, int, int], name: str) -> torch.Tensor:
    if not isinstance(payload, str):
        raise ValueError(f"{name} must be a base64 bool string")
    try:
        raw = base64.b64decode(payload.encode("ascii"), validate=True)
        array = np.frombuffer(raw, dtype=np.bool_)
        if array.size != math.prod(shape):
            raise ValueError("payload size does not match mask shape")
        return torch.from_numpy(array.reshape(shape).copy())
    except (ValueError, TypeError) as error:
        raise ValueError(f"{name} is invalid: {error}") from error


def _decode_final_state(arm: dict[str, Any], name: str) -> torch.Tensor:
    payload = arm.get("final_state")
    if not isinstance(payload, str):
        raise ValueError(f"{name}.final_state must be a base64 float64 string")
    try:
        raw = base64.b64decode(payload.encode("ascii"), validate=True)
        shape = tuple(arm.get("final_state_shape", ()))
        array = np.frombuffer(raw, dtype=np.float64)
        if math.prod(shape) != array.size:
            raise ValueError("payload size does not match final_state_shape")
        return torch.from_numpy(array.reshape(shape).copy())
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"{name}.final_state is invalid: {error}") from error


def _relative_difference(actual: torch.Tensor, reference: torch.Tensor) -> float:
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: {tuple(actual.shape)} != {tuple(reference.shape)}")
    scale = float(reference.abs().max().clamp_min(1.0e-300))
    return float((actual - reference).abs().max()) / scale


def _history_relative_difference(actual: list[float], reference: list[float]) -> float:
    if len(actual) != len(reference):
        raise ValueError("history length mismatch")
    a = torch.tensor(actual, dtype=torch.float64)
    b = torch.tensor(reference, dtype=torch.float64)
    return float(((a - b).abs() / b.abs().clamp_min(1.0e-300)).max())


def _scalar_relative_difference(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(reference), 1.0e-300)


def _initial_field(case: dict[str, Any]) -> torch.Tensor:
    grid = case["grid"]
    shape = (grid["nz"], grid["ny"], grid["nx"])
    dtype = getattr(torch, case["dtype"])
    ones = torch.ones(shape, dtype=dtype)
    zeros = torch.zeros(shape, dtype=dtype)
    generator = torch.Generator().manual_seed(case["seed"])
    noise = torch.rand((19, *shape), generator=generator, dtype=dtype) - 0.5
    return equilibrium3d(ones, case["u_in"] * ones, zeros, zeros) + (
        case["initial_noise_amplitude"] * noise
    )


def _solid_mask(case: dict[str, Any]) -> torch.Tensor:
    grid = case["grid"]
    sphere = case["sphere"]
    return sphere_mask(
        grid["nx"],
        grid["ny"],
        grid["nz"],
        sphere["cx"],
        sphere["cy"],
        sphere["cz"],
        sphere["radius"],
        torch.device(case["device"]),
    )


def _kinetic_energy(f: torch.Tensor, fluid: torch.Tensor) -> float:
    rho = f.sum(dim=0)
    momentum = torch.einsum("qd,q...->d...", C.to(dtype=f.dtype), f)
    velocity = momentum / rho.clamp_min(1.0e-300)
    energy = 0.5 * rho * velocity.square().sum(dim=0)
    return float(energy[fluid].sum())


def _cd_normalizer(case: dict[str, Any]) -> float:
    area = math.pi * case["sphere"]["radius"] ** 2
    return 0.5 * case["rho0"] * case["u_in"] ** 2 * area


def _run_arm(
    name: str,
    f0: torch.Tensor,
    case: dict[str, Any],
    mask: torch.Tensor,
    *,
    form: str | None = None,
    tau: float | None = None,
) -> dict[str, Any]:
    inlet = InletSpec(ux=case["u_in"], rho0=case["rho0"], method="zouhe")
    outlet = OutletSpec(method="convective")
    walls = WallSpec(method="free-slip")
    step_kwargs = {"form": form} if form is not None else None
    final, probes = rollout(
        f0,
        case["steps"],
        case["tau"] if tau is None else tau,
        mask,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        return_probes=True,
        step_fn=differentiable_step_gemm if form is not None else None,
        step_kwargs=step_kwargs,
    )
    solid = mask.to(dtype=final.dtype)
    fluid = ~mask
    force = torch.stack([obstacle_force(probe, solid) for probe in probes])
    normalizer = _cd_normalizer(case)
    cd = force[:, 0] / normalizer
    energy_history = [_kinetic_energy(probe, fluid) for probe in probes]
    final_energy = _kinetic_energy(final, fluid)
    return {
        "form": "eager" if form is None else form,
        "tau": case["tau"] if tau is None else tau,
        "final_state": _encode_final_state(final),
        "final_state_sha256": _tensor_sha256(final),
        "final_state_shape": list(final.shape),
        "solid_mask": _encode_mask(mask),
        "force_x_history": force[:, 0].detach().cpu().tolist(),
        "cd_history": cd.detach().cpu().tolist(),
        "energy_history": energy_history,
        "final_energy": final_energy,
    }


def _compare_to_eager(arm: dict[str, Any], eager: dict[str, Any]) -> dict[str, Any]:
    actual_state = _decode_final_state(arm, "actual")
    reference_state = _decode_final_state(eager, "reference")
    metrics = {
        "final_state_max_rel": _relative_difference(actual_state, reference_state),
        "force_x_history_max_rel": _history_relative_difference(
            arm["force_x_history"], eager["force_x_history"]
        ),
        "cd_history_max_rel": _history_relative_difference(
            arm["cd_history"], eager["cd_history"]
        ),
        "energy_history_max_rel": _history_relative_difference(
            arm["energy_history"], eager["energy_history"]
        ),
        "final_energy_rel": _scalar_relative_difference(
            arm["final_energy"], eager["final_energy"]
        ),
    }
    metrics["within_tolerance"] = all(value <= TOLERANCE for value in metrics.values())
    return metrics


def run_case() -> dict[str, Any]:
    """Run the complete deterministic case and return raw evidence plus comparisons."""
    torch.set_num_threads(CASE["threads"])
    f0 = _initial_field(CASE)
    mask = _solid_mask(CASE)
    eager = _run_arm("eager", f0, CASE, mask)
    split = _run_arm("split", f0, CASE, mask, form="split")
    packed = _run_arm("packed", f0, CASE, mask, form="packed")
    tau_control = _run_arm(
        "split_tau_plus_1pct", f0, CASE, mask, form="split", tau=CASE["tau"] * 1.01
    )
    shifted_mask = torch.roll(mask, shifts=1, dims=-1)
    mask_control = _run_arm("split_mask_shifted_x", f0, CASE, shifted_mask, form="split")

    comparisons = {
        "split_vs_eager": _compare_to_eager(split, eager),
        "packed_vs_eager": _compare_to_eager(packed, eager),
    }
    eager_state = _decode_final_state(eager, "eager")
    negative_controls = {
        "tau_plus_1pct_final_state_max_rel": _relative_difference(
            _decode_final_state(tau_control, "split_tau_plus_1pct"), eager_state
        ),
        "mask_shifted_x_final_state_max_rel": _relative_difference(
            _decode_final_state(mask_control, "split_mask_shifted_x"), eager_state
        ),
    }
    negative_controls["sensitive"] = all(
        value > NEGATIVE_CONTROL_THRESHOLD for value in negative_controls.values()
    )
    comparison_values = [
        value
        for comparison in comparisons.values()
        for key, value in comparison.items()
        if key != "within_tolerance"
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "case": CASE,
        "solid_mask": _encode_mask(mask),
        "source": {
            "script_sha256": _sha256(Path(__file__)),
            "torch_version": torch.__version__,
            "dtype": CASE["dtype"],
            "device": CASE["device"],
            "threads": CASE["threads"],
        },
        "arms": {
            "eager": eager,
            "split": split,
            "packed": packed,
            "split_tau_plus_1pct": tau_control,
            "split_mask_shifted_x": mask_control,
        },
        "comparisons": comparisons,
        "negative_controls": negative_controls,
        "summary": {
            "tolerance": TOLERANCE,
            "negative_control_threshold": NEGATIVE_CONTROL_THRESHOLD,
            "max_equivalence_metric": max(comparison_values),
            "all_within_tolerance": all(
                comparison["within_tolerance"] for comparison in comparisons.values()
            ),
        },
    }


def make_verdict(results: dict[str, Any]) -> dict[str, Any]:
    passed = results["summary"]["all_within_tolerance"] and results["negative_controls"]["sensitive"]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "scope": "numerical-equivalence-only",
        "reference": "eager discrete operator; not an experimental reference",
        "tolerance": TOLERANCE,
        "checks": {
            "split_vs_eager": results["comparisons"]["split_vs_eager"]["within_tolerance"],
            "packed_vs_eager": results["comparisons"]["packed_vs_eager"]["within_tolerance"],
            "negative_controls_sensitive": results["negative_controls"]["sensitive"],
        },
        "engineering_acceptance": "pending-independent-verification",
    }


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_history(name: str, values: Any, steps: int) -> None:
    if not isinstance(values, list) or len(values) != steps:
        raise ValueError(f"{name} must contain {steps} entries")
    if not all(_finite_number(value) for value in values):
        raise ValueError(f"{name} contains a non-finite or non-numeric entry")


def _arm_tensor(arm: dict[str, Any], name: str) -> torch.Tensor:
    tensor = _decode_final_state(arm, name)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name}.final_state contains non-finite values")
    if _tensor_sha256(tensor) != arm.get("final_state_sha256"):
        raise ValueError(f"{name}.final_state_sha256 mismatch")
    return tensor


def validate_evidence(results: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """Recompute every comparison from raw states/histories and reject stale summaries."""
    if results.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported results schema")
    if verdict.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported verdict schema")
    if results.get("case") != CASE:
        raise ValueError("case specification does not match the frozen case")
    if results.get("source", {}).get("script_sha256") != _sha256(Path(__file__)):
        raise ValueError("results are not bound to the current script")
    if results.get("source", {}).get("dtype") != CASE["dtype"]:
        raise ValueError("unexpected dtype")
    if results.get("source", {}).get("device") != CASE["device"]:
        raise ValueError("unexpected device")
    if results.get("source", {}).get("threads") != CASE["threads"]:
        raise ValueError("unexpected thread count")

    expected_shape = (CASE["grid"]["nz"], CASE["grid"]["ny"], CASE["grid"]["nx"])
    mask = _decode_mask(results.get("solid_mask"), expected_shape, "solid_mask")

    arms = results.get("arms")
    expected_arms = {
        "eager",
        "split",
        "packed",
        "split_tau_plus_1pct",
        "split_mask_shifted_x",
    }
    if not isinstance(arms, dict) or set(arms) != expected_arms:
        raise ValueError("arms do not match the frozen arm set")
    tensors = {name: _arm_tensor(arms[name], name) for name in expected_arms}
    for name, arm in arms.items():
        _validate_history(f"{name}.force_x_history", arm.get("force_x_history"), CASE["steps"])
        _validate_history(f"{name}.cd_history", arm.get("cd_history"), CASE["steps"])
        _validate_history(f"{name}.energy_history", arm.get("energy_history"), CASE["steps"])
        if not _finite_number(arm.get("final_energy")):
            raise ValueError(f"{name}.final_energy is not finite")
        normalizer = _cd_normalizer(CASE)
        for force, cd in zip(arm["force_x_history"], arm["cd_history"], strict=True):
            if not math.isclose(force / normalizer, cd, rel_tol=0.0, abs_tol=1.0e-14):
                raise ValueError(f"{name}.cd_history is inconsistent with force_x_history")
        arm_mask = _decode_mask(arm.get("solid_mask"), expected_shape, f"{name}.solid_mask")
        recomputed_energy = _kinetic_energy(tensors[name], ~arm_mask)
        if not math.isclose(
            recomputed_energy, arm["final_energy"], rel_tol=0.0, abs_tol=1.0e-14
        ):
            raise ValueError(f"{name}.final_energy is inconsistent with final_state")

    recomputed = {
        "split_vs_eager": _compare_to_eager(arms["split"], arms["eager"]),
        "packed_vs_eager": _compare_to_eager(arms["packed"], arms["eager"]),
    }
    stored = results.get("comparisons")
    if not isinstance(stored, dict) or set(stored) != set(recomputed):
        raise ValueError("comparison set mismatch")
    for name, expected in recomputed.items():
        actual = stored[name]
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{name} comparison schema mismatch")
        for key, value in expected.items():
            if key == "within_tolerance":
                if actual[key] is not value:
                    raise ValueError(f"{name}.{key} is stale")
            elif not _finite_number(actual[key]) or not math.isclose(
                actual[key], value, rel_tol=0.0, abs_tol=1.0e-15
            ):
                raise ValueError(f"{name}.{key} is stale")

    eager_state = tensors["eager"]
    negative = {
        "tau_plus_1pct_final_state_max_rel": _relative_difference(
            tensors["split_tau_plus_1pct"], eager_state
        ),
        "mask_shifted_x_final_state_max_rel": _relative_difference(
            tensors["split_mask_shifted_x"], eager_state
        ),
    }
    negative["sensitive"] = all(
        value > NEGATIVE_CONTROL_THRESHOLD for value in negative.values()
    )
    stored_negative = results.get("negative_controls")
    if not isinstance(stored_negative, dict) or set(stored_negative) != set(negative):
        raise ValueError("negative-control schema mismatch")
    for key, value in negative.items():
        if key == "sensitive":
            if stored_negative[key] is not value:
                raise ValueError("negative-control sensitivity is stale")
        elif not _finite_number(stored_negative[key]) or not math.isclose(
            stored_negative[key], value, rel_tol=0.0, abs_tol=1.0e-15
        ):
            raise ValueError(f"negative control {key} is stale")

    summary = results.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("missing summary")
    if summary.get("tolerance") != TOLERANCE:
        raise ValueError("tolerance mismatch")
    if summary.get("negative_control_threshold") != NEGATIVE_CONTROL_THRESHOLD:
        raise ValueError("negative-control threshold mismatch")
    max_metric = max(
        value
        for comparison in recomputed.values()
        for key, value in comparison.items()
        if key != "within_tolerance"
    )
    if not _finite_number(summary.get("max_equivalence_metric")) or not math.isclose(
        summary["max_equivalence_metric"], max_metric, rel_tol=0.0, abs_tol=1.0e-15
    ):
        raise ValueError("summary maximum is stale")
    all_within = all(item["within_tolerance"] for item in recomputed.values())
    if summary.get("all_within_tolerance") is not all_within:
        raise ValueError("summary acceptance flag is stale")

    expected_verdict = make_verdict(results)
    if verdict != expected_verdict:
        raise ValueError("verdict is stale or inconsistent with recomputed evidence")
    return {
        "status": verdict["status"],
        "max_equivalence_metric": max_metric,
        "negative_controls_sensitive": negative["sensitive"],
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _report_markdown(results: dict[str, Any], verdict: dict[str, Any]) -> str:
    split = results["comparisons"]["split_vs_eager"]
    packed = results["comparisons"]["packed_vs_eager"]
    negative = results["negative_controls"]
    lines = [
        "# Hard-mask GEMM/eager numerical equivalence",
        "",
        "## Case",
        "",
        "FP64 D3Q19 hard sphere on an 8 x 10 x 20 grid, 20 steps, Zou-He inlet,",
        "convective outlet, and free-slip lateral walls. The initial field is a",
        "uniform equilibrium plus deterministic off-equilibrium noise.",
        "",
        "## Method",
        "",
        "The eager production step is the reference. Both split and packed GEMM",
        "collision forms use the same initial state, mask, boundary specifications,",
        "and 20-step rollout. Raw final states and per-step histories are stored in",
        "`results.json`; `--check` recomputes every comparison from those raw values.",
        "",
        "## Results",
        "",
        "| Arm | Final state max rel | C_D history max rel | Final energy rel |",
        "|---|---:|---:|---:|",
        f"| split vs eager | {split['final_state_max_rel']:.3e} | {split['cd_history_max_rel']:.3e} | {split['final_energy_rel']:.3e} |",
        f"| packed vs eager | {packed['final_state_max_rel']:.3e} | {packed['cd_history_max_rel']:.3e} | {packed['final_energy_rel']:.3e} |",
        "",
        f"Maximum equivalence metric: {results['summary']['max_equivalence_metric']:.3e}",
        f"(predeclared tolerance {TOLERANCE:.1e}).",
        "",
        "Negative controls:",
        "",
        f"- tau +1% final-state relative difference: {negative['tau_plus_1pct_final_state_max_rel']:.3e}",
        f"- mask shifted by one x cell final-state relative difference: {negative['mask_shifted_x_final_state_max_rel']:.3e}",
        "",
        "## Reference qualification and limitations",
        "",
        "The reference is the eager discrete operator, not an experiment or a",
        "grid-converged engineering solution. The startup C_D history is transient",
        "and is used only for paired numerical equivalence. This work does not",
        "establish engineering acceptance or replace independent verification.",
        "",
        f"Evidence gate status: `{verdict['status']}`; engineering acceptance:",
        f"`{verdict['engineering_acceptance']}`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "theme-siteadapt-1230-1534-49",
    )
    parser.add_argument("--check", action="store_true", help="validate existing evidence only")
    args = parser.parse_args(argv)
    results_path = args.output_dir / "results.json"
    verdict_path = args.output_dir / "verdict.json"
    if args.check:
        results = json.loads(results_path.read_text(encoding="utf-8"))
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        try:
            summary = validate_evidence(results, verdict)
        except (ValueError, KeyError, TypeError) as error:
            print(json.dumps({"status": "FAIL", "reason": str(error)}, sort_keys=True))
            return 1
        print(json.dumps({"status": "PASS", **summary}, sort_keys=True))
        return 0

    results = run_case()
    verdict = make_verdict(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "case.json", CASE)
    _write_json(results_path, results)
    _write_json(verdict_path, verdict)
    (args.output_dir / "report.md").write_text(
        _report_markdown(results, verdict), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": verdict["status"],
                "max_equivalence_metric": results["summary"]["max_equivalence_metric"],
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

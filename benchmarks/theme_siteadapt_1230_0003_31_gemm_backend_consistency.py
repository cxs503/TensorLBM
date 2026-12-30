"""Multi-step FP64 equivalence across the GEMM dispatcher backends.

This extends the original eager-versus-GEMM observable case with explicit
``torch`` and ``smallk`` backend provenance, direct small-K kernel probes, and a
strict evidence verifier.  It is a numerical-equivalence experiment, not a
physical drag validation or a performance claim.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmarks.theme_siteadapt_1229_1559_62_gemm_consistency import (  # noqa: E402
    CASE,
    THRESHOLD,
    _initial_state,
    _run_path,
    _difference,
    compare_metrics,
)
from tensorlbm import gemm_step as gemm_step_module  # noqa: E402
from tensorlbm.kernels import small_k_gemm  # noqa: E402

SCHEMA_VERSION = 1
BACKENDS = ("torch", "smallk")
FORMS = ("split", "packed")
PATHS = ("eager", *FORMS)
PROBE_SHAPES = ((4, 19), (19, 29), (19, 4), (19, 6))
CELLS = math.prod(CASE["grid_nz_ny_nx"])
METRIC_DEFINITIONS = {
    "cd": "signed Fx / (0.5*rho0*U^2*pi*radius^2), lattice units",
    "kinetic_energy": "0.5*sum(fluid_weight*rho*|u|^2), lattice units",
    "final_state": "max elementwise relative difference of final populations",
}
ENV_VAR = "TENSORLBM_GEMM_MM"
DEFAULT_OUT = ROOT / "docs" / "theme_siteadapt_1230_0003_31" / "results.json"
SOURCE_FILES = (
    "benchmarks/theme_siteadapt_1230_0003_31_gemm_backend_consistency.py",
    "benchmarks/theme_siteadapt_1229_1559_62_gemm_consistency.py",
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/kernels/small_k_gemm.py",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """Raised when an evidence bundle violates the frozen contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _is_real_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _ensure_finite_json(value: object, path: str = "$") -> None:
    if isinstance(value, float):
        _require(math.isfinite(value), f"{path} must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite_json(item, f"{path}[{index}]")


def _source_hashes() -> dict[str, str]:
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in SOURCE_FILES
    }


@contextlib.contextmanager
def _backend_env(backend: str):
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = backend
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous


@contextlib.contextmanager
def _count_smallk_calls():
    """Count real kernel returns without replacing the kernel implementation."""
    original = small_k_gemm.small_k_mm
    stats = {"attempted": 0, "kernel_returned": 0, "fallback": 0}

    def counted(a, x):
        stats["attempted"] += 1
        out = original(a, x)
        if out is None:
            stats["fallback"] += 1
        else:
            stats["kernel_returned"] += 1
        return out

    small_k_gemm.small_k_mm = counted
    try:
        yield stats
    finally:
        small_k_gemm.small_k_mm = original


def _relative_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    delta = (candidate - reference).abs()
    relative = delta / reference.abs().clamp_min(1.0e-300)
    return {"max_abs": float(delta.max()), "max_rel": float(relative.max())}


def _smallk_probe() -> dict:
    """Require the optional kernel itself, not a silent dispatcher fallback."""
    info = small_k_gemm.build_info()
    _require(info.get("available") is True, "small-K kernel is unavailable")
    generator = torch.Generator().manual_seed(3100)
    calls = []
    for rows, inner in PROBE_SHAPES:
        cells = CELLS
        a = torch.randn((rows, inner), generator=generator, dtype=torch.float64)
        x = torch.randn((inner, cells), generator=generator, dtype=torch.float64)
        got = small_k_gemm.small_k_mm(a, x)
        _require(got is not None, f"small-K kernel declined supported shape {(rows, inner, cells)}")
        metrics = _relative_metrics(torch.mm(a, x), got)
        _require(metrics["max_rel"] <= THRESHOLD, f"small-K probe failed for {(rows, inner, cells)}")
        calls.append(
            {
                "shape": [rows, inner, cells],
                "returned_tensor": True,
                "max_abs": metrics["max_abs"],
                "max_rel": metrics["max_rel"],
            }
        )
    return {"available": True, "calls": calls}


def _serialize_path(row: dict) -> dict:
    return {
        "cd": row["cd"],
        "kinetic_energy": row["kinetic_energy"],
        "final_state_sha256": row["final_state_sha256"],
    }


def _run_backend(
    backend: str,
    f0: torch.Tensor,
    geometry,
    fluid_weight: torch.Tensor,
    *,
    threads: int,
) -> tuple[dict, dict]:
    with _backend_env(backend):
        resolved = gemm_step_module._mm_backend()
        _require(
            resolved is gemm_step_module._MM_BACKENDS[backend],
            f"dispatcher did not resolve requested backend {backend!r}",
        )
        with _count_smallk_calls() as dispatch:
            raw = {
                form: _run_path(f0, geometry, fluid_weight, CASE, form)
                for form in PATHS
            }
    comparisons = {
        form: compare_metrics(raw["eager"], raw[form], threshold=THRESHOLD)
        for form in FORMS
    }
    evidence = {
        "requested_backend": backend,
        "resolved_backend": backend,
        "smallk_dispatch": dispatch,
        "paths": {form: _serialize_path(raw[form]) for form in PATHS},
        "comparisons_vs_eager": comparisons,
    }
    return evidence, raw


def run_case(*, threads: int = 1) -> dict:
    """Run both dispatcher backends and return a JSON-serializable evidence bundle."""
    _require(
        isinstance(threads, int) and not isinstance(threads, bool) and threads > 0,
        "threads must be a positive integer",
    )
    torch.set_num_threads(threads)
    probe = _smallk_probe()
    f0, geometry, fluid_weight = _initial_state(CASE)
    backend_evidence = {}
    raw_by_backend = {}
    for backend in BACKENDS:
        evidence, raw = _run_backend(
            backend, f0, geometry, fluid_weight, threads=threads
        )
        backend_evidence[backend] = evidence
        raw_by_backend[backend] = raw
    cross = {
        form: compare_metrics(
            raw_by_backend["torch"][form],
            raw_by_backend["smallk"][form],
            threshold=THRESHOLD,
        )
        for form in FORMS
    }
    result = {
        "schema_version": SCHEMA_VERSION,
        "case": copy.deepcopy(CASE),
        "threads": threads,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "threshold_max_rel": THRESHOLD,
        "metric_definitions": METRIC_DEFINITIONS,
        "backend_contract": {
            "environment_variable": ENV_VAR,
            "backends": list(BACKENDS),
        },
        "smallk_probe": probe,
        "source_sha256": _source_hashes(),
        "physical_validation": False,
        "backends": backend_evidence,
        "comparisons_cross_backend": cross,
        "all_pass": (
            all(
                row["comparisons_vs_eager"][form]["pass"]
                for row in backend_evidence.values()
                for form in FORMS
            )
            and all(row["pass"] for row in cross.values())
        ),
    }
    verify_evidence(result)
    return result


def _validate_history(
    values: object,
    *,
    steps: int,
    name: str,
    positive: bool = False,
    nonzero: bool = False,
) -> None:
    _require(isinstance(values, list), f"{name} must be a list")
    _require(len(values) == steps, f"{name} must contain {steps} samples")
    for index, value in enumerate(values):
        _require(_is_real_number(value), f"{name}[{index}] must be a finite real number")
        if positive:
            _require(float(value) > 0.0, f"{name}[{index}] must be positive")
        if nonzero:
            _require(float(value) != 0.0, f"{name}[{index}] must be nonzero")


def _validate_metric(metric: object, *, threshold: float, name: str) -> None:
    _require(isinstance(metric, dict), f"{name} must be an object")
    for key in ("max_abs", "max_rel"):
        _require(key in metric, f"{name}.{key} is required")
        _require(
            _is_real_number(metric[key]) and float(metric[key]) >= 0.0,
            f"{name}.{key} must be a finite nonnegative real number",
        )
    _require(float(metric["max_rel"]) <= threshold, f"{name}.max_rel exceeds threshold")


def _validate_comparison(row: object, *, threshold: float, steps: int, name: str) -> None:
    _require(isinstance(row, dict), f"{name} must be an object")
    _require(
        set(row) == {"cd", "kinetic_energy", "final_state", "checks", "pass"},
        f"{name} has invalid keys",
    )
    for metric_name in ("cd", "kinetic_energy", "final_state"):
        _require(metric_name in row, f"{name}.{metric_name} is required")
        expected_keys = {"max_abs", "max_rel"}
        if metric_name in ("cd", "kinetic_energy"):
            expected_keys.add("argmax_rel_step_1based")
        _require(
            isinstance(row[metric_name], dict) and set(row[metric_name]) == expected_keys,
            f"{name}.{metric_name} has invalid keys",
        )
        _validate_metric(row[metric_name], threshold=threshold, name=f"{name}.{metric_name}")
    for metric_name in ("cd", "kinetic_energy"):
        argmax = row[metric_name].get("argmax_rel_step_1based")
        _require(
            isinstance(argmax, int)
            and not isinstance(argmax, bool)
            and 1 <= argmax <= steps,
            f"{name}.{metric_name}.argmax_rel_step_1based is invalid",
        )
    checks = row.get("checks")
    _require(isinstance(checks, dict), f"{name}.checks must be an object")
    _require(
        set(checks) == {"cd", "kinetic_energy", "final_state"},
        f"{name}.checks has invalid keys",
    )
    _require(all(value is True for value in checks.values()), f"{name}.checks must all be true")
    _require(row.get("pass") is True, f"{name}.pass must be true")


def _validate_paths(paths: object, *, steps: int, name: str) -> None:
    _require(isinstance(paths, dict), f"{name} must be an object")
    _require(set(paths) == set(PATHS), f"{name} must contain exactly {list(PATHS)}")
    for form in PATHS:
        row = paths[form]
        _require(isinstance(row, dict), f"{name}.{form} must be an object")
        _require(
            set(row) == {"cd", "kinetic_energy", "final_state_sha256"},
            f"{name}.{form} has invalid keys",
        )
        _validate_history(
            row.get("cd"), steps=steps, name=f"{name}.{form}.cd", nonzero=True
        )
        _validate_history(
            row.get("kinetic_energy"),
            steps=steps,
            name=f"{name}.{form}.kinetic_energy",
            positive=True,
        )
        digest = row.get("final_state_sha256")
        _require(
            isinstance(digest, str) and _SHA256_RE.fullmatch(digest) is not None,
            f"{name}.{form}.final_state_sha256 is invalid",
        )


def _validate_reported_history_metric(
    reported: dict,
    reference: dict,
    candidate: dict,
    metric: str,
    *,
    name: str,
) -> None:
    """Recompute a history metric instead of trusting the reported summary."""
    expected = _difference(reference[metric], candidate[metric])
    for key in ("max_abs", "max_rel", "argmax_rel_step_1based"):
        _require(
            reported[metric].get(key) == expected[key],
            f"{name}.{metric}.{key} does not match the archived histories",
        )


def _validate_final_state_consistency(
    reference: dict, candidate: dict, comparison: dict, *, name: str
) -> None:
    """Check the hash/metric invariants that are possible without raw populations."""
    same_hash = reference["final_state_sha256"] == candidate["final_state_sha256"]
    metric = comparison["final_state"]
    if same_hash:
        _require(
            metric["max_abs"] == 0.0 and metric["max_rel"] == 0.0,
            f"{name}.final_state must be zero when hashes match",
        )
    else:
        _require(
            metric["max_abs"] > 0.0,
            f"{name}.final_state must be nonzero when hashes differ",
        )


def verify_evidence(data: object, *, expected_sources: dict[str, str] | None = None) -> dict:
    """Validate the complete evidence contract or raise :class:`EvidenceError`."""
    _require(isinstance(data, dict), "evidence root must be an object")
    _ensure_finite_json(data)
    _require(
        isinstance(data.get("schema_version"), int)
        and not isinstance(data.get("schema_version"), bool)
        and data.get("schema_version") == SCHEMA_VERSION,
        "schema_version is unsupported",
    )
    _require(data.get("case") == CASE, "case does not match the frozen FP64 case")
    case = data["case"]
    steps = case["steps"]
    _require(
        isinstance(data.get("threads"), int)
        and not isinstance(data.get("threads"), bool)
        and data["threads"] > 0,
        "threads must be a positive integer",
    )
    threshold = data.get("threshold_max_rel")
    _require(
        _is_real_number(threshold) and float(threshold) == THRESHOLD,
        "threshold_max_rel does not match the frozen threshold",
    )
    _require(data.get("physical_validation") is False, "physical_validation must be false")
    for key in ("torch_version", "python_version"):
        _require(
            isinstance(data.get(key), str) and bool(data[key].strip()),
            f"{key} must be a nonempty string",
        )
    definitions = data.get("metric_definitions")
    _require(isinstance(definitions, dict), "metric_definitions must be an object")
    _require(definitions == METRIC_DEFINITIONS, "metric_definitions do not match the frozen contract")
    contract = data.get("backend_contract")
    _require(
        isinstance(contract, dict)
        and set(contract) == {"environment_variable", "backends"}
        and contract.get("environment_variable") == ENV_VAR
        and contract.get("backends") == list(BACKENDS),
        "backend_contract is invalid",
    )

    sources = data.get("source_sha256")
    expected = _source_hashes() if expected_sources is None else expected_sources
    _require(isinstance(sources, dict), "source_sha256 must be an object")
    _require(set(sources) == set(expected), "source_sha256 keys do not match the contract")
    for relative, digest in expected.items():
        _require(
            sources.get(relative) == digest,
            f"source hash mismatch for {relative}",
        )

    probe = data.get("smallk_probe")
    _require(isinstance(probe, dict) and probe.get("available") is True, "smallk_probe is unavailable")
    _require(set(probe) == {"available", "calls"}, "smallk_probe has invalid keys")
    calls = probe.get("calls")
    _require(isinstance(calls, list) and len(calls) == 4, "smallk_probe must contain four calls")
    expected_shapes = [[rows, inner, CELLS] for rows, inner in PROBE_SHAPES]
    for index, call in enumerate(calls):
        _require(isinstance(call, dict), f"smallk_probe.calls[{index}] must be an object")
        _require(
            set(call) == {"shape", "returned_tensor", "max_abs", "max_rel"},
            f"smallk_probe.calls[{index}] has invalid keys",
        )
        shape = call.get("shape")
        _require(
            shape == expected_shapes[index],
            f"smallk_probe.calls[{index}].shape does not match the frozen probe",
        )
        _require(call.get("returned_tensor") is True, f"smallk_probe.calls[{index}] fell back")
        _validate_metric(
            {key: call.get(key) for key in ("max_abs", "max_rel")},
            threshold=THRESHOLD,
            name=f"smallk_probe.calls[{index}]",
        )

    backends = data.get("backends")
    _require(isinstance(backends, dict), "backends must be an object")
    _require(set(backends) == set(BACKENDS), "backends must contain exactly torch and smallk")
    for backend in BACKENDS:
        row = backends[backend]
        _require(isinstance(row, dict), f"backends.{backend} must be an object")
        _require(
            set(row)
            == {"requested_backend", "resolved_backend", "smallk_dispatch", "paths", "comparisons_vs_eager"},
            f"backends.{backend} has invalid keys",
        )
        _require(row.get("requested_backend") == backend, f"backends.{backend} request mismatch")
        _require(row.get("resolved_backend") == backend, f"backends.{backend} resolution mismatch")
        dispatch = row.get("smallk_dispatch")
        _require(isinstance(dispatch, dict), f"backends.{backend}.smallk_dispatch is invalid")
        _require(
            set(dispatch) == {"attempted", "kernel_returned", "fallback"}
            and all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
                for value in dispatch.values()
            ),
            f"backends.{backend}.smallk_dispatch counters are invalid",
        )
        _require(
            dispatch["kernel_returned"] + dispatch["fallback"] == dispatch["attempted"],
            f"backends.{backend}.smallk_dispatch counters are inconsistent",
        )
        if backend == "torch":
            _require(dispatch["attempted"] == 0, "torch backend unexpectedly called small-K")
        else:
            _require(dispatch["attempted"] > 0, "smallk backend never attempted the kernel")
            _require(dispatch["fallback"] == 0, "smallk backend silently fell back")
        _validate_paths(row.get("paths"), steps=steps, name=f"backends.{backend}.paths")
        comparisons = row.get("comparisons_vs_eager")
        _require(isinstance(comparisons, dict), f"backends.{backend}.comparisons_vs_eager is invalid")
        _require(set(comparisons) == set(FORMS), f"backends.{backend} comparisons are incomplete")
        for form in FORMS:
            _validate_comparison(
                comparisons[form],
                threshold=THRESHOLD,
                steps=steps,
                name=f"backends.{backend}.comparisons_vs_eager.{form}",
            )
            for metric in ("cd", "kinetic_energy"):
                _validate_reported_history_metric(
                    comparisons[form],
                    row["paths"]["eager"],
                    row["paths"][form],
                    metric,
                    name=f"backends.{backend}.comparisons_vs_eager.{form}",
                )
            _validate_final_state_consistency(
                row["paths"]["eager"],
                row["paths"][form],
                comparisons[form],
                name=f"backends.{backend}.comparisons_vs_eager.{form}",
            )

    cross = data.get("comparisons_cross_backend")
    _require(isinstance(cross, dict), "comparisons_cross_backend must be an object")
    _require(set(cross) == set(FORMS), "cross-backend comparisons are incomplete")
    for form in FORMS:
        _validate_comparison(
            cross[form], threshold=THRESHOLD, steps=steps, name=f"cross_backend.{form}"
        )
        for metric in ("cd", "kinetic_energy"):
            _validate_reported_history_metric(
                cross[form],
                backends["torch"]["paths"][form],
                backends["smallk"]["paths"][form],
                metric,
                name=f"cross_backend.{form}",
            )
        _validate_final_state_consistency(
            backends["torch"]["paths"][form],
            backends["smallk"]["paths"][form],
            cross[form],
            name=f"cross_backend.{form}",
        )
    _require(data.get("all_pass") is True, "all_pass must be true")

    max_vs_eager = max(
        float(backends[backend]["comparisons_vs_eager"][form][metric]["max_rel"])
        for backend in BACKENDS
        for form in FORMS
        for metric in ("cd", "kinetic_energy", "final_state")
    )
    max_cross = max(
        float(cross[form][metric]["max_rel"])
        for form in FORMS
        for metric in ("cd", "kinetic_energy", "final_state")
    )
    return {
        "check": "PASS",
        "schema_version": SCHEMA_VERSION,
        "backend_form_pairs": len(BACKENDS) * len(FORMS),
        "cross_backend_pairs": len(FORMS),
        "max_rel_vs_eager": max_vs_eager,
        "max_rel_cross_backend": max_cross,
        "smallk_probe_calls": len(calls),
        "source_files": len(expected),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write a newly generated evidence bundle")
    parser.add_argument(
        "--check",
        nargs="?",
        const=DEFAULT_OUT,
        type=Path,
        metavar="PATH",
        help="verify an existing bundle (default: docs/theme_siteadapt_1230_0003_31/results.json)",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            data = json.loads(args.check.read_text(encoding="utf-8"))
            summary = verify_evidence(data)
        except (OSError, json.JSONDecodeError, EvidenceError) as exc:
            print(json.dumps({"check": "FAIL", "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.out is None:
        parser.error("--out is required unless --check is used")
    try:
        result = run_case(threads=args.threads)
    except (EvidenceError, RuntimeError) as exc:
        print(json.dumps({"check": "FAIL", "error": str(exc)}, ensure_ascii=False))
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = verify_evidence(result)
    summary["out"] = str(args.out)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

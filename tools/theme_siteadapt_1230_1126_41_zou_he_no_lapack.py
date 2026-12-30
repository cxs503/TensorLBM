"""Reproduce and verify the no-LAPACK Zou/He face-projector runtime path.

The script has three modes::

    python tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --phase before --output before.json
    python tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --phase after  --output after.json
    python tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --check after.json

``before`` records the expected runtime failure when LAPACK entry points are
unavailable. ``after`` requires numerical equivalence with the normal LAPACK
path. ``--check`` validates the saved evidence and its source binding.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from tensorlbm.boundary import zou_he_3d as zh
from tensorlbm.boundary import zou_he_27 as zh27
from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.d3q27 import C as C27
from tensorlbm.d3q27 import equilibrium27, macroscopic27

TASK_KEY = "theme-siteadapt-1230-1126-41"
SCHEMA = "theme-siteadapt-zou-he-no-lapack/1"
SOURCE = Path(__file__).resolve().parents[1] / "src" / "tensorlbm" / "boundary" / "zou_he_3d.py"
PROJECTOR_ATOL = 1.0e-15
OUTPUT_ATOL = 1.0e-15
MOMENT_ATOL = 1.0e-12


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _field(lattice: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(41 if lattice == "d3q19" else 73)
    shape = (2, 5, 7)
    rho = 1.0 + 0.02 * torch.rand(shape, generator=generator, dtype=torch.float64)
    ux = 0.02 * torch.rand(shape, generator=generator, dtype=torch.float64)
    uy = -0.01 * torch.rand(shape, generator=generator, dtype=torch.float64)
    uz = 0.005 * torch.rand(shape, generator=generator, dtype=torch.float64)
    if lattice == "d3q19":
        equilibrium = equilibrium3d
        q = 19
    else:
        equilibrium = equilibrium27
        q = 27
    noise = 1.0e-3 * torch.rand((q,) + shape, generator=generator, dtype=torch.float64)
    field = equilibrium(rho, ux, uy, uz) + noise
    assert bool((field > 0.0).all())
    return field


def _projector_reference(lattice_c: torch.Tensor, s: int) -> np.ndarray:
    c = lattice_c.to(torch.int64).cpu().numpy()
    free = [k for k in range(c.shape[0]) if int(c[k, 0]) == s and not (c[k, 1] == 0 and c[k, 2] == 0)]
    a = np.stack(
        [
            np.ones(len(free), dtype=np.float64),
            np.array([c[k, 1] for k in free], dtype=np.float64),
            np.array([c[k, 2] for k in free], dtype=np.float64),
        ]
    )
    return a.T @ np.linalg.inv(a @ a.T)


@contextlib.contextmanager
def _without_lapack() -> Iterable[dict[str, int]]:
    calls = {"torch_inv": 0, "numpy_inv": 0, "numpy_det": 0}

    def unavailable(name: str):
        def fail(*args: object, **kwargs: object) -> None:
            calls[name] += 1
            raise RuntimeError(f"{name} unavailable")

        return fail

    old_torch_inv = torch.linalg.inv
    old_numpy_inv = np.linalg.inv
    old_numpy_det = np.linalg.det
    torch.linalg.inv = unavailable("torch_inv")
    np.linalg.inv = unavailable("numpy_inv")
    np.linalg.det = unavailable("numpy_det")
    try:
        yield calls
    finally:
        torch.linalg.inv = old_torch_inv
        np.linalg.inv = old_numpy_inv
        np.linalg.det = old_numpy_det


def _spec_cases() -> list[dict[str, object]]:
    return [
        {"lattice": "d3q19", "face": "west", "c": C19, "s": +1},
        {"lattice": "d3q19", "face": "east", "c": C19, "s": -1},
        {"lattice": "d3q27", "face": "west", "c": C27, "s": +1},
        {"lattice": "d3q27", "face": "east", "c": C27, "s": -1},
    ]


def _public_calls() -> list[dict[str, object]]:
    return [
        {"lattice": "d3q19", "name": "inlet_velocity", "fn": zh.zou_he_inlet_velocity_3d, "kwargs": {"u_in": 0.02, "uy_in": 0.01, "uz_in": -0.005}},
        {"lattice": "d3q19", "name": "inlet_pressure", "fn": zh.zou_he_inlet_pressure_3d, "kwargs": {"rho_in": 1.006, "uy_in": 0.01, "uz_in": -0.005}},
        {"lattice": "d3q19", "name": "outlet_pressure", "fn": zh.zou_he_outlet_pressure_3d, "kwargs": {"rho_out": 0.994, "uy_out": 0.01, "uz_out": -0.005}},
        {"lattice": "d3q19", "name": "outlet_velocity", "fn": zh.zou_he_outlet_velocity_3d, "kwargs": {"u_out": -0.02, "uy_out": 0.01, "uz_out": -0.005}},
        {"lattice": "d3q27", "name": "inlet_velocity", "fn": zh27.zou_he_inlet_velocity_27, "kwargs": {"u_in": 0.02, "uy_in": 0.01, "uz_in": -0.005}},
        {"lattice": "d3q27", "name": "inlet_pressure", "fn": zh27.zou_he_inlet_pressure_27, "kwargs": {"rho_in": 1.006, "uy_in": 0.01, "uz_in": -0.005}},
        {"lattice": "d3q27", "name": "outlet_pressure", "fn": zh27.zou_he_outlet_pressure_27, "kwargs": {"rho_out": 0.994, "uy_out": 0.01, "uz_out": -0.005}},
        {"lattice": "d3q27", "name": "outlet_velocity", "fn": zh27.zou_he_outlet_velocity_27, "kwargs": {"u_out": -0.02, "uy_out": 0.01, "uz_out": -0.005}},
    ]


def _moments(lattice: str, field: torch.Tensor) -> torch.Tensor:
    values = macroscopic3d(field) if lattice == "d3q19" else macroscopic27(field)
    return torch.stack(values)


def run(phase: str) -> dict[str, object]:
    specs: list[dict[str, object]] = []
    for case in _spec_cases():
        lattice = str(case["lattice"])
        face = str(case["face"])
        c = case["c"]
        assert isinstance(c, torch.Tensor)
        s = int(case["s"])
        reference = _projector_reference(c, s)
        zh._SPECS.clear()
        row: dict[str, object] = {
            "lattice": lattice,
            "face": face,
            "reference_finite": bool(np.isfinite(reference).all()),
        }
        try:
            with _without_lapack() as calls:
                spec = zh.west_spec(c) if face == "west" else zh.east_spec(c)
            actual = spec.projector.detach().cpu().numpy()
            row.update(
                {
                    "exception": None,
                    "finite": bool(np.isfinite(actual).all()),
                    "projector_max_abs": float(np.max(np.abs(actual - reference))),
                    "lapack_calls": calls,
                }
            )
        except Exception as exc:  # evidence records the real failure type
            row.update(
                {
                    "exception": type(exc).__name__,
                    "message": str(exc),
                    "finite": False,
                    "projector_max_abs": None,
                }
            )
        specs.append(row)

    calls_out: list[dict[str, object]] = []
    fields = {lattice: _field(lattice) for lattice in ("d3q19", "d3q27")}
    for case in _public_calls():
        lattice = str(case["lattice"])
        name = str(case["name"])
        fn = case["fn"]
        kwargs = case["kwargs"]
        assert callable(fn) and isinstance(kwargs, dict)
        field = fields[lattice]
        zh._SPECS.clear()
        reference = fn(field, **kwargs)
        reference_moments = _moments(lattice, reference)
        zh._SPECS.clear()
        row = {"lattice": lattice, "name": name}
        try:
            with _without_lapack():
                actual = fn(field, **kwargs)
            actual_moments = _moments(lattice, actual)
            row.update(
                {
                    "exception": None,
                    "finite": bool(torch.isfinite(actual).all()),
                    "output_max_abs": float((actual - reference).abs().max()),
                    "moment_max_abs": float((actual_moments - reference_moments).abs().max()),
                }
            )
        except Exception as exc:
            row.update(
                {
                    "exception": type(exc).__name__,
                    "message": str(exc),
                    "finite": False,
                    "output_max_abs": None,
                    "moment_max_abs": None,
                }
            )
        calls_out.append(row)

    if phase == "before":
        passed = all(row["exception"] == "RuntimeError" for row in specs)
    else:
        passed = all(
            row["exception"] is None
            and row["finite"] is True
            and float(row["projector_max_abs"]) <= PROJECTOR_ATOL
            for row in specs
        ) and all(
            row["exception"] is None
            and row["finite"] is True
            and float(row["output_max_abs"]) <= OUTPUT_ATOL
            and float(row["moment_max_abs"]) <= MOMENT_ATOL
            for row in calls_out
        )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "phase": phase,
        "source_sha256": _sha256(SOURCE),
        "thresholds": {
            "projector_max_abs": PROJECTOR_ATOL,
            "output_max_abs": OUTPUT_ATOL,
            "moment_max_abs": MOMENT_ATOL,
        },
        "specs": specs,
        "calls": calls_out,
        "summary": {
            "spec_count": len(specs),
            "spec_runtime_failures": sum(row["exception"] is not None for row in specs),
            "call_count": len(calls_out),
            "call_runtime_failures": sum(row["exception"] is not None for row in calls_out),
            "passed": passed,
        },
    }


def check(path: Path) -> bool:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    assert evidence["schema"] == SCHEMA
    assert evidence["task_key"] == TASK_KEY
    assert evidence["phase"] == "after"
    assert evidence["source_sha256"] == _sha256(SOURCE)
    assert evidence["summary"]["spec_count"] == 4
    assert evidence["summary"]["call_count"] == 8
    assert evidence["summary"]["spec_runtime_failures"] == 0
    assert evidence["summary"]["call_runtime_failures"] == 0
    assert evidence["summary"]["passed"] is True
    for row in evidence["specs"]:
        assert row["exception"] is None and row["finite"] is True
        assert row["projector_max_abs"] <= PROJECTOR_ATOL
    for row in evidence["calls"]:
        assert row["exception"] is None and row["finite"] is True
        assert row["output_max_abs"] <= OUTPUT_ATOL
        assert row["moment_max_abs"] <= MOMENT_ATOL
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), default="after")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        ok = check(args.check)
        print(json.dumps({"check": "PASS" if ok else "FAIL"}))
        return 0 if ok else 1
    evidence = run(args.phase)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0 if evidence["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Executable contract probe for SUBOFF AD geometry multipliers.

The invalid-case inventory is deliberately predeclared.  A valid FP64 micro-case
is hashed so the validation fix can be checked for bitwise forward neutrality,
and a tensor-valued hull-length multiplier is differentiated through the full
bare-hull drag chain and compared with a central finite difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_fast_cpu import SuboffGrid

TASK_KEY = "theme-adapp-1230-1750-32"
SCHEMA = "suboff-ad-geometry-multiplier-contract-v1"
GRADIENT_RTOL = 1.0e-6


def _invalid_cases() -> list[tuple[str, dict[str, Any]]]:
    cases: list[tuple[str, dict[str, Any]]] = []
    invalid_values = (
        ("zero", 0.0),
        ("negative", -1.0),
        ("nan", float("nan")),
        ("pos_inf", float("inf")),
        ("neg_inf", float("-inf")),
        ("bool", True),
    )
    for name in DIFF_PARAM_NAMES:
        for suffix, value in invalid_values:
            cases.append((f"{name}_{suffix}", {name: value}))
    cases.extend(
        [
            ("l_over_d_complex", {"l_over_d_mult": 1.0 + 0.0j}),
            ("l_over_d_string", {"l_over_d_mult": "1.0"}),
            ("l_over_d_none", {"l_over_d_mult": None}),
            ("l_over_d_vector", {"l_over_d_mult": torch.tensor([1.0], dtype=torch.float64)}),
            (
                "l_over_d_matrix",
                {"l_over_d_mult": torch.tensor([[1.0]], dtype=torch.float64)},
            ),
            ("unknown_key", {"l_over_d_mul": 1.05}),
            (
                "collapsed_segment_layout",
                {"l_over_d_mult": 0.7, "nose_len_mult": 2.6, "stern_len_mult": 2.6},
            ),
            ("sail_off_deck", {"sail_x_mult": 3.0}),
        ]
    )
    return cases


INVALID_CASES = _invalid_cases()


def _describe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "requires_grad": bool(value.requires_grad),
        }
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return repr(value)


def _config(mults: dict[str, Any]) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=4.0,
        n_steps=2,
        re=100.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        device="cpu",
        dtype="float64",
        mults=mults,
        checkpoint=False,
    )


def _loss_at(value: float | torch.Tensor) -> tuple[torch.Tensor, Any]:
    cfg = _config({"l_over_d_mult": value})
    geom = SuboffAdGeometry(
        cfg.grid,
        cfg.mults,
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=torch.float64,
    )
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=2)
    return suboff_drag_loss(run, cfg), run


def _valid_float_case() -> dict[str, Any]:
    mults = {"r_over_l": 0.06, "l_over_d_mult": 1.05, "nose_len_mult": 1.1}
    cfg = _config(mults)
    geom = SuboffAdGeometry(
        cfg.grid,
        cfg.mults,
        epsilon=cfg.epsilon,
        device="cpu",
        dtype=torch.float64,
    )
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=2)
        loss = suboff_drag_loss(run, cfg)
    digest = hashlib.sha256()
    for tensor in (run.weight, run.f, *run.probes):
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return {
        "L": cfg.L,
        "grid": [cfg.grid.nx, cfg.grid.ny, cfg.grid.nz],
        "steps": 2,
        "dtype": cfg.dtype,
        "mults": mults,
        "loss": float(loss.detach()),
        "state_probe_sha256": digest.hexdigest(),
        "all_finite": bool(
            torch.isfinite(run.weight).all()
            and torch.isfinite(run.f).all()
            and all(torch.isfinite(probe).all() for probe in run.probes)
        ),
    }


def _tensor_gradient_case() -> dict[str, Any]:
    parameter = torch.tensor(1.05, dtype=torch.float64, requires_grad=True)
    loss, _ = _loss_at(parameter)
    loss.backward()
    ad = float(parameter.grad.detach())
    step = 1.0e-5
    with torch.no_grad():
        plus = float(_loss_at(1.05 + step)[0])
        minus = float(_loss_at(1.05 - step)[0])
    fd = (plus - minus) / (2.0 * step)
    relative = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-300)
    return {
        "parameter": "l_over_d_mult",
        "value": 1.05,
        "fd_step": step,
        "loss": float(loss.detach()),
        "loss_plus": plus,
        "loss_minus": minus,
        "g_ad": ad,
        "g_fd": fd,
        "relative_error": relative,
        "tolerance": GRADIENT_RTOL,
        "finite": bool(math.isfinite(ad) and math.isfinite(fd) and math.isfinite(relative)),
        "nonzero_reference": bool(abs(fd) > 1.0e-14),
        "passed": bool(math.isfinite(relative) and relative <= GRADIENT_RTOL),
    }


def _attempt(label: str, mults: dict[str, Any], constructor: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": label,
        "constructor": constructor,
        "mults": {name: _describe(value) for name, value in mults.items()},
    }
    try:
        if constructor == "config":
            _config(mults)
        else:
            SuboffAdGeometry(
                SuboffGrid.big(4.0),
                mults,
                epsilon=0.5,
                device="cpu",
                dtype=torch.float64,
            )
    except Exception as exc:  # record the observed contract, including delayed crashes
        record.update(
            {
                "accepted": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
    else:
        record.update({"accepted": True, "error_type": None, "error": None})
    return record


def run_probe() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for name, mults in INVALID_CASES:
        records.append(_attempt(name, mults, "config"))
        records.append(_attempt(name, mults, "geometry"))
    config_records = [row for row in records if row["constructor"] == "config"]
    geometry_records = [row for row in records if row["constructor"] == "geometry"]
    valid_float = _valid_float_case()
    gradient = _tensor_gradient_case()
    summary = {
        "invalid_case_count": len(INVALID_CASES),
        "config_accepted": sum(row["accepted"] for row in config_records),
        "geometry_accepted": sum(row["accepted"] for row in geometry_records),
        "config_value_error_rejected": sum(
            row["error_type"] == "ValueError" for row in config_records
        ),
        "geometry_value_error_rejected": sum(
            row["error_type"] == "ValueError" for row in geometry_records
        ),
        "valid_float_finite": valid_float["all_finite"],
        "gradient_passed": gradient["passed"],
    }
    summary["passed"] = bool(
        summary["invalid_case_count"] >= 24
        and summary["config_accepted"] == 0
        and summary["geometry_accepted"] == 0
        and summary["config_value_error_rejected"] == summary["invalid_case_count"]
        and summary["geometry_value_error_rejected"] == summary["invalid_case_count"]
        and summary["valid_float_finite"]
        and summary["gradient_passed"]
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "invalid_cases": records,
        "summary": summary,
        "valid_float": valid_float,
        "tensor_l_over_d_gradient": gradient,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run_probe()
    baseline_match: bool | None = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline_match = result["valid_float"] == baseline["valid_float"]
        result["baseline_match"] = baseline_match
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    if baseline_match is not None:
        print(f"baseline_match={baseline_match}")
    if args.check:
        return 0 if result["summary"]["passed"] and baseline_match is not False else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

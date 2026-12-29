#!/usr/bin/env python3
"""theme_siteadapt_1229_2020_69: independent audit of the merged T07 evidence.

The audit recomputes the published single-step and 200-step summaries from the
committed collision primitives, records per-step raw histories, and separates
evidence validity from the truth of the prose claims.  It also runs a
predeclared mutation catalogue against the evidence contract.

Usage:
  PYTHONPATH=src python3 tools/theme_siteadapt_1229_2020_69_t07_evidence_audit.py \
      --evidence docs/evidence/theme_siteadapt_1229_1538_44/evidence.json \
      --out docs/evidence/theme_siteadapt_1229_2020_69/audit.json \
      --markdown docs/evidence/theme_siteadapt_1229_2020_69/audit.md
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any, Callable

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_collision import (
    _matmul,
    _matrices,
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
    restore_collision_moments,
)
from tensorlbm.solver3d import stream3d_gather

TASK_KEY = "theme-siteadapt-1229-2020-69"
REVIEWED_COMMIT = "a50f98f8fb640603af48295af4a42fc5bc682f8a"
REVIEWED_EVIDENCE = "docs/evidence/theme_siteadapt_1229_1538_44/evidence.json"
RECOMPUTE_COMMAND = "PYTHONPATH=src python3 tools/theme_siteadapt_1229_2020_69_t07_evidence_audit.py --evidence docs/evidence/theme_siteadapt_1229_1538_44/evidence.json --out docs/evidence/theme_siteadapt_1229_2020_69/audit.json --markdown docs/evidence/theme_siteadapt_1229_2020_69/audit.md"
SCHEMA = "tensorlbm.t07-evidence-audit.v1"
RECOMPUTE_REL_TOL = 1e-12
RECOMPUTE_ABS_TOL = 1e-15
ENERGY_MONOTONIC_TOL = 1e-12
MOMENTUM_ABS_BOUND = 1e-6

EXPECTED_TOP_KEYS = {
    "task_key",
    "theme",
    "topic",
    "torch_version",
    "single_step",
    "long_term",
    "predeclared_bounds",
}
EXPECTED_BOUNDS = {
    "single_step_max_rel_err": 1e-2,
    "conservative_mass_drift": 1e-6,
    "conservative_err_vs_ref": 1e-2,
    "plain_mass_drift_exceeds_accuracy": 1e-2,
}
SUMMARY_KEYS = {
    "mass_drift",
    "momentum_drift_abs",
    "momentum_drift_rel",
    "finite",
    "energy_bounded",
    "energy_decayed",
    "e0",
    "e_last",
}
LONG_TERM_CONFIG = {
    "lattice": "D3Q19",
    "shape": [8, 8, 8],
    "tau": 0.8,
    "u0": 0.05,
    "steps": 200,
    "seed": 7,
}


class EvidenceError(ValueError):
    """Raised when an evidence bundle violates the frozen contract."""


def _fail(path: str, message: str) -> None:
    raise EvidenceError(f"{path}: {message}")


def _exact_keys(value: Any, expected: set[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        _fail(path, f"key mismatch; missing={missing}, extra={extra}")
    return value


def _number(value: Any, path: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, "must be a number")
    result = float(value)
    if not math.isfinite(result):
        _fail(path, "must be finite")
    if nonnegative and result < 0.0:
        _fail(path, "must be non-negative")
    return result


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be boolean")
    return value


def _close(actual: Any, expected: Any, path: str) -> float:
    got = _number(actual, path)
    want = _number(expected, path)
    if not math.isclose(
        got,
        want,
        rel_tol=RECOMPUTE_REL_TOL,
        abs_tol=RECOMPUTE_ABS_TOL,
    ):
        _fail(path, f"recomputed value mismatch; got={got!r}, expected={want!r}")
    return abs(got - want)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def load_evidence(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except EvidenceError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"invalid JSON: {type(exc).__name__}") from exc
    if not isinstance(value, dict):
        _fail("$", "top-level value must be an object")
    return raw, value


def _validate_summary(
    summary: Any, path: str, *, plain: bool = False, with_error: bool = False
) -> None:
    expected = SUMMARY_KEYS | ({"mass_drift_per_step"} if plain else set())
    if with_error:
        expected = expected | {"err_vs_ref"}
    row = _exact_keys(summary, expected, path)
    _number(row["mass_drift"], f"{path}.mass_drift")
    _number(row["momentum_drift_abs"], f"{path}.momentum_drift_abs", nonnegative=True)
    _number(row["momentum_drift_rel"], f"{path}.momentum_drift_rel", nonnegative=True)
    _boolean(row["finite"], f"{path}.finite")
    _boolean(row["energy_bounded"], f"{path}.energy_bounded")
    decayed = _boolean(row["energy_decayed"], f"{path}.energy_decayed")
    e0 = _number(row["e0"], f"{path}.e0", nonnegative=True)
    e_last = _number(row["e_last"], f"{path}.e_last", nonnegative=True)
    if e0 <= 0.0:
        _fail(f"{path}.e0", "must be positive")
    if decayed is not (e_last < e0):
        _fail(f"{path}.energy_decayed", "flag disagrees with e0/e_last")
    if plain:
        per_step = _number(row["mass_drift_per_step"], f"{path}.mass_drift_per_step")
        expected_per_step = float(row["mass_drift"]) / float(LONG_TERM_CONFIG["steps"])
        if not math.isclose(per_step, expected_per_step, rel_tol=1e-12, abs_tol=1e-15):
            _fail(f"{path}.mass_drift_per_step", "inconsistent with mass_drift/steps")
    if with_error:
        _number(row["err_vs_ref"], f"{path}.err_vs_ref", nonnegative=True)


def validate_schema(report: dict[str, Any]) -> None:
    root = _exact_keys(report, EXPECTED_TOP_KEYS, "$")
    if root["task_key"] != "theme-siteadapt-1229-1538-44":
        _fail("$.task_key", "unexpected task identity")
    if root["theme"] != "SITE_ADAPT":
        _fail("$.theme", "unexpected theme")
    if root["topic"] != "T07":
        _fail("$.topic", "unexpected topic")
    if not isinstance(root["torch_version"], str) or not root["torch_version"]:
        _fail("$.torch_version", "must be a non-empty string")

    single = _exact_keys(root["single_step"], {"D3Q19", "D3Q27"}, "$.single_step")
    for lattice in ("D3Q19", "D3Q27"):
        row = _exact_keys(
            single[lattice],
            {"torch_bf16", "fp32acc", "fp64acc"},
            f"$.single_step.{lattice}",
        )
        values = {
            name: _number(row[name], f"$.single_step.{lattice}.{name}", nonnegative=True)
            for name in row
        }
        if any(value > EXPECTED_BOUNDS["single_step_max_rel_err"] for value in values.values()):
            _fail(f"$.single_step.{lattice}", "single-step error exceeds the declared bound")
        if values["fp64acc"] > values["fp32acc"] * (1.0 + 1e-12):
            _fail(f"$.single_step.{lattice}.fp64acc", "fp64 accumulation is worse than fp32")

    long_term = _exact_keys(
        root["long_term"],
        set(LONG_TERM_CONFIG) | {"reference", "plain_fp64acc", "conservative_fp64acc"},
        "$.long_term",
    )
    for key, expected in LONG_TERM_CONFIG.items():
        if long_term[key] != expected:
            _fail(f"$.long_term.{key}", f"expected {expected!r}, got {long_term[key]!r}")
    _validate_summary(long_term["reference"], "$.long_term.reference")
    _validate_summary(
        long_term["plain_fp64acc"],
        "$.long_term.plain_fp64acc",
        plain=True,
        with_error=True,
    )
    _validate_summary(
        long_term["conservative_fp64acc"],
        "$.long_term.conservative_fp64acc",
        with_error=True,
    )
    plain = long_term["plain_fp64acc"]
    cons = long_term["conservative_fp64acc"]
    _number(plain["err_vs_ref"], "$.long_term.plain_fp64acc.err_vs_ref", nonnegative=True)
    _number(cons["err_vs_ref"], "$.long_term.conservative_fp64acc.err_vs_ref", nonnegative=True)
    if float(plain["mass_drift"]) <= EXPECTED_BOUNDS["plain_mass_drift_exceeds_accuracy"]:
        _fail("$.long_term.plain_fp64acc.mass_drift", "plain drift did not exceed the declared floor")
    if float(cons["mass_drift"]) > EXPECTED_BOUNDS["conservative_mass_drift"]:
        _fail("$.long_term.conservative_fp64acc.mass_drift", "conservative mass gate failed")
    if float(cons["err_vs_ref"]) > EXPECTED_BOUNDS["conservative_err_vs_ref"]:
        _fail("$.long_term.conservative_fp64acc.err_vs_ref", "conservative error gate failed")

    bounds = _exact_keys(root["predeclared_bounds"], set(EXPECTED_BOUNDS), "$.predeclared_bounds")
    for key, expected in EXPECTED_BOUNDS.items():
        value = _number(bounds[key], f"$.predeclared_bounds.{key}", nonnegative=True)
        if value != expected:
            _fail(f"$.predeclared_bounds.{key}", f"expected {expected!r}, got {value!r}")


def _features(m: torch.Tensor, d: int) -> list[torch.Tensor]:
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    feats = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    feats += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    return feats


def _mixed_collision(
    f: torch.Tensor,
    tau: float,
    *,
    lattice: str,
    accum_dtype: torch.dtype,
) -> torch.Tensor:
    """Local reconstruction of the BF16-forward, FP32/FP64-accumulate path."""
    p, _ = _matrices(lattice, str(f.device), torch.float32)
    _, a = _matrices(lattice, str(f.device), torch.bfloat16)
    q, d = p.shape[1], p.shape[0] - 1
    m = _matmul(p, f.reshape(q, -1))
    feq = _matmul(
        a.to(accum_dtype),
        torch.stack(_features(m, d)).to(torch.bfloat16).to(accum_dtype),
    ).to(torch.float32).reshape_as(f)
    return f - (f - feq) / tau


def _max_rel_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float(
        (got.to(torch.float64) - ref.to(torch.float64)).abs().max()
        / ref.to(torch.float64).abs().max().clamp_min(1e-300)
    )


def _single_step(lattice: str, seed: int) -> dict[str, float]:
    q = 19 if lattice == "D3Q19" else 27
    torch.manual_seed(seed)
    f = (1.0 + 0.01 * torch.randn(q, 4, 4, 4)).to(torch.float32)
    ref = collide_bgk_gemm(f.to(torch.float64), 0.8, lattice=lattice)
    return {
        "torch_bf16": _max_rel_error(
            collide_bgk_gemm_mixed(f, 0.8, lattice=lattice), ref
        ),
        "fp32acc": _max_rel_error(
            _mixed_collision(f, 0.8, lattice=lattice, accum_dtype=torch.float32), ref
        ),
        "fp64acc": _max_rel_error(
            _mixed_collision(f, 0.8, lattice=lattice, accum_dtype=torch.float64), ref
        ),
    }


def _tgv_initial(shape: tuple[int, int, int], u0: float) -> torch.Tensor:
    nz, ny, nx = shape
    x = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    y = torch.linspace(0.0, 1.0, ny, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    rho = torch.ones((ny, nx), dtype=torch.float64)
    ux = -u0 * torch.sin(math.pi * xx) * torch.cos(math.pi * yy)
    uy = u0 * torch.cos(math.pi * xx) * torch.sin(math.pi * yy)
    uz = torch.zeros_like(ux)
    rho3 = rho.unsqueeze(0).expand(nz, -1, -1).clone()
    ux3 = ux.unsqueeze(0).expand(nz, -1, -1).clone()
    uy3 = uy.unsqueeze(0).expand(nz, -1, -1).clone()
    uz3 = uz.unsqueeze(0).expand(nz, -1, -1).clone()
    return equilibrium3d(rho3, ux3, uy3, uz3).to(torch.float32)


def _energy(f: torch.Tensor) -> float:
    rho, ux, uy, uz = macroscopic3d(f)
    return float(0.5 * (rho * (ux.square() + uy.square() + uz.square())).sum())


def _momentum(f: torch.Tensor) -> torch.Tensor:
    # Use the committed D3Q19 table for all 19 directions.
    from tensorlbm.d3q19 import C

    c = torch.as_tensor(C, dtype=f.dtype)
    return (c.T @ f.reshape(19, -1)).sum(1)


def _summary(
    mass: list[float],
    momentum_abs: list[float],
    momentum_rel: list[float],
    energy: list[float],
    finite: list[bool],
    error: list[float],
    *,
    plain: bool,
    with_error: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "mass_drift": mass[-1],
        "momentum_drift_abs": momentum_abs[-1],
        "momentum_drift_rel": momentum_rel[-1],
        "finite": finite[-1],
        "energy_bounded": max(energy) <= energy[0] * 2.0,
        "energy_decayed": energy[-1] < energy[0],
        "e0": energy[0],
        "e_last": energy[-1],
    }
    if plain:
        result["mass_drift_per_step"] = mass[-1] / float(LONG_TERM_CONFIG["steps"])
    if with_error:
        result["err_vs_ref"] = error[-1]
    return result


def recompute() -> dict[str, Any]:
    """Recompute the published workload and retain every per-step observation."""
    single = {lattice: _single_step(lattice, seed=7) for lattice in ("D3Q19", "D3Q27")}
    shape = (8, 8, 8)
    tau = 0.8
    steps = 200
    f0 = _tgv_initial(shape, 0.05)
    mass0 = float(f0.sum())
    momentum0 = _momentum(f0).to(torch.float64)

    states = {
        "reference": f0.to(torch.float64),
        "plain_fp64acc": f0.clone(),
        "conservative_fp64acc": f0.clone(),
    }
    histories: dict[str, dict[str, list[Any]]] = {
        name: {
            "mass_drift": [],
            "momentum_drift_abs": [],
            "momentum_drift_rel": [],
            "energy": [],
            "finite": [],
            "err_vs_ref": [],
        }
        for name in states
    }

    for _ in range(steps):
        states["reference"] = stream3d_gather(
            collide_bgk_gemm(states["reference"], tau, lattice="D3Q19")
        )
        states["plain_fp64acc"] = stream3d_gather(
            _mixed_collision(
                states["plain_fp64acc"], tau, lattice="D3Q19", accum_dtype=torch.float64
            )
        )
        cons_candidate = _mixed_collision(
            states["conservative_fp64acc"],
            tau,
            lattice="D3Q19",
            accum_dtype=torch.float64,
        )
        states["conservative_fp64acc"] = stream3d_gather(
            restore_collision_moments(
                states["conservative_fp64acc"], cons_candidate, lattice="D3Q19"
            )
        )
        ref = states["reference"]
        for name, state in states.items():
            mass_drift = (float(state.sum()) - mass0) / mass0
            momentum_drift = float((_momentum(state).to(torch.float64) - momentum0).abs().max())
            histories[name]["mass_drift"].append(mass_drift)
            histories[name]["momentum_drift_abs"].append(momentum_drift)
            histories[name]["momentum_drift_rel"].append(momentum_drift / mass0)
            histories[name]["energy"].append(_energy(state))
            histories[name]["finite"].append(bool(torch.isfinite(state).all()))
            histories[name]["err_vs_ref"].append(_max_rel_error(state, ref))

    long_term: dict[str, Any] = dict(LONG_TERM_CONFIG)
    for name in states:
        long_term[name] = _summary(
            histories[name]["mass_drift"],
            histories[name]["momentum_drift_abs"],
            histories[name]["momentum_drift_rel"],
            histories[name]["energy"],
            histories[name]["finite"],
            histories[name]["err_vs_ref"],
            plain=name == "plain_fp64acc",
            with_error=name != "reference",
        )

    energy_increases: dict[str, int] = {}
    max_energy_increase: dict[str, float] = {}
    for name, history in histories.items():
        energy = history["energy"]
        deltas = [energy[i + 1] - energy[i] for i in range(steps - 1)]
        energy_increases[name] = sum(delta > ENERGY_MONOTONIC_TOL for delta in deltas)
        max_energy_increase[name] = max(deltas)

    cons_hist = histories["conservative_fp64acc"]
    cons_max_error = max(cons_hist["err_vs_ref"])
    cons_final_error = cons_hist["err_vs_ref"][-1]
    checks = {
        "energy_monotonic": {
            "tolerance": ENERGY_MONOTONIC_TOL,
            "increase_count": energy_increases,
            "max_increase": max_energy_increase,
            "passed": all(count == 0 for count in energy_increases.values()),
        },
        "conservative_momentum_abs": {
            "bound": MOMENTUM_ABS_BOUND,
            "actual": cons_hist["momentum_drift_abs"][-1],
            "passed": cons_hist["momentum_drift_abs"][-1] <= MOMENTUM_ABS_BOUND,
        },
        "conservative_mass": {
            "bound": EXPECTED_BOUNDS["conservative_mass_drift"],
            "actual": cons_hist["mass_drift"][-1],
            "passed": abs(cons_hist["mass_drift"][-1])
            <= EXPECTED_BOUNDS["conservative_mass_drift"],
        },
        "finite_throughout": {
            name: all(history["finite"]) for name, history in histories.items()
        },
        "per_step_error": {
            "plain_max": max(histories["plain_fp64acc"]["err_vs_ref"]),
            "conservative_max": cons_max_error,
            "conservative_final": cons_final_error,
            "conservative_max_to_final_ratio": cons_max_error / cons_final_error,
        },
    }
    return {
        "torch_version": torch.__version__,
        "single_step": single,
        "long_term": long_term,
        "histories": histories,
        "checks": checks,
    }


def _compare_single(report: dict[str, Any], expected: dict[str, Any]) -> float:
    worst = 0.0
    for lattice in ("D3Q19", "D3Q27"):
        for name in ("torch_bf16", "fp32acc", "fp64acc"):
            worst = max(
                worst,
                _close(
                    report["single_step"][lattice][name],
                    expected["single_step"][lattice][name],
                    f"$.single_step.{lattice}.{name}",
                ),
            )
    return worst


def _compare_long_term(report: dict[str, Any], expected: dict[str, Any]) -> float:
    worst = 0.0
    for name in ("reference", "plain_fp64acc", "conservative_fp64acc"):
        got_row = report["long_term"][name]
        want_row = expected["long_term"][name]
        for key in SUMMARY_KEYS:
            if isinstance(want_row[key], bool):
                if got_row[key] is not want_row[key]:
                    _fail(f"$.long_term.{name}.{key}", "boolean does not match recomputation")
            else:
                worst = max(
                    worst,
                    _close(
                        got_row[key],
                        want_row[key],
                        f"$.long_term.{name}.{key}",
                    ),
                )
        if name == "plain_fp64acc":
            worst = max(
                worst,
                _close(
                    got_row["mass_drift_per_step"],
                    want_row["mass_drift_per_step"],
                    f"$.long_term.{name}.mass_drift_per_step",
                ),
            )
        if name != "reference":
            worst = max(
                worst,
                _close(
                    got_row["err_vs_ref"],
                    want_row["err_vs_ref"],
                    f"$.long_term.{name}.err_vs_ref",
                ),
            )
    return worst


def validate_against_recomputed(report: dict[str, Any], expected: dict[str, Any]) -> float:
    validate_schema(report)
    if report["torch_version"] != expected["torch_version"]:
        _fail("$.torch_version", "does not match the recomputation environment")
    worst = _compare_single(report, expected)
    worst = max(worst, _compare_long_term(report, expected))
    return worst


def _claim_findings(report: dict[str, Any], expected: dict[str, Any]) -> list[dict[str, Any]]:
    checks = expected["checks"]
    energy = checks["energy_monotonic"]
    momentum = checks["conservative_momentum_abs"]
    per_step = checks["per_step_error"]
    return [
        {
            "id": "F1",
            "severity": "HIGH",
            "claim": "kinetic energy decreases monotonically",
            "status": "PASS" if energy["passed"] else "FAIL",
            "evidence": energy,
            "remediation": "Publish the full energy history and replace the monotonic claim with the measured bounded/transient behavior.",
        },
        {
            "id": "F2",
            "severity": "HIGH",
            "claim": "conservative mass and momentum drift are <= 1e-6",
            "status": "PASS" if momentum["passed"] else "FAIL",
            "evidence": momentum,
            "remediation": "State whether the momentum bound is absolute or relative; the absolute final drift exceeds 1e-6.",
        },
        {
            "id": "F3",
            "severity": "MEDIUM",
            "claim": "the archived long-term error evidence characterizes the worst per-step deviation",
            "status": "PASS"
            if math.isclose(
                per_step["conservative_max"],
                per_step["conservative_final"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            else "FAIL",
            "evidence": per_step,
            "remediation": "Report max-over-steps error separately from final-step error.",
        },
        {
            "id": "F4",
            "severity": "MEDIUM",
            "claim": "the evidence bundle is self-contained and run-bound",
            "status": "FAIL",
            "evidence": {
                "raw_history_present": "histories" in report,
                "run_identity_present": any(
                    key in report for key in ("commit", "command", "input_sha256", "source_sha256")
                ),
            },
            "remediation": "Add raw histories, source/input hashes, command, and reviewed commit to future evidence bundles.",
        },
    ]


def _mutate_task_key(report: dict[str, Any]) -> None:
    report["task_key"] = "wrong-task"


def _mutate_theme(report: dict[str, Any]) -> None:
    report["theme"] = "WRONG"


def _mutate_topic(report: dict[str, Any]) -> None:
    report["topic"] = "T08"


def _mutate_torch_version(report: dict[str, Any]) -> None:
    report["torch_version"] = "0.0.0"


def _mutate_missing_lattice(report: dict[str, Any]) -> None:
    del report["single_step"]["D3Q27"]


def _mutate_extra_lattice(report: dict[str, Any]) -> None:
    report["single_step"]["D2Q9"] = dict(report["single_step"]["D3Q19"])


def _mutate_single_error(report: dict[str, Any]) -> None:
    report["single_step"]["D3Q19"]["fp64acc"] += 1e-4


def _mutate_fp64_worse(report: dict[str, Any]) -> None:
    report["single_step"]["D3Q27"]["fp64acc"] = 0.009
    report["single_step"]["D3Q27"]["fp32acc"] = 0.001


def _mutate_shape(report: dict[str, Any]) -> None:
    report["long_term"]["shape"] = [16, 16, 16]


def _mutate_steps(report: dict[str, Any]) -> None:
    report["long_term"]["steps"] = 300


def _mutate_tau(report: dict[str, Any]) -> None:
    report["long_term"]["tau"] = 1.0


def _mutate_reference_mass(report: dict[str, Any]) -> None:
    report["long_term"]["reference"]["mass_drift"] += 1e-4


def _mutate_conservative_mass(report: dict[str, Any]) -> None:
    report["long_term"]["conservative_fp64acc"]["mass_drift"] = 2e-6


def _mutate_conservative_momentum(report: dict[str, Any]) -> None:
    report["long_term"]["conservative_fp64acc"]["momentum_drift_abs"] += 1e-4


def _mutate_conservative_error(report: dict[str, Any]) -> None:
    report["long_term"]["conservative_fp64acc"]["err_vs_ref"] += 1e-4


def _mutate_finite_flag(report: dict[str, Any]) -> None:
    report["long_term"]["reference"]["finite"] = "true"


def _mutate_relaxed_bound(report: dict[str, Any]) -> None:
    report["predeclared_bounds"]["single_step_max_rel_err"] = 0.02


def _mutate_extra_top_key(report: dict[str, Any]) -> None:
    report["unexpected"] = True


def _mutate_missing_bound(report: dict[str, Any]) -> None:
    del report["predeclared_bounds"]["plain_mass_drift_exceeds_accuracy"]


def _mutate_nan(report: dict[str, Any]) -> None:
    report["long_term"]["reference"]["e_last"] = float("nan")


def _mutate_bool_as_number(report: dict[str, Any]) -> None:
    report["long_term"]["reference"]["e0"] = True


def _mutate_mass_per_step(report: dict[str, Any]) -> None:
    report["long_term"]["plain_fp64acc"]["mass_drift_per_step"] += 1e-4


def _mutate_decayed_flag(report: dict[str, Any]) -> None:
    row = report["long_term"]["conservative_fp64acc"]
    row["energy_decayed"] = not row["energy_decayed"]


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("wrong_task_key", _mutate_task_key),
    ("wrong_theme", _mutate_theme),
    ("wrong_topic", _mutate_topic),
    ("wrong_torch_version", _mutate_torch_version),
    ("missing_single_step_lattice", _mutate_missing_lattice),
    ("extra_single_step_lattice", _mutate_extra_lattice),
    ("single_step_error_tamper", _mutate_single_error),
    ("fp64_accumulation_worse", _mutate_fp64_worse),
    ("wrong_long_term_shape", _mutate_shape),
    ("wrong_long_term_steps", _mutate_steps),
    ("wrong_long_term_tau", _mutate_tau),
    ("reference_mass_tamper", _mutate_reference_mass),
    ("conservative_mass_gate_bypass", _mutate_conservative_mass),
    ("conservative_momentum_tamper", _mutate_conservative_momentum),
    ("conservative_error_tamper", _mutate_conservative_error),
    ("finite_flag_wrong_type", _mutate_finite_flag),
    ("relaxed_error_bound", _mutate_relaxed_bound),
    ("extra_top_level_key", _mutate_extra_top_key),
    ("missing_predeclared_bound", _mutate_missing_bound),
    ("nonfinite_number", _mutate_nan),
    ("boolean_as_number", _mutate_bool_as_number),
    ("inconsistent_mass_per_step", _mutate_mass_per_step),
    ("flipped_energy_decayed_flag", _mutate_decayed_flag),
)


def run_mutations(
    report: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, mutator in MUTATIONS:
        broken = copy.deepcopy(report)
        try:
            mutator(broken)
            validate_against_recomputed(broken, expected)
        except EvidenceError as exc:
            rows.append({"name": name, "caught": True, "error": str(exc)})
        except Exception as exc:  # a crash is not a valid rejection
            rows.append(
                {"name": name, "caught": False, "crash": type(exc).__name__}
            )
        else:
            rows.append({"name": name, "caught": False, "error": "mutation survived"})
    caught = sum(row["caught"] for row in rows)
    return {
        "total": len(rows),
        "caught": caught,
        "survived": len(rows) - caught,
        "crashes": sum("crash" in row for row in rows),
        "rows": rows,
    }


def audit_report(
    report: dict[str, Any],
    expected: dict[str, Any],
    *,
    input_sha256: str,
    run_mutation_catalogue: bool = True,
) -> dict[str, Any]:
    evidence_status = "PASS"
    evidence_error: str | None = None
    max_recompute_difference = 0.0
    try:
        max_recompute_difference = validate_against_recomputed(report, expected)
    except EvidenceError as exc:
        evidence_status = "INVALID"
        evidence_error = str(exc)

    findings = _claim_findings(report, expected) if evidence_status == "PASS" else []
    claim_failures = sum(row["status"] == "FAIL" for row in findings)
    claim_status = "FAIL" if claim_failures else ("PASS" if evidence_status == "PASS" else "NOT_EVALUABLE")
    overall = "PASS" if evidence_status == "PASS" and claim_status == "PASS" else "FAIL"
    mutations = (
        run_mutations(report, expected)
        if run_mutation_catalogue and evidence_status == "PASS"
        else {"total": 0, "caught": 0, "survived": 0, "crashes": 0, "rows": []}
    )
    if mutations["survived"] or mutations["crashes"]:
        overall = "FAIL"
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "reviewed_commit": REVIEWED_COMMIT,
        "reviewed_evidence": REVIEWED_EVIDENCE,
        "recompute_command": RECOMPUTE_COMMAND,
        "input_sha256": input_sha256,
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "cpu",
        },
        "predeclared_contract": {
            "recompute_rel_tol": RECOMPUTE_REL_TOL,
            "recompute_abs_tol": RECOMPUTE_ABS_TOL,
            "energy_monotonic_tol": ENERGY_MONOTONIC_TOL,
            "conservative_momentum_abs_bound": MOMENTUM_ABS_BOUND,
            "mutation_count": len(MUTATIONS),
        },
        "evidence_status": evidence_status,
        "evidence_error": evidence_error,
        "max_recompute_absolute_difference": max_recompute_difference,
        "claim_status": claim_status,
        "claim_failure_count": claim_failures,
        "findings": findings,
        "mutation_summary": {
            key: mutations[key] for key in ("total", "caught", "survived", "crashes")
        },
        "mutation_rows": mutations["rows"],
        "recomputed": expected,
        "overall": overall,
        "disposition": "REQUEST_CHANGES" if overall == "FAIL" else "APPROVE",
        "checks_not_run": [
            "remote or accelerator execution",
            "alternative lattice implementations beyond the committed D3Q19/D3Q27 paths",
            "long-horizon behavior beyond 200 steps",
        ],
        "independence_limitations": [
            "The audit reuses the committed collision and streaming primitives under review.",
            "Per-step metrics, contract checks, and mutation tests are implemented independently.",
            "No cross-hardware bitwise reproducibility is claimed.",
            "The reference trajectory uses FP64 state while mixed paths use FP32 state, so the measured difference includes state-storage precision as well as BF16 GEMM quantization.",
        ],
    }


def _fmt(value: float) -> str:
    return f"{value:.12e}"


def render_markdown(audit: dict[str, Any]) -> str:
    recomputed = audit["recomputed"]
    checks = recomputed["checks"]
    energy = checks["energy_monotonic"]
    momentum = checks["conservative_momentum_abs"]
    per_step = checks["per_step_error"]
    lines = [
        "# T07 BF16 stability evidence adversarial audit",
        "",
        f"- **Disposition:** {audit['disposition']}",
        f"- **Evidence status:** {audit['evidence_status']}",
        f"- **Claim status:** {audit['claim_status']}",
        f"- **Reviewed commit:** `{REVIEWED_COMMIT[:12]}`",
        f"- **Input SHA-256:** `{audit['input_sha256']}`",
        f"- **Recompute command:** `{audit['recompute_command']}`",
        "",
        "## Scope and independence",
        "",
        "The audit recomputes the published D3Q19/D3Q27 single-step errors and the 200-step D3Q19 Taylor-Green trajectory. It records per-step mass, momentum, energy, finiteness, and state-error histories. The committed collision/streaming primitives are reused; the measurement, claim checks, and mutation catalogue are independent. No cross-hardware bitwise reproducibility is claimed.",
        "",
        "## Predeclared decision rule",
        "",
        f"- Published summaries must match recomputation within relative `{RECOMPUTE_REL_TOL}` and absolute `{RECOMPUTE_ABS_TOL}` tolerance.",
        f"- Kinetic energy must have zero increases larger than `{ENERGY_MONOTONIC_TOL}`.",
        f"- Conservative final absolute momentum drift must be `<= {MOMENTUM_ABS_BOUND}`.",
        f"- All `{len(MUTATIONS)}` predeclared evidence mutations must be rejected without a crash.",
        "",
        "## Results",
        "",
        "| Check | Published/claimed | Recomputed | Status |",
        "|---|---:|---:|---|",
        f"| Max recomputation difference | — | {_fmt(audit['max_recompute_absolute_difference'])} | {audit['evidence_status']} |",
        f"| Energy increases, reference | 0 | {energy['increase_count']['reference']} | {'PASS' if energy['increase_count']['reference'] == 0 else 'FAIL'} |",
        f"| Energy increases, plain BF16 | 0 | {energy['increase_count']['plain_fp64acc']} | {'PASS' if energy['increase_count']['plain_fp64acc'] == 0 else 'FAIL'} |",
        f"| Energy increases, conservative BF16 | 0 | {energy['increase_count']['conservative_fp64acc']} | {'PASS' if energy['increase_count']['conservative_fp64acc'] == 0 else 'FAIL'} |",
        f"| Conservative momentum abs drift | <= {MOMENTUM_ABS_BOUND} | {_fmt(momentum['actual'])} | {'PASS' if momentum['passed'] else 'FAIL'} |",
        f"| Conservative max per-step error | final = {_fmt(per_step['conservative_final'])} | max = {_fmt(per_step['conservative_max'])} | {'PASS' if per_step['conservative_max_to_final_ratio'] <= 1.0 + 1e-12 else 'FAIL'} |",
        f"| Evidence mutations caught | {len(MUTATIONS)}/{len(MUTATIONS)} | {audit['mutation_summary']['caught']}/{audit['mutation_summary']['total']} | {'PASS' if audit['mutation_summary']['survived'] == 0 and audit['mutation_summary']['crashes'] == 0 else 'FAIL'} |",
        "",
        "## Findings",
        "",
    ]
    for finding in audit["findings"]:
        lines.extend(
            [
                f"### {finding['id']} [{finding['severity']}] {finding['status']}: {finding['claim']}",
                "",
                f"Evidence: `{json.dumps(finding['evidence'], sort_keys=True)}`",
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Checks not run",
            "",
            "- Remote or accelerator execution: not_run; this audit is a container CPU reproducibility check.",
            "- Alternative lattice implementations beyond the committed D3Q19/D3Q27 paths: not_run.",
            "- Long-horizon behavior beyond 200 steps: not_run.",
            "",
            "## Interpretation limits",
            "",
            "A failing prose claim does not imply that the conservative numerical path is unstable. It means the archived summary evidence does not substantiate the specific monotonic/absolute-bound wording. The raw per-step histories in `audit.json` should be used to restate the claim precisely. The reference uses FP64 state while the mixed paths use FP32 state, so the comparison also includes state-storage precision.",
            "",
        ]
    )
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=Path(REVIEWED_EVIDENCE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--no-mutations", action="store_true")
    args = parser.parse_args(argv)

    raw, report = load_evidence(args.evidence)
    expected = recompute()
    audit = audit_report(
        report,
        expected,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        run_mutation_catalogue=not args.no_mutations,
    )
    audit["source_sha256"] = {
        "benchmark": _sha256(Path("benchmarks/theme_siteadapt_1229_1538_44_mixed_fp64acc.py")),
        "tests": _sha256(Path("tests/test_theme_siteadapt_1229_1538_44_mixed_fp64acc.py")),
        "audit_tool": _sha256(Path(__file__)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall": audit["overall"],
                "evidence_status": audit["evidence_status"],
                "claim_status": audit["claim_status"],
                "mutation_summary": audit["mutation_summary"],
                "energy_increase_count": audit["recomputed"]["checks"]["energy_monotonic"][
                    "increase_count"
                ],
                "conservative_momentum_abs": audit["recomputed"]["checks"][
                    "conservative_momentum_abs"
                ]["actual"],
            },
            sort_keys=True,
        )
    )
    return 0 if audit["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

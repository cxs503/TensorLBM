#!/usr/bin/env python3
"""Independent raw-loss audit of the archived SUBOFF AD sensitivity result.

The historical result reported seven AD/FD gradients and a single 5% summary
rule.  This tool reconstructs the run from the solver, records the actual
positive/negative perturbation losses, repeats the AD backward, and validates
all derived quantities against those raw records.  It also measures how often
the historical rule accepts deliberately corrupted evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

PARAMS = tuple(DIFF_PARAM_NAMES)
ARCHIVED_PATH = REPO_ROOT / "docs/evidence/ad_opt1/m36124_sensitivity.json"
ARCHIVED_SHA256 = "b36f4f4aa9a669d3c756cb217ee741ead190deaa6f65fcf8dcc0c80f1cccb670"
AD_FD_REL_LIMIT = 1.0e-3
ARCHIVED_ABS_TOL = 1.0e-9
LEGACY_REL_LIMIT = 5.0e-2
RAW_SCHEMA = "suboff-m36124-independent-raw/v1"
RESULT_SCHEMA = "suboff-m36124-independent-results/v1"
AUDIT_CONFIG = {
    "L": 12.0,
    "n_steps": 50,
    "device": "cpu",
    "dtype": "float64",
    "solver": "gemm",
    "form": "split",
    "init": "rest",
    "weight_mode": "sdf",
    "checkpoint": False,
    "re": 1000.0,
    "u_in": 0.06,
    "rho0": 1.0,
    "epsilon": 0.5,
    "probe_start": 0,
    "wall_method": "free-slip",
    "backward_precision": "float64",
    "fd_eps": 1.0e-4,
}
SMOKE_CONFIG = {
    **AUDIT_CONFIG,
    "L": 8.0,
    "n_steps": 2,
}


class GateError(ValueError):
    """Raised when evidence violates the strict audit contract."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f"{name} must be a real number, not {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise GateError(f"{name} must be finite")
    return out


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GateError(f"{name} must be an integer")
    if value < minimum:
        raise GateError(f"{name} must be >= {minimum}")
    return value


def _exact_keys(value: Mapping[str, Any], keys: Sequence[str], name: str) -> None:
    if not isinstance(value, Mapping):
        raise GateError(f"{name} must be an object")
    expected = set(keys)
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise GateError(f"{name} keys differ: missing={missing}, extra={extra}")


def _param_map(value: Any, name: str) -> dict[str, float]:
    _exact_keys(value, PARAMS, name)
    return {param: _real(value[param], f"{name}.{param}") for param in PARAMS}


def _close_exact(actual: Any, expected: Any, name: str) -> None:
    if actual != expected:
        raise GateError(f"{name} is not exact: actual={actual!r}, expected={expected!r}")


def _relative_error(ad: float, fd: float) -> float:
    ad = _real(ad, "ad")
    fd = _real(fd, "fd")
    if fd != 0.0:
        return abs(ad - fd) / abs(fd)
    return abs(ad - fd)


def _legacy_relative_error(ad: float, fd: float) -> float:
    """Reproduce the historical m36124 comparison, including its NaN behavior."""
    ad = float(ad)
    fd = float(fd)
    if abs(fd) > 1.0e-10:
        return abs(ad - fd) / abs(fd)
    return abs(ad - fd) if abs(ad) > 1.0e-10 else 0.0


def _ranking(grads: Mapping[str, float]) -> list[str]:
    order = {name: index for index, name in enumerate(PARAMS)}
    return sorted(PARAMS, key=lambda name: (-abs(float(grads[name])), order[name]))


def _legacy_pass_from_raw(raw: Mapping[str, Any]) -> bool:
    """Apply the old 5% rule to raw AD/FD values exactly as the old script did."""
    ad = raw["ad"]["pass1"]
    errors: list[float] = []
    for name in PARAMS:
        fd_row = raw["fd"][name]
        fd = (float(fd_row["loss_plus"]) - float(fd_row["loss_minus"])) / (
            2.0 * float(fd_row["h"])
        )
        errors.append(_legacy_relative_error(float(ad[name]), fd))
    return max(errors) < LEGACY_REL_LIMIT


def _legacy_summary_pass(results: Mapping[str, Any]) -> bool:
    """Apply the old summary rule to stored relative-error fields."""
    return max(float(value) for value in results["relative_errors"].values()) < LEGACY_REL_LIMIT


def _config_from(L: float, steps: int, fd_eps: float) -> dict[str, Any]:
    return {
        "L": float(L),
        "n_steps": int(steps),
        "device": "cpu",
        "dtype": "float64",
        "solver": "gemm",
        "form": "split",
        "init": "rest",
        "weight_mode": "sdf",
        "checkpoint": False,
        "re": 1000.0,
        "u_in": 0.06,
        "rho0": 1.0,
        "epsilon": 0.5,
        "probe_start": 0,
        "wall_method": "free-slip",
        "backward_precision": "float64",
        "fd_eps": float(fd_eps),
    }


def _make_config(L: float, steps: int, fd_eps: float) -> SuboffAdConfig:
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError("L must be positive and finite")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("n_steps must be a positive integer")
    if not math.isfinite(fd_eps) or fd_eps <= 0.0:
        raise ValueError("fd_eps must be positive and finite")
    return SuboffAdConfig(
        L=L,
        n_steps=steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        probe_start=0,
        init="rest",
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
        backward_precision="float64",
    )


def _geometry(cfg: SuboffAdConfig, theta: Mapping[str, float]) -> SuboffAdGeometry:
    return SuboffAdGeometry(
        cfg.grid,
        mults={name: float(theta[name]) for name in PARAMS if name in theta},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
        weight_dtype=torch.float64,
    )


def _force_and_loss(run: Any, cfg: SuboffAdConfig) -> tuple[float, float, float]:
    solid = 1.0 - run.weight
    fx = torch.stack([obstacle_force(probe, solid)[0] for probe in run.probes]).mean()
    cd = suboff_drag_loss(run, cfg)
    return float(fx.detach()), float(cd.detach()), float(run.r_over_l.detach())


def _fd_pass(
    cfg: SuboffAdConfig,
    theta: Mapping[str, float],
    name: str,
    eps: float,
) -> dict[str, float]:
    plus = dict(theta)
    minus = dict(theta)
    plus[name] = float(theta[name]) + eps
    minus[name] = float(theta[name]) - eps
    with torch.no_grad():
        run_plus = suboff_bare_hull_rollout(_geometry(cfg, plus), cfg)
        _, loss_plus, _ = _force_and_loss(run_plus, cfg)
        run_minus = suboff_bare_hull_rollout(_geometry(cfg, minus), cfg)
        _, loss_minus, _ = _force_and_loss(run_minus, cfg)
    return {
        "h": float(eps),
        "theta_plus": float(plus[name]),
        "theta_minus": float(minus[name]),
        "loss_plus": float(loss_plus),
        "loss_minus": float(loss_minus),
    }


def _archived_comparison(
    ad: Mapping[str, float],
    fd: Mapping[str, float],
    baseline: Mapping[str, float],
    rank_ad: Sequence[str],
    rank_fd: Sequence[str],
    L: float,
    steps: int,
) -> dict[str, Any]:
    if L != AUDIT_CONFIG["L"] or steps != AUDIT_CONFIG["n_steps"]:
        return {"status": "not_applicable", "reason": "smoke configuration"}
    archived = _read_json(ARCHIVED_PATH)
    actual_hash = _sha256_file(ARCHIVED_PATH)
    if actual_hash != ARCHIVED_SHA256:
        raise GateError("archived m36124 evidence hash differs from the frozen audit anchor")
    differences: dict[str, Any] = {}
    for section, actual in (("ad_grads", ad), ("fd_grads", fd)):
        differences[section] = {
            name: abs(float(actual[name]) - float(archived[section][name])) for name in PARAMS
        }
    differences["cd_base"] = abs(float(baseline["cd"]) - float(archived["cd_base"]))
    exact = (
        all(value == 0.0 for section in ("ad_grads", "fd_grads") for value in differences[section].values())
        and differences["cd_base"] == 0.0
        and list(rank_ad) == list(archived["sensitivity_ranking_ad"])
        and list(rank_fd) == list(archived["sensitivity_ranking_fd"])
    )
    return {
        "status": "compared",
        "path": "docs/evidence/ad_opt1/m36124_sensitivity.json",
        "sha256": actual_hash,
        "max_abs_difference": max(
            max(differences["ad_grads"].values()),
            max(differences["fd_grads"].values()),
            differences["cd_base"],
        ),
        "differences": differences,
        "rankings_exact": list(rank_ad) == list(archived["sensitivity_ranking_ad"])
        and list(rank_fd) == list(archived["sensitivity_ranking_fd"]),
        "exact": exact,
        "within_absolute_tolerance": max(
            max(differences["ad_grads"].values()),
            max(differences["fd_grads"].values()),
            differences["cd_base"],
        ) <= ARCHIVED_ABS_TOL,
        "absolute_tolerance": ARCHIVED_ABS_TOL,
    }


def run_experiment(
    out_dir: Path,
    *,
    L: float = 12.0,
    steps: int = 50,
    fd_eps: float = 1.0e-4,
    threads: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the independent solver audit and write raw and derived evidence."""
    if threads is not None:
        torch.set_num_threads(threads)
    cfg = _make_config(L, steps, fd_eps)
    config = _config_from(L, steps, fd_eps)
    config["torch_num_threads"] = int(torch.get_num_threads())
    config["torch_version"] = str(torch.__version__)

    baseline_geom = _geometry(cfg, {})
    theta = baseline_geom.params.values()
    baseline_run = suboff_bare_hull_rollout(baseline_geom, cfg)
    fx, cd, r_over_l = _force_and_loss(baseline_run, cfg)
    baseline = {"fx": fx, "cd": cd, "r_over_l": r_over_l}
    baseline_loss = suboff_drag_loss(baseline_run, cfg)
    leaves = [getattr(baseline_geom.params, name) for name in PARAMS]
    values1 = torch.autograd.grad(baseline_loss, leaves, retain_graph=True, allow_unused=True)
    values2 = torch.autograd.grad(baseline_loss, leaves, retain_graph=False, allow_unused=True)
    ad1 = {name: 0.0 if value is None else float(value.detach()) for name, value in zip(PARAMS, values1)}
    ad2 = {name: 0.0 if value is None else float(value.detach()) for name, value in zip(PARAMS, values2)}

    fd_rows: dict[str, dict[str, float]] = {}
    for name in PARAMS:
        fd_rows[name] = _fd_pass(cfg, theta, name, fd_eps)

    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    script_sha256 = _sha256_file(Path(__file__))
    raw = {
        "schema": RAW_SCHEMA,
        "source_commit": source_commit,
        "script_sha256": script_sha256,
        "config": config,
        "theta0": theta,
        "baseline": baseline,
        "ad": {"pass1": ad1, "pass2": ad2},
        "fd": fd_rows,
    }

    fd = {
        name: (float(fd_rows[name]["loss_plus"]) - float(fd_rows[name]["loss_minus"]))
        / (2.0 * float(fd_rows[name]["h"]))
        for name in PARAMS
    }
    rel = {name: _relative_error(ad1[name], fd[name]) for name in PARAMS}
    rank_ad = _ranking(ad1)
    rank_fd = _ranking(fd)
    archived = _archived_comparison(ad1, fd, baseline, rank_ad, rank_fd, L, steps)
    results = {
        "schema": RESULT_SCHEMA,
        "source_commit": source_commit,
        "script_sha256": script_sha256,
        "config": config,
        "theta0": theta,
        "baseline": baseline,
        "ad_grads": ad1,
        "ad_grads_repeat": ad2,
        "fd_grads": fd,
        "relative_errors": rel,
        "sensitivity_ranking_ad": rank_ad,
        "sensitivity_ranking_fd": rank_fd,
        "thresholds": {
            "ad_fd_rel": AD_FD_REL_LIMIT,
            "ad_repeat_atol": 0.0,
            "ad_repeat_rtol": 0.0,
        },
        "archived_comparison": archived,
        "checks": {},
        "overall_pass": False,
    }
    results["checks"] = _derive_checks(raw, results)
    results["overall_pass"] = all(results["checks"].values())

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_audit.json"
    results_path = out_dir / "results.json"
    _write_json(raw_path, raw)
    results["raw_audit_sha256"] = _sha256_bytes(_canonical_bytes(raw))
    _write_json(results_path, results)
    _write_report(out_dir / "report.md", raw, results)
    return raw, results


def _derive_checks(raw: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, bool]:
    ad = _param_map(raw["ad"]["pass1"], "ad.pass1")
    ad2 = _param_map(raw["ad"]["pass2"], "ad.pass2")
    fd_from_raw: dict[str, float] = {}
    for name in PARAMS:
        row = raw["fd"][name]
        _exact_keys(row, ("h", "theta_plus", "theta_minus", "loss_plus", "loss_minus"), f"fd.{name}")
        h = _real(row["h"], f"fd.{name}.h")
        if h <= 0.0:
            raise GateError(f"fd.{name}.h must be positive")
        _real(row["theta_plus"], f"fd.{name}.theta_plus")
        _real(row["theta_minus"], f"fd.{name}.theta_minus")
        loss_plus = _real(row["loss_plus"], f"fd.{name}.loss_plus")
        loss_minus = _real(row["loss_minus"], f"fd.{name}.loss_minus")
        fd_from_raw[name] = (loss_plus - loss_minus) / (2.0 * h)
    rel = {name: _relative_error(ad[name], fd_from_raw[name]) for name in PARAMS}
    rank_ad = _ranking(ad)
    rank_fd = _ranking(fd_from_raw)

    baseline = raw["baseline"]
    _exact_keys(baseline, ("fx", "cd", "r_over_l"), "baseline")
    fx = _real(baseline["fx"], "baseline.fx")
    cd = _real(baseline["cd"], "baseline.cd")
    r_over_l = _real(baseline["r_over_l"], "baseline.r_over_l")
    cfg = raw["config"]
    rho0 = _real(cfg["rho0"], "config.rho0")
    u_in = _real(cfg["u_in"], "config.u_in")
    length = _real(cfg["L"], "config.L")
    cd_recomputed = fx / (0.5 * rho0 * u_in**2 * math.pi * 2.0 * r_over_l * length * length)

    return {
        "ad_repeat_exact": ad == ad2,
        "fd_recompute_exact": _param_map(results["fd_grads"], "fd_grads") == fd_from_raw,
        "relative_errors_recompute_exact": _param_map(results["relative_errors"], "relative_errors") == rel,
        "baseline_normalization_exact": _real(results["baseline"]["cd"], "results.baseline.cd") == cd
        and cd == cd_recomputed,
        "rankings_recompute_exact": list(results["sensitivity_ranking_ad"]) == rank_ad
        and list(results["sensitivity_ranking_fd"]) == rank_fd,
        "ad_fd_rankings_exact": rank_ad == rank_fd,
        "ad_fd_within_limit": all(value <= AD_FD_REL_LIMIT for value in rel.values()),
        "all_gradients_finite": all(math.isfinite(value) for value in (*ad.values(), *ad2.values(), *fd_from_raw.values())),
        "archived_within_tolerance": results["archived_comparison"].get("status") != "compared"
        or bool(results["archived_comparison"].get("within_absolute_tolerance")),
        "archived_rankings_exact": results["archived_comparison"].get("status") != "compared"
        or bool(results["archived_comparison"].get("rankings_exact")),
    }


def validate_evidence(
    raw: Mapping[str, Any],
    results: Mapping[str, Any],
    *,
    expected_config: Mapping[str, Any] | None = None,
    require_archived: bool = True,
    expected_source: str | None = None,
) -> dict[str, bool]:
    """Validate raw and derived evidence; raise GateError on the first defect."""
    _exact_keys(
        raw,
        ("schema", "source_commit", "script_sha256", "config", "theta0", "baseline", "ad", "fd"),
        "raw",
    )
    _exact_keys(
        results,
        (
            "schema",
            "source_commit",
            "script_sha256",
            "raw_audit_sha256",
            "config",
            "theta0",
            "baseline",
            "ad_grads",
            "ad_grads_repeat",
            "fd_grads",
            "relative_errors",
            "sensitivity_ranking_ad",
            "sensitivity_ranking_fd",
            "thresholds",
            "archived_comparison",
            "checks",
            "overall_pass",
        ),
        "results",
    )
    _close_exact(raw["schema"], RAW_SCHEMA, "raw.schema")
    _close_exact(results["schema"], RESULT_SCHEMA, "results.schema")
    script_sha = _sha256_file(Path(__file__))
    _close_exact(raw["script_sha256"], script_sha, "raw.script_sha256")
    _close_exact(results["script_sha256"], script_sha, "results.script_sha256")
    _close_exact(results["raw_audit_sha256"], _sha256_bytes(_canonical_bytes(raw)), "results.raw_audit_sha256")
    _close_exact(raw["source_commit"], results["source_commit"], "source_commit")
    if expected_source is not None:
        _close_exact(results["source_commit"], expected_source, "expected_source")
    if not isinstance(results["source_commit"], str) or len(results["source_commit"]) != 40:
        raise GateError("source_commit must be a 40-character commit id")
    int(results["source_commit"], 16)

    _close_exact(raw["config"], results["config"], "config")
    if expected_config is not None:
        allowed_config_keys = set(expected_config) | {"torch_num_threads", "torch_version"}
        _exact_keys(raw["config"], allowed_config_keys, "config")
        for key, value in expected_config.items():
            _close_exact(raw["config"][key], value, f"config.{key}")
    _close_exact(_param_map(raw["theta0"], "theta0"), _param_map(results["theta0"], "theta0"), "theta0")
    _close_exact(raw["baseline"], results["baseline"], "baseline")
    _close_exact(
        raw["ad"]["pass1"], results["ad_grads"], "ad_grads"
    )
    _close_exact(raw["ad"]["pass2"], results["ad_grads_repeat"], "ad_grads_repeat")
    _close_exact(
        results["thresholds"],
        {"ad_fd_rel": AD_FD_REL_LIMIT, "ad_repeat_atol": 0.0, "ad_repeat_rtol": 0.0},
        "thresholds",
    )

    checks = _derive_checks(raw, results)
    _close_exact(results["checks"], checks, "checks")
    if not isinstance(results["overall_pass"], bool):
        raise GateError("overall_pass must be boolean")
    _close_exact(results["overall_pass"], all(checks.values()), "overall_pass")
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise GateError(f"numerical checks failed: {failed}")

    archived = results["archived_comparison"]
    if require_archived:
        ad = _param_map(raw["ad"]["pass1"], "ad.pass1")
        fd = {
            name: (float(raw["fd"][name]["loss_plus"]) - float(raw["fd"][name]["loss_minus"]))
            / (2.0 * float(raw["fd"][name]["h"]))
            for name in PARAMS
        }
        recomputed_archived = _archived_comparison(
            ad,
            fd,
            raw["baseline"],
            _ranking(ad),
            _ranking(fd),
            float(raw["config"]["L"]),
            int(raw["config"]["n_steps"]),
        )
        _close_exact(archived, recomputed_archived, "archived_comparison")
        _close_exact(archived.get("status"), "compared", "archived_comparison.status")
        _close_exact(archived.get("sha256"), ARCHIVED_SHA256, "archived_comparison.sha256")
        _close_exact(archived.get("within_absolute_tolerance"), True, "archived_comparison.within_absolute_tolerance")
        _close_exact(archived.get("rankings_exact"), True, "archived_comparison.rankings_exact")
        _close_exact(_sha256_file(ARCHIVED_PATH), ARCHIVED_SHA256, "archived file hash")
    else:
        _close_exact(archived.get("status"), "not_applicable", "archived_comparison.status")
    return checks


MUTATION_NAMES = (
    "ad_r_over_l_plus_one",
    "fd_r_over_l_plus_one",
    "stored_relative_error_zero",
    "baseline_cd_nonfinite",
    "ad_appendage_nan",
    "fd_appendage_nan",
    "ad_hull_late_nan",
    "fd_hull_late_nan",
    "ad_ranking_swapped",
    "fd_ranking_swapped",
    "fd_eps_zero",
    "source_commit_changed",
    "script_hash_changed",
    "raw_hash_changed",
    "missing_parameter",
    "boolean_gradient",
)


def _refresh_legacy_summary(raw: Mapping[str, Any], results: dict[str, Any]) -> None:
    ad = raw["ad"]["pass1"]
    for name in PARAMS:
        row = raw["fd"][name]
        fd = (float(row["loss_plus"]) - float(row["loss_minus"])) / (2.0 * float(row["h"]))
        results["relative_errors"][name] = _legacy_relative_error(float(ad[name]), fd)


def apply_mutation(name: str, raw: dict[str, Any], results: dict[str, Any]) -> None:
    if name == "ad_r_over_l_plus_one":
        raw["ad"]["pass1"]["r_over_l"] += 1.0
        raw["ad"]["pass2"]["r_over_l"] += 1.0
        results["ad_grads"]["r_over_l"] += 1.0
        results["ad_grads_repeat"]["r_over_l"] += 1.0
        _refresh_legacy_summary(raw, results)
    elif name == "fd_r_over_l_plus_one":
        raw["fd"]["r_over_l"]["loss_plus"] += 2.0e-4
        results["fd_grads"]["r_over_l"] += 1.0
        _refresh_legacy_summary(raw, results)
    elif name == "stored_relative_error_zero":
        results["relative_errors"]["r_over_l"] = 0.0
    elif name == "baseline_cd_nonfinite":
        raw["baseline"]["cd"] = math.nan
        results["baseline"]["cd"] = math.nan
    elif name == "ad_appendage_nan":
        raw["ad"]["pass1"]["sail_scale"] = math.nan
        raw["ad"]["pass2"]["sail_scale"] = math.nan
        results["ad_grads"]["sail_scale"] = math.nan
        results["ad_grads_repeat"]["sail_scale"] = math.nan
        _refresh_legacy_summary(raw, results)
    elif name == "fd_appendage_nan":
        raw["fd"]["fin_scale"]["loss_plus"] = math.nan
        results["fd_grads"]["fin_scale"] = math.nan
        _refresh_legacy_summary(raw, results)
    elif name == "ad_hull_late_nan":
        raw["ad"]["pass1"]["l_over_d_mult"] = math.nan
        results["ad_grads"]["l_over_d_mult"] = math.nan
        _refresh_legacy_summary(raw, results)
    elif name == "fd_hull_late_nan":
        raw["fd"]["nose_len_mult"]["loss_plus"] = math.nan
        results["fd_grads"]["nose_len_mult"] = math.nan
        _refresh_legacy_summary(raw, results)
    elif name == "ad_ranking_swapped":
        results["sensitivity_ranking_ad"][0], results["sensitivity_ranking_ad"][1] = (
            results["sensitivity_ranking_ad"][1],
            results["sensitivity_ranking_ad"][0],
        )
    elif name == "fd_ranking_swapped":
        results["sensitivity_ranking_fd"][0], results["sensitivity_ranking_fd"][1] = (
            results["sensitivity_ranking_fd"][1],
            results["sensitivity_ranking_fd"][0],
        )
    elif name == "fd_eps_zero":
        results["config"]["fd_eps"] = 0.0
    elif name == "source_commit_changed":
        results["source_commit"] = "0" * 40
    elif name == "script_hash_changed":
        results["script_sha256"] = "0" * 64
    elif name == "raw_hash_changed":
        results["raw_audit_sha256"] = "0" * 64
    elif name == "missing_parameter":
        del results["fd_grads"]["nose_len_mult"]
    elif name == "boolean_gradient":
        results["ad_grads"]["r_over_l"] = True
    else:
        raise ValueError(f"unknown mutation: {name}")


def run_mutations(raw: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated_raw = copy.deepcopy(raw)
        mutated_results = copy.deepcopy(results)
        apply_mutation(name, mutated_raw, mutated_results)
        if name != "raw_hash_changed":
            mutated_results["raw_audit_sha256"] = _sha256_bytes(_canonical_bytes(mutated_raw))
        legacy_raw = _legacy_pass_from_raw(mutated_raw)
        legacy_summary = _legacy_summary_pass(mutated_results)
        try:
            validate_evidence(
                mutated_raw,
                mutated_results,
                expected_config=AUDIT_CONFIG,
                require_archived=True,
            )
            strict = "accept"
            error = ""
        except GateError as exc:
            strict = "reject"
            error = str(exc)
        rows.append(
            {
                "mutation": name,
                "legacy_raw_rule_accept": legacy_raw,
                "legacy_summary_rule_accept": legacy_summary,
                "strict_gate": strict,
                "strict_error": error,
            }
        )
    legacy_false_accepts = sum(row["legacy_raw_rule_accept"] for row in rows)
    summary_false_accepts = sum(row["legacy_summary_rule_accept"] for row in rows)
    strict_rejects = sum(row["strict_gate"] == "reject" for row in rows)
    return {
        "schema": "suboff-m36124-adversarial-mutations/v1",
        "predeclared_mutations": list(MUTATION_NAMES),
        "rows": rows,
        "summary": {
            "mutation_count": len(rows),
            "legacy_raw_rule_false_accepts": legacy_false_accepts,
            "legacy_summary_rule_false_accepts": summary_false_accepts,
            "strict_gate_rejects": strict_rejects,
            "legacy_threshold": LEGACY_REL_LIMIT,
            "strict_ad_fd_threshold": AD_FD_REL_LIMIT,
        },
    }


def _write_report(path: Path, raw: Mapping[str, Any], results: Mapping[str, Any]) -> None:
    mutations = run_mutations(raw, results)
    _write_json(path.with_name("mutations.json"), mutations)
    lines = [
        "# Independent audit of the archived SUBOFF AD sensitivity evidence",
        "",
        "## 1. Case and configuration",
        "",
        "The case is the bare-hull SUBOFF drag coefficient from rest on the small structured grid. "
        "Seven geometry axes are differentiated. The audit uses the real solver, not a surrogate.",
        "",
        "| field | value |",
        "|---|---:|",
        f"| L | {raw['config']['L']} |",
        f"| steps | {raw['config']['n_steps']} |",
        f"| dtype | {raw['config']['dtype']} |",
        f"| solver | {raw['config']['solver']} |",
        f"| Re | {raw['config']['re']} |",
        f"| inlet speed | {raw['config']['u_in']} |",
        f"| FD absolute step | {raw['config']['fd_eps']} |",
        "",
        "## 2. Method",
        "",
        "A baseline rollout supplies the drag normalisation and two independent AD backward passes. "
        "For every axis, fresh positive and negative geometries are rolled out under `no_grad`; the "
        "central difference is recomputed from those raw losses. The strict gate checks finite values, "
        "exact repeated AD, FD recomputation, drag normalisation, rankings, configuration, hashes and "
        "the frozen archived result.",
        "",
        "## 3. Results",
        "",
        "| parameter | AD pass 1 | AD pass 2 | FD from raw losses | relative error |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in PARAMS:
        lines.append(
            f"| {name} | {results['ad_grads'][name]:.17g} | {results['ad_grads_repeat'][name]:.17g} | "
            f"{results['fd_grads'][name]:.17g} | {results['relative_errors'][name]:.17g} |"
        )
    summary = mutations["summary"]
    lines.extend(
        [
            "",
            f"Baseline Cd: `{results['baseline']['cd']:.17g}`. Maximum AD/FD relative error: "
            f"`{max(results['relative_errors'].values()):.17g}` against the predeclared `1e-3` limit. "
            f"The independent rerun differs from the frozen archive by at most "
            f"`{results['archived_comparison'].get('max_abs_difference', float('nan')):.17g}` in absolute value; "
            "the separate legacy-script reproduction is required to be bit-exact.",
            "",
            "## 4. Adversarial evidence check",
            "",
            f"The historical raw-value 5% rule accepted `{summary['legacy_raw_rule_false_accepts']}/"
            f"{summary['mutation_count']}` predeclared corruptions. The historical stored-summary rule "
            f"accepted `{summary['legacy_summary_rule_false_accepts']}/{summary['mutation_count']}`. "
            f"The strict gate rejected `{summary['strict_gate_rejects']}/{summary['mutation_count']}`.",
            "",
        ]
    )
    legacy_path = path.with_name("legacy_reproduction.json")
    if legacy_path.is_file():
        legacy = _read_json(legacy_path)
        lines.extend(
            [
                f"The separate legacy-script reproduction is bit-exact against the frozen archive: "
                f"`{legacy['comparison']['exact']}`, maximum absolute difference "
                f"`{legacy['comparison']['max_abs_difference']:.17g}`.",
                "",
            ]
        )
    lines.extend(
        [
            "## 5. Limits",
            "",
            "This is a small-grid startup-transient gradient audit. It does not establish steady SUBOFF "
            "resistance accuracy or an engineering optimisation priority. Hashes detect accidental or "
            "single-artifact tampering; authenticity still requires an externally trusted run anchor. "
            "The result is pending independent review and does not replace professional engineering review.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            f"PYTHONPATH=src python {Path(__file__).relative_to(REPO_ROOT)} run --L {raw['config']['L']} "
            f"--steps {raw['config']['n_steps']} --threads {raw['config']['torch_num_threads']} "
            f"--out-dir {path.parent}",
            f"PYTHONPATH=src python {Path(__file__).relative_to(REPO_ROOT)} check --raw {path.parent / 'raw_audit.json'} "
            f"--results {path.parent / 'results.json'}",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the real solver audit")
    run.add_argument("--L", type=float, default=12.0)
    run.add_argument("--steps", type=int, default=50)
    run.add_argument("--fd-eps", type=float, default=1.0e-4)
    run.add_argument("--threads", type=int, default=None)
    run.add_argument("--out-dir", type=Path, required=True)
    check = sub.add_parser("check", help="strictly validate raw and derived evidence")
    check.add_argument("--raw", type=Path, required=True)
    check.add_argument("--results", type=Path, required=True)
    check.add_argument("--expected-source", default=None)
    check.add_argument("--smoke", action="store_true", help="validate a non-archived smoke configuration")
    mutations = sub.add_parser("mutations", help="rerun the predeclared adversarial mutations")
    mutations.add_argument("--raw", type=Path, required=True)
    mutations.add_argument("--results", type=Path, required=True)
    mutations.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "run":
        raw, results = run_experiment(
            args.out_dir, L=args.L, steps=args.steps, fd_eps=args.fd_eps, threads=args.threads
        )
        print(json.dumps({"overall_pass": results["overall_pass"], "out_dir": str(args.out_dir)}, indent=2))
        return 0 if results["overall_pass"] else 1
    if args.command == "check":
        raw = _read_json(args.raw)
        results = _read_json(args.results)
        expected = dict(raw["config"]) if args.smoke else AUDIT_CONFIG
        checks = validate_evidence(
            raw,
            results,
            expected_config=expected,
            require_archived=not args.smoke,
            expected_source=args.expected_source,
        )
        print(json.dumps({"overall_pass": True, "checks": checks}, indent=2))
        return 0
    raw = _read_json(args.raw)
    results = _read_json(args.results)
    report = run_mutations(raw, results)
    _write_json(args.out, report)
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["strict_gate_rejects"] == len(MUTATION_NAMES) else 1


if __name__ == "__main__":
    raise SystemExit(main())

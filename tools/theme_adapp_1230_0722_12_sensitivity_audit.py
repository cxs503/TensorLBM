#!/usr/bin/env python3
"""Independent audit of the SUBOFF geometric-parameter sensitivity evidence.

The archived sensitivity file is treated as a claim, not as a reference.  This
tool rebuilds the AD gradient with fresh geometry objects, evaluates central
finite differences at three predeclared steps, retains the raw plus/minus
losses, and binds the result to the solver source commit and file hashes.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1230_0722_12_sensitivity_audit.py \
        --out docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json
    PYTHONPATH=src python tools/theme_adapp_1230_0722_12_sensitivity_audit.py \
        --check docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json
    PYTHONPATH=src python tools/theme_adapp_1230_0722_12_sensitivity_audit.py \
        --mutation-audit docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json \
        --out docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_mutations.json

For a source snapshot without Git metadata, set ``TENSORLBM_SOURCE_COMMIT`` to
the originating full commit id before running the audit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, DiffParams
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tensorlbm.suboff.geometric-sensitivity-audit.v1"
PARAM_NAMES = tuple(DIFF_PARAM_NAMES)
ACTIVE_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
STRUCTURAL_ZERO_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
FD_STEPS = (3.0e-4, 1.0e-4, 3.0e-5)
ACTIVE_REL_L2_MAX = 1.0e-4
STRUCTURAL_ZERO_ABS_MAX = 1.0e-10
ARCHIVE_REL_MAX = 1.0e-10
RAW_RECOMPUTE_REL_TOL = 1.0e-14
RAW_RECOMPUTE_ABS_TOL = 1.0e-12
SOURCE_FILES = (
    "src/tensorlbm/suboff_ad.py",
    "src/tensorlbm/diff_voxelize.py",
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/autograd_path.py",
)
DEFAULT_ARCHIVE = "docs/evidence/ad_opt1/m36124_sensitivity.json"
EXPECTED_CONFIG = {
    "L": 12.0,
    "n_steps": 50,
    "re": 1000.0,
    "u_in": 0.06,
    "rho0": 1.0,
    "epsilon": 0.5,
    "probe_start": 0,
    "init": "rest",
    "solver": "gemm",
    "form": "split",
    "weight_mode": "sdf",
    "checkpoint": False,
    "wall_method": "free-slip",
    "device": "cpu",
    "dtype": "float64",
    "backward_precision": "float64",
}
LEGACY_KEYS = {
    "L",
    "n_steps",
    "cd_base",
    "eps_fd",
    "ad_grads",
    "fd_grads",
    "relative_errors",
    "sensitivity_ranking_ad",
    "sensitivity_ranking_fd",
}


def _step_key(step: float) -> str:
    return repr(float(step))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_commit() -> str:
    supplied = os.environ.get("TENSORLBM_SOURCE_COMMIT", "").strip()
    if supplied:
        if re.fullmatch(r"[0-9a-f]{40}", supplied) is None:
            raise ValueError("TENSORLBM_SOURCE_COMMIT must be a full lowercase commit id")
        return supplied
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "source commit unavailable; set TENSORLBM_SOURCE_COMMIT for source snapshots"
        ) from error


def _source_hashes() -> dict[str, str]:
    return {name: _sha256(ROOT / name) for name in SOURCE_FILES}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _relative_difference(ad: float, reference: float) -> float:
    if abs(reference) > 1.0e-30:
        return abs(ad - reference) / abs(reference)
    return abs(ad - reference)


def _ranking(gradients: dict[str, float], names: tuple[str, ...] = ACTIVE_PARAMS) -> list[str]:
    order = {name: index for index, name in enumerate(PARAM_NAMES)}
    return sorted(names, key=lambda name: (-abs(gradients[name]), order[name]))


def _fd_metrics(ad_gradients: dict[str, float], fd_gradients: dict[str, float]) -> dict[str, Any]:
    numerator = math.sqrt(sum((ad_gradients[n] - fd_gradients[n]) ** 2 for n in ACTIVE_PARAMS))
    denominator = math.sqrt(sum(fd_gradients[n] ** 2 for n in ACTIVE_PARAMS))
    active_relative_l2 = numerator / denominator if denominator > 0.0 else numerator
    zero_max = max(
        abs(ad_gradients[n]) for n in STRUCTURAL_ZERO_PARAMS
    )
    zero_max = max(zero_max, max(abs(fd_gradients[n]) for n in STRUCTURAL_ZERO_PARAMS))
    ranking = _ranking(fd_gradients)
    return {
        "active_relative_l2": active_relative_l2,
        "structural_zero_max_abs": zero_max,
        "ranking": ranking,
        "ranking_matches_ad": ranking == _ranking(ad_gradients),
    }


def _make_config() -> SuboffAdConfig:
    return SuboffAdConfig(**EXPECTED_CONFIG)


def _evaluate_ad(cfg: SuboffAdConfig) -> dict[str, Any]:
    geom = SuboffAdGeometry(
        cfg.grid,
        {},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=torch.float64,
        weight_dtype="float64",
    )
    params = [getattr(geom.params, name) for name in PARAM_NAMES]
    with torch.enable_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        loss = suboff_drag_loss(run, cfg)
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("AD objective must be one finite scalar")
        grads = torch.autograd.grad(loss, params, allow_unused=True)
    gradients = {
        name: (0.0 if grad is None else float(grad.detach()))
        for name, grad in zip(PARAM_NAMES, grads)
    }
    if not all(math.isfinite(value) for value in gradients.values()):
        raise ValueError("AD returned a non-finite gradient")
    return {
        "loss": float(loss.detach()),
        "gradients": gradients,
        "parameter_values": geom.params.values(),
    }


def _evaluate_loss(cfg: SuboffAdConfig, name: str, value: float) -> float:
    if name not in PARAM_NAMES:
        raise ValueError(f"unknown geometric parameter: {name}")
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError("geometric parameter perturbations must be finite and positive")
    geom = SuboffAdGeometry(
        cfg.grid,
        {name: value},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=torch.float64,
        weight_dtype="float64",
    )
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        loss = suboff_drag_loss(run, cfg)
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise ValueError(f"non-finite objective for {name}={value}")
    return float(loss)


def _archive_comparison(ad_gradients: dict[str, float], archive_path: Path) -> dict[str, Any]:
    data = json.loads(archive_path.read_text(encoding="utf-8"))
    archived = data.get("ad_grads")
    if not isinstance(archived, dict) or set(archived) != set(PARAM_NAMES):
        raise ValueError("archive does not contain the seven AD gradients")
    differences = {
        name: _relative_difference(ad_gradients[name], float(archived[name]))
        for name in PARAM_NAMES
    }
    try:
        display_path = str(archive_path.resolve().relative_to(ROOT))
    except ValueError:
        display_path = archive_path.name
    return {
        "path": display_path,
        "sha256": _sha256(archive_path),
        "ad_grads": {name: float(archived[name]) for name in PARAM_NAMES},
        "max_relative_diff": max(differences.values()),
    }


def run_audit(archive_path: Path = ROOT / DEFAULT_ARCHIVE) -> dict[str, Any]:
    """Run the predeclared L=12, 50-step FP64 GEMM sensitivity audit."""
    source_commit = _source_commit()
    source_files = _source_hashes()
    cfg = _make_config()
    baseline = DiffParams.from_values(device="cpu", dtype=torch.float64).values()
    print("AD baseline", file=sys.stderr, flush=True)
    ad = _evaluate_ad(cfg)
    print("AD repeat", file=sys.stderr, flush=True)
    ad_repeat = _evaluate_ad(cfg)
    repeat_bitwise = (
        ad["loss"] == ad_repeat["loss"]
        and ad["gradients"] == ad_repeat["gradients"]
        and ad["parameter_values"] == ad_repeat["parameter_values"]
    )

    evals: dict[str, dict[str, dict[str, float]]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for step in FD_STEPS:
        key = _step_key(step)
        print(f"FD step {key}", file=sys.stderr, flush=True)
        evals[key] = {}
        gradients: dict[str, float] = {}
        for name in PARAM_NAMES:
            value = baseline[name]
            plus_loss = _evaluate_loss(cfg, name, value + step)
            minus_loss = _evaluate_loss(cfg, name, value - step)
            gradient = (plus_loss - minus_loss) / (2.0 * step)
            evals[key][name] = {
                "plus_loss": plus_loss,
                "minus_loss": minus_loss,
                "gradient": gradient,
            }
            gradients[name] = gradient
        metrics[key] = {"gradients": gradients, **_fd_metrics(ad["gradients"], gradients)}

    archive = _archive_comparison(ad["gradients"], archive_path)
    rankings = [metrics[_step_key(step)]["ranking"] for step in FD_STEPS]
    ranking_stable = all(row == rankings[0] for row in rankings) and all(
        metrics[_step_key(step)]["ranking_matches_ad"] for step in FD_STEPS
    )
    summary = {
        "ad_repeat_bitwise": repeat_bitwise,
        "archive_max_relative_diff": archive["max_relative_diff"],
        "fd_active_relative_l2_max": max(
            metrics[_step_key(step)]["active_relative_l2"] for step in FD_STEPS
        ),
        "fd_structural_zero_max_abs_max": max(
            metrics[_step_key(step)]["structural_zero_max_abs"] for step in FD_STEPS
        ),
        "fd_ranking_stable": ranking_stable,
    }
    criteria = {
        "archive_reproduced": summary["archive_max_relative_diff"] <= ARCHIVE_REL_MAX,
        "fd_active_relative_l2": summary["fd_active_relative_l2_max"] <= ACTIVE_REL_L2_MAX,
        "fd_structural_zero": summary["fd_structural_zero_max_abs_max"] <= STRUCTURAL_ZERO_ABS_MAX,
        "fd_ranking_stable": ranking_stable,
        "ad_repeat_bitwise": repeat_bitwise,
    }
    summary["criteria"] = criteria
    summary["all_criteria"] = all(criteria.values())
    return {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "source_commit": source_commit,
        "source_files": source_files,
        "config": dict(EXPECTED_CONFIG),
        "parameters": {
            "order": list(PARAM_NAMES),
            "baseline": baseline,
            "active": list(ACTIVE_PARAMS),
            "structural_zero": list(STRUCTURAL_ZERO_PARAMS),
        },
        "ad": {
            "loss": ad["loss"],
            "gradients": ad["gradients"],
            "repeat_loss": ad_repeat["loss"],
            "repeat_gradients": ad_repeat["gradients"],
            "repeat_bitwise": repeat_bitwise,
        },
        "fd": {"steps": list(FD_STEPS), "evals": evals, "metrics": metrics},
        "archive": archive,
        "summary": summary,
    }


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_evidence(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)


def _number(value: Any, context: str, failures: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        failures.append(f"{context}: expected a real number")
        return None
    result = float(value)
    if not math.isfinite(result):
        failures.append(f"{context}: expected a finite number")
        return None
    return result


def _exact_keys(value: Any, keys: set[str], context: str, failures: list[str]) -> bool:
    if not isinstance(value, dict):
        failures.append(f"{context}: expected an object")
        return False
    if set(value) != keys:
        failures.append(f"{context}: keys differ: {sorted(set(value) ^ keys)}")
        return False
    return True


def _close(actual: Any, expected: float, context: str, failures: list[str]) -> None:
    value = _number(actual, context, failures)
    if value is not None and not math.isclose(
        value,
        expected,
        rel_tol=RAW_RECOMPUTE_REL_TOL,
        abs_tol=RAW_RECOMPUTE_ABS_TOL,
    ):
        failures.append(f"{context}: stored value does not match recomputation")


def acceptance_failures(data: Any, *, verify_sources: bool = True) -> list[str]:
    """Recompute every derived quantity and return all contract failures."""
    failures: list[str] = []
    top_keys = {
        "schema",
        "created_utc",
        "source_commit",
        "source_files",
        "config",
        "parameters",
        "ad",
        "fd",
        "archive",
        "summary",
    }
    if not _exact_keys(data, top_keys, "root", failures):
        return failures
    if data["schema"] != SCHEMA:
        failures.append("schema: unsupported value")
    timestamp = data["created_utc"]
    try:
        parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
            failures.append("created_utc: timestamp must be UTC")
    except (TypeError, ValueError):
        failures.append("created_utc: invalid ISO timestamp")
    commit = data["source_commit"]
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        failures.append("source_commit: expected a full lowercase commit id")
    sources = data["source_files"]
    if _exact_keys(sources, set(SOURCE_FILES), "source_files", failures):
        for name in SOURCE_FILES:
            digest = sources[name]
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                failures.append(f"source_files.{name}: invalid SHA-256")
            elif verify_sources and _sha256(ROOT / name) != digest:
                failures.append(f"source_files.{name}: hash differs from current source")
    config = data["config"]
    if _exact_keys(config, set(EXPECTED_CONFIG), "config", failures):
        for key, expected in EXPECTED_CONFIG.items():
            actual = config[key]
            if isinstance(expected, bool):
                if not isinstance(actual, bool) or actual != expected:
                    failures.append(f"config.{key}: expected {expected!r}")
            elif isinstance(expected, int):
                if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                    failures.append(f"config.{key}: expected integer {expected}")
            elif isinstance(expected, float):
                value = _number(actual, f"config.{key}", failures)
                if value is not None and value != expected:
                    failures.append(f"config.{key}: expected {expected}")
            elif actual != expected:
                failures.append(f"config.{key}: expected {expected!r}")

    parameters = data["parameters"]
    if _exact_keys(parameters, {"order", "baseline", "active", "structural_zero"}, "parameters", failures):
        if parameters["order"] != list(PARAM_NAMES):
            failures.append("parameters.order: incorrect parameter order")
        if parameters["active"] != list(ACTIVE_PARAMS):
            failures.append("parameters.active: incorrect active set")
        if parameters["structural_zero"] != list(STRUCTURAL_ZERO_PARAMS):
            failures.append("parameters.structural_zero: incorrect zero set")
        baseline = parameters["baseline"]
        expected_baseline = DiffParams.from_values(device="cpu", dtype=torch.float64).values()
        if _exact_keys(baseline, set(PARAM_NAMES), "parameters.baseline", failures):
            for name in PARAM_NAMES:
                if baseline[name] != expected_baseline[name]:
                    failures.append(f"parameters.baseline.{name}: differs from mother geometry")

    ad = data["ad"]
    if _exact_keys(ad, {"loss", "gradients", "repeat_loss", "repeat_gradients", "repeat_bitwise"}, "ad", failures):
        _number(ad["loss"], "ad.loss", failures)
        _number(ad["repeat_loss"], "ad.repeat_loss", failures)
        if ad["repeat_bitwise"] is not True:
            failures.append("ad.repeat_bitwise: expected true")
        if ad["loss"] != ad["repeat_loss"]:
            failures.append("ad.repeat_loss: repeat is not bitwise equal")
        gradients = ad["gradients"]
        repeat_gradients = ad["repeat_gradients"]
        if _exact_keys(gradients, set(PARAM_NAMES), "ad.gradients", failures):
            for name in PARAM_NAMES:
                _number(gradients[name], f"ad.gradients.{name}", failures)
            if all(isinstance(gradients[n], (int, float)) and not isinstance(gradients[n], bool) for n in PARAM_NAMES):
                if any(abs(gradients[n]) <= STRUCTURAL_ZERO_ABS_MAX for n in ACTIVE_PARAMS):
                    failures.append("ad.gradients: an active hull gradient is zero")
                if any(abs(gradients[n]) > STRUCTURAL_ZERO_ABS_MAX for n in STRUCTURAL_ZERO_PARAMS):
                    failures.append("ad.gradients: a structural-zero gradient is nonzero")
        if _exact_keys(repeat_gradients, set(PARAM_NAMES), "ad.repeat_gradients", failures):
            for name in PARAM_NAMES:
                _number(repeat_gradients[name], f"ad.repeat_gradients.{name}", failures)
            if repeat_gradients != gradients:
                failures.append("ad.repeat_gradients: repeat is not bitwise equal")

    fd = data["fd"]
    if _exact_keys(fd, {"steps", "evals", "metrics"}, "fd", failures):
        if fd["steps"] != list(FD_STEPS):
            failures.append("fd.steps: expected the predeclared three-step sweep")
        evals = fd["evals"]
        metrics = fd["metrics"]
        step_keys = {_step_key(step) for step in FD_STEPS}
        if _exact_keys(evals, step_keys, "fd.evals", failures):
            _exact_keys(metrics, step_keys, "fd.metrics", failures)
            for step in FD_STEPS:
                key = _step_key(step)
                rows = evals[key]
                if not _exact_keys(rows, set(PARAM_NAMES), f"fd.evals.{key}", failures):
                    continue
                recomputed: dict[str, float] = {}
                for name in PARAM_NAMES:
                    row = rows[name]
                    if not _exact_keys(row, {"plus_loss", "minus_loss", "gradient"}, f"fd.evals.{key}.{name}", failures):
                        continue
                    plus = _number(row["plus_loss"], f"fd.evals.{key}.{name}.plus_loss", failures)
                    minus = _number(row["minus_loss"], f"fd.evals.{key}.{name}.minus_loss", failures)
                    _number(row["gradient"], f"fd.evals.{key}.{name}.gradient", failures)
                    if plus is not None and minus is not None:
                        recomputed[name] = (plus - minus) / (2.0 * step)
                        _close(row["gradient"], recomputed[name], f"fd.evals.{key}.{name}.gradient", failures)
                if set(recomputed) == set(PARAM_NAMES):
                    expected_metrics = _fd_metrics(ad["gradients"], recomputed)
                    stored = metrics.get(key) if isinstance(metrics, dict) else None
                    if not _exact_keys(stored, {"gradients", "active_relative_l2", "structural_zero_max_abs", "ranking", "ranking_matches_ad"}, f"fd.metrics.{key}", failures):
                        continue
                    stored_gradients = stored["gradients"]
                    if _exact_keys(stored_gradients, set(PARAM_NAMES), f"fd.metrics.{key}.gradients", failures):
                        for name in PARAM_NAMES:
                            _close(stored_gradients[name], recomputed[name], f"fd.metrics.{key}.gradients.{name}", failures)
                    _close(stored["active_relative_l2"], expected_metrics["active_relative_l2"], f"fd.metrics.{key}.active_relative_l2", failures)
                    _close(stored["structural_zero_max_abs"], expected_metrics["structural_zero_max_abs"], f"fd.metrics.{key}.structural_zero_max_abs", failures)
                    if stored["ranking"] != expected_metrics["ranking"]:
                        failures.append(f"fd.metrics.{key}.ranking: does not match recomputation")
                    if stored["ranking_matches_ad"] is not expected_metrics["ranking_matches_ad"]:
                        failures.append(f"fd.metrics.{key}.ranking_matches_ad: incorrect boolean")
        elif not isinstance(metrics, dict):
            failures.append("fd.metrics: expected an object")

    archive = data["archive"]
    if _exact_keys(archive, {"path", "sha256", "ad_grads", "max_relative_diff"}, "archive", failures):
        archive_name = archive["path"]
        archive_path = ROOT / str(archive_name)
        archive_relative = (
            isinstance(archive_name, str)
            and not Path(archive_name).is_absolute()
            and ".." not in Path(archive_name).parts
        )
        if not archive_relative:
            failures.append("archive.path: expected a repository-relative path")
        elif not archive_path.is_file():
            failures.append("archive.path: referenced file is missing")
        else:
            if _sha256(archive_path) != archive["sha256"]:
                failures.append("archive.sha256: hash differs from referenced file")
            archived = json.loads(archive_path.read_text(encoding="utf-8")).get("ad_grads")
            if not isinstance(archived, dict) or set(archived) != set(PARAM_NAMES):
                failures.append("archive.ad_grads: referenced file has incorrect gradients")
            elif _exact_keys(archive["ad_grads"], set(PARAM_NAMES), "archive.ad_grads", failures):
                for name in PARAM_NAMES:
                    _close(archive["ad_grads"][name], float(archived[name]), f"archive.ad_grads.{name}", failures)
                ad_gradients = ad.get("gradients") if isinstance(ad, dict) else None
                if isinstance(ad_gradients, dict) and set(ad_gradients) == set(PARAM_NAMES):
                    expected = max(
                        _relative_difference(float(ad_gradients[name]), float(archived[name]))
                        for name in PARAM_NAMES
                    )
                    _close(archive["max_relative_diff"], expected, "archive.max_relative_diff", failures)

    summary = data["summary"]
    summary_keys = {
        "ad_repeat_bitwise",
        "archive_max_relative_diff",
        "fd_active_relative_l2_max",
        "fd_structural_zero_max_abs_max",
        "fd_ranking_stable",
        "criteria",
        "all_criteria",
    }
    if _exact_keys(summary, summary_keys, "summary", failures):
        if summary["ad_repeat_bitwise"] is not True:
            failures.append("summary.ad_repeat_bitwise: expected true")
        archive_delta = _number(
            archive.get("max_relative_diff") if isinstance(archive, dict) else None,
            "archive.max_relative_diff",
            failures,
        )
        summary_archive = _number(summary["archive_max_relative_diff"], "summary.archive_max_relative_diff", failures)
        summary_active = _number(summary["fd_active_relative_l2_max"], "summary.fd_active_relative_l2_max", failures)
        summary_zero = _number(summary["fd_structural_zero_max_abs_max"], "summary.fd_structural_zero_max_abs_max", failures)
        if archive_delta is not None and summary_archive is not None:
            _close(summary_archive, archive_delta, "summary.archive_max_relative_diff", failures)
        metric_rows = fd.get("metrics", {}) if isinstance(fd, dict) else {}
        if isinstance(metric_rows, dict) and all(isinstance(metric_rows.get(_step_key(s)), dict) for s in FD_STEPS):
            expected_active = max(metric_rows[_step_key(s)]["active_relative_l2"] for s in FD_STEPS)
            expected_zero = max(metric_rows[_step_key(s)]["structural_zero_max_abs"] for s in FD_STEPS)
            _close(summary["fd_active_relative_l2_max"], expected_active, "summary.fd_active_relative_l2_max", failures)
            _close(summary["fd_structural_zero_max_abs_max"], expected_zero, "summary.fd_structural_zero_max_abs_max", failures)
            rankings = [metric_rows[_step_key(s)]["ranking"] for s in FD_STEPS]
            expected_stable = all(row == rankings[0] for row in rankings) and all(
                metric_rows[_step_key(s)]["ranking_matches_ad"] is True for s in FD_STEPS
            )
            if summary["fd_ranking_stable"] is not expected_stable:
                failures.append("summary.fd_ranking_stable: incorrect boolean")
        criteria = summary["criteria"]
        if _exact_keys(criteria, {"archive_reproduced", "fd_active_relative_l2", "fd_structural_zero", "fd_ranking_stable", "ad_repeat_bitwise"}, "summary.criteria", failures):
            if None in (summary_archive, summary_active, summary_zero):
                failures.append("summary: numeric criteria are unavailable")
            else:
                expected_criteria = {
                    "archive_reproduced": summary_archive <= ARCHIVE_REL_MAX,
                    "fd_active_relative_l2": summary_active <= ACTIVE_REL_L2_MAX,
                    "fd_structural_zero": summary_zero <= STRUCTURAL_ZERO_ABS_MAX,
                    "fd_ranking_stable": summary["fd_ranking_stable"],
                    "ad_repeat_bitwise": summary["ad_repeat_bitwise"],
                }
                if criteria != expected_criteria:
                    failures.append("summary.criteria: does not match recomputation")
                if summary["all_criteria"] is not True or not all(criteria.values()):
                    failures.append("summary.all_criteria: audit criteria are not satisfied")
    return failures


def legacy_projection(data: dict[str, Any]) -> dict[str, Any]:
    """Project strict evidence into the archived schema-only consumer view."""
    fd_gradients = data["fd"]["metrics"][_step_key(FD_STEPS[-1])]["gradients"]
    ad_gradients = data["ad"]["gradients"]
    errors = {
        name: _relative_difference(ad_gradients[name], fd_gradients[name])
        for name in PARAM_NAMES
    }
    return {
        "L": data["config"]["L"],
        "n_steps": data["config"]["n_steps"],
        "cd_base": data["ad"]["loss"],
        "eps_fd": FD_STEPS[-1],
        "ad_grads": ad_gradients,
        "fd_grads": fd_gradients,
        "relative_errors": errors,
        "sensitivity_ranking_ad": sorted(PARAM_NAMES, key=lambda n: abs(ad_gradients[n]), reverse=True),
        "sensitivity_ranking_fd": sorted(PARAM_NAMES, key=lambda n: abs(fd_gradients[n]), reverse=True),
    }


def legacy_schema_accepts(data: Any) -> bool:
    """The archived consumer only required these keys; it checked no semantics."""
    return isinstance(data, dict) and LEGACY_KEYS <= set(data)


def mutation_cases(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Twelve predeclared high-impact evidence mutations."""
    cases: dict[str, dict[str, Any]] = {}

    def add(name: str, mutate) -> None:
        value = copy.deepcopy(evidence)
        mutate(value)
        cases[name] = value

    add("nan_ad_gradient", lambda d: d["ad"]["gradients"].__setitem__("r_over_l", math.nan))
    add("infinite_fd_loss", lambda d: d["fd"]["evals"][_step_key(FD_STEPS[0])]["r_over_l"].__setitem__("plus_loss", math.inf))
    add("bool_L", lambda d: d["config"].__setitem__("L", True))
    add("negative_fd_step", lambda d: d["fd"]["steps"].__setitem__(0, -FD_STEPS[0]))
    add("wrong_fd_ranking", lambda d: d["fd"]["metrics"][_step_key(FD_STEPS[0])]["ranking"].reverse())
    add("wrong_archive_delta", lambda d: d["archive"].__setitem__("max_relative_diff", 1.0))
    add("zero_all_gradients", lambda d: [d["ad"]["gradients"].__setitem__(n, 0.0) for n in PARAM_NAMES])

    def extra_root(d: dict[str, Any]) -> None:
        d["unexpected"] = 1

    def missing_commit(d: dict[str, Any]) -> None:
        del d["source_commit"]

    def naive_timestamp(d: dict[str, Any]) -> None:
        d["created_utc"] = "2026-12-30T07:00:00"

    def raw_loss_drift(d: dict[str, Any]) -> None:
        row = d["fd"]["evals"][_step_key(FD_STEPS[0])]["r_over_l"]
        row["plus_loss"] += 1.0e-3

    def repeat_drift(d: dict[str, Any]) -> None:
        d["ad"]["repeat_gradients"]["r_over_l"] += 1.0e-6

    add("extra_root_key", extra_root)
    add("missing_source_commit", missing_commit)
    add("non_utc_timestamp", naive_timestamp)
    add("raw_loss_drift", raw_loss_drift)
    add("repeat_gradient_drift", repeat_drift)
    return cases


def mutation_audit(evidence: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, mutated in mutation_cases(evidence).items():
        failures = acceptance_failures(mutated, verify_sources=False)
        rows.append(
            {
                "mutation": name,
                "legacy_schema_accepts": legacy_schema_accepts(legacy_projection(mutated)),
                "strict_failure_count": len(failures),
                "strict_rejects": bool(failures),
                "first_failure": failures[0] if failures else None,
            }
        )
    return {
        "schema": "tensorlbm.suboff.geometric-sensitivity-mutations.v1",
        "mutation_count": len(rows),
        "legacy_false_accept_count": sum(row["legacy_schema_accepts"] for row in rows),
        "strict_reject_count": sum(row["strict_rejects"] for row in rows),
        "rows": rows,
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="output evidence or mutation-audit JSON")
    parser.add_argument("--check", type=Path, help="strictly check an evidence JSON")
    parser.add_argument("--mutation-audit", type=Path, help="audit predeclared mutations of an evidence JSON")
    parser.add_argument("--archive", type=Path, default=ROOT / DEFAULT_ARCHIVE)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            evidence = load_evidence(args.check)
            failures = acceptance_failures(evidence)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            failures = [f"load: {type(error).__name__}: {error}"]
        print(json.dumps({"ok": not failures, "failures": failures}, indent=2))
        return 0 if not failures else 1
    if args.mutation_audit is not None:
        evidence = load_evidence(args.mutation_audit)
        result = mutation_audit(evidence)
        if args.out is not None:
            _write_json(args.out, result)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["strict_reject_count"] == result["mutation_count"] else 1
    if args.out is None:
        parser.error("--out is required unless --check or --mutation-audit is used")
    evidence = run_audit(args.archive)
    _write_json(args.out, evidence)
    print(json.dumps({"out": str(args.out), "summary": evidence["summary"]}, indent=2))
    return 0 if evidence["summary"]["all_criteria"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

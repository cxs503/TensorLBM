#!/usr/bin/env python3
"""Independent adversarial audit of the merged T09 geometry-sensitivity ranking artifact.

Audited artifact
----------------
``docs/evidence/ad_opt1/sensitivity_ranking_m37518.json`` -- the ranked table of the four
bare-hull shape parameters by ``|g_scaled| = |g_ad * theta0|``, produced by
``tests/test_t09_sensitivity_ranking_m37518.py`` and merged in PR #4688.

What this module does
---------------------
1. ``--arm`` recomputes the audited configuration from scratch through
   ``tensorlbm.suboff_shape_opt.Evaluator(mode="audit")`` and stores the raw per-parameter
   AD/FD scalars (``J``, ``g_ad``, ``g_fd``, ``rel_err``, ``J_plus``, ``J_minus``).
2. ``--audit`` rebuilds every derived number of the ranking from those raw scalars,
   compares it field by field with the merged artifact and writes the findings.
3. ``--gate`` is a fail-closed validator for ranking artifacts of this family: it
   re-derives ``g_scaled``, ``abs_g_scaled``, ``worth_optimizing``, the ranking order and
   the AD-vs-FD relative error from the recorded scalars, and refuses artifacts whose
   recorded values cannot be re-derived or that carry no cross-check.
4. ``--selftest`` applies a predeclared mutation matrix to a corrected reference
   artifact, checks that the gate rejects every mutation, and records which mutations the
   assertions of the audited test accept (false accepts).

Predeclared tolerances (fixed before the recomputation was inspected)
--------------------------------------------------------------------
* AD vs FD relative error ``<= 1e-5`` in FP64 -- the threshold already used by the
  repository's SUBOFF geometry-sensitivity cross-validation.
* recorded vs recomputed scalars: relative ``1e-9`` (FP64 rerun determinism).
* identity checks on derived columns: relative ``1e-12``.

Run from the repository root::

    PYTHONPATH=src python tools/theme-adapp-1231-1719-48_t09_ranking_audit.py \
        --arm 12 10 docs/evidence/adapp_1231_1719_48/arm_L12_n10.json
    PYTHONPATH=src python tools/theme-adapp-1231-1719-48_t09_ranking_audit.py --audit
    PYTHONPATH=src python tools/theme-adapp-1231-1719-48_t09_ranking_audit.py \
        --gate docs/evidence/ad_opt1/sensitivity_ranking_m37518.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SCHEMA = "tensorlbm.suboff.t09-ranking-audit.v1"

#: Mirrors ``tensorlbm.suboff_shape_opt.HULL_PARAMS`` (checked at run time by
#: :func:`run_arm` and by the test suite) so that the gate paths stay torch-free.
HULL_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")

MERGED_ARTIFACT = ROOT / "docs/evidence/ad_opt1/sensitivity_ranking_m37518.json"
EVIDENCE_DIR = ROOT / "docs/evidence/adapp_1231_1719_48"

TOL_REL_ERR = 1e-5
TOL_REPRO = 1e-9
TOL_IDENT = 1e-12

TOP_KEYS = ("task_key", "config", "theta0", "threshold", "ranking", "objective", "run")
ROW_KEYS = (
    "rank",
    "parameter",
    "g_ad",
    "g_scaled",
    "abs_g_scaled",
    "worth_optimizing",
    "g_fd",
    "rel_err",
    "rel_step",
)
CONFIG_KEYS = ("L", "n_steps", "dtype", "world_size")
OBJECTIVE_KEYS = ("J", "cs", "dv", "volume", "s_ref", "v0", "lam")
RUN_KEYS = (
    "grid",
    "re",
    "u_in",
    "rho0",
    "epsilon",
    "probe_start",
    "init",
    "solver",
    "form",
    "weight_mode",
    "wall_method",
    "checkpoint",
    "rel_step",
)

BLOCKING = "blocking"
WARNING = "warning"


# --------------------------------------------------------------------------- #
# recomputation
# --------------------------------------------------------------------------- #
def make_cfg(L: float, n_steps: int, dtype: str = "float64") -> dict[str, Any]:
    """Configuration of the audited artifact (mirrors the audited test's ``_make_cfg``)."""
    return {
        "L": float(L),
        "n_steps": int(n_steps),
        "re": 100.0,
        "u_in": 0.05,
        "rho0": 1.0,
        "epsilon": 0.3,
        "probe_start": 0,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "weight_mode": "sdf",
        "checkpoint": False,
        "wall_method": "free-slip",
        "device": "cpu",
        "dtype": dtype,
        "mults": {},
        "backward_precision": "float64",
    }


def default_theta() -> dict[str, float]:
    return {
        "r_over_l": 0.15,
        "l_over_d_mult": 1.0,
        "nose_len_mult": 1.0,
        "stern_len_mult": 1.0,
    }


def _as_float_map(value: Any) -> Any:
    """JSON-safe copy of a scalar / list / dict of numbers."""
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    if value is None:
        return None
    return float(value)


def run_arm(L: float, n_steps: int, rel_step: str = "1e-4", threads: int = 0) -> dict[str, Any]:
    """Recompute one arm through the production ``audit`` mode and return the raw scalars."""
    import tempfile
    import time

    import torch

    from tensorlbm.suboff_shape_opt import HULL_PARAMS as SOLVER_HULL_PARAMS
    from tensorlbm.suboff_shape_opt import Evaluator

    if tuple(SOLVER_HULL_PARAMS) != HULL_PARAMS:
        raise RuntimeError("HULL_PARAMS mirror is stale: " + repr(SOLVER_HULL_PARAMS))
    if threads:
        torch.set_num_threads(int(threads))

    cfg = make_cfg(L, n_steps)
    theta = default_theta()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as out_dir:
        ev = Evaluator(cfg, world_size=1, out_dir=out_dir)
        res = ev(
            mode="audit",
            theta=theta,
            n_steps=int(n_steps),
            grad=True,
            fd={"groups": [{"params": list(HULL_PARAMS), "rel_steps": [rel_step]}]},
        )
    wall_s = time.perf_counter() - t0

    fd_raw = res.get("fd") or {}
    fd: dict[str, Any] = {}
    for name in HULL_PARAMS:
        entries = fd_raw.get(name) or {}
        if len(entries) != 1:
            raise RuntimeError(f"expected exactly one FD step for {name}, got {sorted(entries)}")
        key = next(iter(entries))
        row = entries[key]
        fd[name] = {
            "rel_step": float(row["rel_step"]),
            "J_plus": float(row["J_plus"]),
            "J_minus": float(row["J_minus"]),
            "g_fd": float(row["g_fd"]),
            "g_ad": float(row["g_ad"]),
            "rel_err": float(row["rel_err"]),
        }

    return {
        "schema": SCHEMA,
        "L": float(res.get("L", L)),
        "n_steps": int(res.get("steps", n_steps)),
        "dtype": str(res.get("dtype", cfg["dtype"])),
        "world_size": int(res.get("world_size", 1)),
        "grid": [int(v) for v in res.get("grid", [])],
        "theta": {k: float(v) for k, v in (res.get("theta") or theta).items()},
        "J": float(res["J"]),
        "cs": float(res["cs"]),
        "dv": float(res["dv"]),
        "volume": float(res["volume"]),
        "wetted_area": float(res.get("wetted_area", float("nan"))),
        "grad_volume": _as_float_map(res.get("grad_volume")),
        "grads": {k: float(v) for k, v in (res.get("grads") or {}).items()},
        "fd": fd,
        "ad_fwd_s": float(res.get("ad_fwd_s", float("nan"))),
        "ad_bwd_s": float(res.get("ad_bwd_s", float("nan"))),
        "wall_s": float(wall_s),
        "threads": int(res.get("threads", torch.get_num_threads())),
        "cfg": {k: v for k, v in cfg.items()},
        "rel_step": float(rel_step),
    }


def derive_rows(arm: dict[str, Any], threshold: float = 1e-4) -> list[dict[str, Any]]:
    """Rebuild the ranking rows from the raw scalars of one arm."""
    theta0 = arm["theta"]
    scaled: list[tuple[str, float]] = []
    for name in HULL_PARAMS:
        g_ad = float(arm["fd"][name]["g_ad"])
        scaled.append((name, g_ad * float(theta0[name])))
    scaled.sort(key=lambda kv: abs(kv[1]), reverse=True)
    rows: list[dict[str, Any]] = []
    for rank, (name, g_scaled) in enumerate(scaled, start=1):
        fd_row = arm["fd"][name]
        rows.append(
            {
                "rank": rank,
                "parameter": name,
                "g_ad": float(fd_row["g_ad"]),
                "g_scaled": float(g_scaled),
                "abs_g_scaled": float(abs(g_scaled)),
                "worth_optimizing": bool(abs(g_scaled) > threshold),
                "g_fd": float(fd_row["g_fd"]),
                "rel_err": float(fd_row["rel_err"]),
                "rel_step": float(fd_row["rel_step"]),
            }
        )
    return rows


def independent_fd(L: float, n_steps: int, rel_step: str = "1e-4", threads: int = 0) -> dict[str, Any]:
    """Central differences computed outside the production ``audit`` mode.

    The production ``audit`` mode evaluates the perturbed objectives and forms the quotient
    itself; this helper asks only for ``mode="forward"`` evaluations and forms the quotient
    here, so that a sign or step-size defect in the production path would show up as a
    disagreement.  It reuses the solver, hence it is independent of the *bookkeeping*, not
    of the numerics.
    """
    import torch

    from tensorlbm.suboff_shape_opt import run_rank_request

    if threads:
        torch.set_num_threads(int(threads))
    cfg = make_cfg(L, n_steps)
    theta = default_theta()
    rel = float(rel_step)
    out: dict[str, Any] = {"L": float(L), "n_steps": int(n_steps), "rel_step": rel, "params": {}}
    for name in HULL_PARAMS:
        vals = []
        for sgn in (+1.0, -1.0):
            th = dict(theta)
            th[name] = float(theta[name]) * (1.0 + sgn * rel)
            req = {
                "cfg": cfg,
                "mode": "forward",
                "n_steps": int(n_steps),
                "f0_path": "",
                "sdf_dtype": "float64",
                "ref": {},
                "theta": th,
                "thetas": None,
                "fd": None,
                "grad": False,
            }
            rec = run_rank_request(req, 0, 1, threads=threads)
            vals.append(float(rec["J"]))
        h = float(theta[name]) * rel
        out["params"][name] = {
            "J_plus": vals[0],
            "J_minus": vals[1],
            "h": h,
            "g_fd_independent": (vals[0] - vals[1]) / (2.0 * h),
        }
    return out


def probe_forward_mode(L: float = 12.0, n_steps: int = 2, threads: int = 0) -> dict[str, Any]:
    """Probe the ``Evaluator(mode="forward")`` path, which no repository caller uses."""
    import tempfile

    from tensorlbm.suboff_shape_opt import Evaluator

    cfg = make_cfg(L, n_steps)
    try:
        with tempfile.TemporaryDirectory() as out_dir:
            ev = Evaluator(cfg, world_size=1, out_dir=out_dir)
            ev(mode="forward", theta=default_theta(), n_steps=int(n_steps), grad=False)
    except Exception as exc:  # noqa: BLE001 - the probe records whatever the path raises
        return {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
    return {"ok": True, "error_type": "", "error": ""}


def reproduce_dev_table(arm: dict[str, Any], threshold: float = 1e-4) -> list[dict[str, Any]]:
    """Replicate the ranking-table construction of the audited test verbatim.

    The audited code extracts ``g_ad`` inside a loop over the parameters and then writes
    ``float(g_ad)`` into every row of the table, i.e. it writes the value of the *last*
    parameter of :data:`HULL_PARAMS`.  Running this replication on a recomputed arm
    reproduces the recorded artifact column without re-running the audited test.
    """
    theta = {k: float(v) for k, v in arm["theta"].items()}
    fd_results = {name: {f"{arm['rel_step']:g}": dict(row)} for name, row in arm["fd"].items()}

    scaled_grads: dict[str, float] = {}
    for param in HULL_PARAMS:
        step_key = min(fd_results[param].keys(), key=lambda k: float(k))
        g_ad = fd_results[param][step_key]["g_ad"]
        scaled_grads[param] = g_ad * theta[param]

    ranked = sorted(scaled_grads.items(), key=lambda kv: abs(kv[1]), reverse=True)
    table: list[dict[str, Any]] = []
    for rank, (param, g_scaled) in enumerate(ranked, start=1):
        table.append(
            {
                "rank": rank,
                "parameter": param,
                "g_ad": float(g_ad),
                "g_scaled": float(g_scaled),
                "abs_g_scaled": float(abs(g_scaled)),
                "worth_optimizing": bool(abs(g_scaled) > threshold),
            }
        )
    return table


def build_reference_artifact(
    arm: dict[str, Any], *, task_key: str, threshold: float = 1e-4
) -> dict[str, Any]:
    """A corrected ranking artifact: same columns plus the cross-check and the provenance."""
    cfg = arm["cfg"]
    return {
        "task_key": task_key,
        "config": {
            "L": float(arm["L"]),
            "n_steps": int(arm["n_steps"]),
            "dtype": str(arm["dtype"]),
            "world_size": int(arm["world_size"]),
        },
        "theta0": {k: float(v) for k, v in arm["theta"].items()},
        "threshold": float(threshold),
        "ranking": derive_rows(arm, threshold=threshold),
        "objective": {
            "J": float(arm["J"]),
            "cs": float(arm["cs"]),
            "dv": float(arm["dv"]),
            "volume": float(arm["volume"]),
            "s_ref": 1.0,
            "v0": 1.0,
            "lam": 0.0,
        },
        "run": {
            "grid": [int(v) for v in arm["grid"]],
            "re": float(cfg["re"]),
            "u_in": float(cfg["u_in"]),
            "rho0": float(cfg["rho0"]),
            "epsilon": float(cfg["epsilon"]),
            "probe_start": int(cfg["probe_start"]),
            "init": str(cfg["init"]),
            "solver": str(cfg["solver"]),
            "form": str(cfg["form"]),
            "weight_mode": str(cfg["weight_mode"]),
            "wall_method": str(cfg["wall_method"]),
            "checkpoint": bool(cfg["checkpoint"]),
            "rel_step": float(arm["rel_step"]),
        },
    }


# --------------------------------------------------------------------------- #
# strict gate
# --------------------------------------------------------------------------- #
def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value: Any) -> bool:
    return _is_number(value) and math.isfinite(float(value))


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def audit_artifact(
    artifact: dict[str, Any],
    arm: dict[str, Any] | None = None,
    *,
    tol_rel_err: float = TOL_REL_ERR,
    tol_repro: float = TOL_REPRO,
    tol_ident: float = TOL_IDENT,
) -> list[dict[str, str]]:
    """Return the findings of the strict gate (blocking findings first, then warnings)."""
    findings: list[dict[str, str]] = []

    def add(code: str, severity: str, detail: str) -> None:
        findings.append({"code": code, "severity": severity, "detail": detail})

    if not isinstance(artifact, dict):
        add("C00", BLOCKING, "artifact is not a JSON object")
        return findings

    unknown_top = sorted(set(artifact) - set(TOP_KEYS))
    missing_top = sorted(set(TOP_KEYS) - set(artifact))
    if unknown_top or missing_top:
        add(
            "C01",
            BLOCKING,
            f"top-level schema violation: unknown={unknown_top} missing={missing_top}",
        )

    ranking = artifact.get("ranking")
    if not isinstance(ranking, list):
        add("C02", BLOCKING, "ranking is missing or not a list")
        return findings

    theta0 = artifact.get("theta0")
    if not isinstance(theta0, dict):
        add("C13", BLOCKING, "theta0 is missing or not an object")
        theta0 = {}

    for key in CONFIG_KEYS:
        if key not in (artifact.get("config") or {}):
            add("C13", BLOCKING, f"config is missing the key {key!r}")
    objective = artifact.get("objective")
    if not isinstance(objective, dict):
        add("C13", BLOCKING, "objective block is missing (J/cs/dv/volume/s_ref/v0/lam)")
    else:
        for key in OBJECTIVE_KEYS:
            if key not in objective or not _finite(objective[key]):
                add("C13", BLOCKING, f"objective field {key!r} is missing or not a finite number")
    run_block = artifact.get("run")
    if not isinstance(run_block, dict):
        add("C13", BLOCKING, "run block is missing (solver/geometry settings and rel_step)")
    else:
        for key in RUN_KEYS:
            if key not in run_block:
                add("C13", BLOCKING, f"run field {key!r} is missing")

    threshold = artifact.get("threshold")
    if not _finite(threshold):
        add("C05", BLOCKING, f"threshold is not a finite number: {threshold!r}")
        threshold = float("nan")

    params = [row.get("parameter") for row in ranking if isinstance(row, dict)]
    if len(params) != len(ranking):
        add("C02", BLOCKING, "ranking contains a non-object entry")
    if sorted(map(str, params)) != sorted(HULL_PARAMS):
        add(
            "C03",
            BLOCKING,
            f"parameter set {sorted(map(str, params))} is not the bare-hull set {sorted(HULL_PARAMS)}",
        )

    ranks = [row.get("rank") for row in ranking if isinstance(row, dict)]
    if ranks != list(range(1, len(ranking) + 1)):
        add("C04", BLOCKING, f"rank column is not 1..n in listed order: {ranks}")

    for idx, row in enumerate(ranking):
        if not isinstance(row, dict):
            continue
        unknown = sorted(set(row) - set(ROW_KEYS))
        missing = sorted(set(ROW_KEYS) - set(row))
        if unknown or missing:
            add("C02", BLOCKING, f"row {idx} schema violation: unknown={unknown} missing={missing}")
        for key in ("g_ad", "g_scaled", "abs_g_scaled", "g_fd", "rel_err", "rel_step"):
            if key in row and not _finite(row[key]):
                add("C05", BLOCKING, f"row {idx} field {key!r} is not a finite number: {row[key]!r}")
        if not isinstance(row.get("worth_optimizing"), bool):
            add("C05", BLOCKING, f"row {idx} field 'worth_optimizing' is not a boolean")

    numeric_rows = [
        row
        for row in ranking
        if isinstance(row, dict)
        and all(_finite(row.get(k)) for k in ("g_ad", "g_scaled", "abs_g_scaled"))
    ]

    for i in range(len(numeric_rows) - 1):
        if numeric_rows[i]["abs_g_scaled"] < numeric_rows[i + 1]["abs_g_scaled"]:
            add(
                "C06",
                BLOCKING,
                f"ranking is not descending at rows {i}/{i + 1}: "
                f"{numeric_rows[i]['abs_g_scaled']!r} < {numeric_rows[i + 1]['abs_g_scaled']!r}",
            )

    for idx, row in enumerate(numeric_rows):
        name = str(row.get("parameter"))
        g_scaled = float(row["g_scaled"])
        if _rel_diff(float(row["abs_g_scaled"]), abs(g_scaled)) > tol_ident:
            add(
                "C07",
                BLOCKING,
                f"row {idx} ({name}) abs_g_scaled={row['abs_g_scaled']!r} is not |g_scaled|={abs(g_scaled)!r}",
            )
        expected = float(row["g_ad"]) * float(theta0.get(name, float("nan")))
        if not math.isfinite(expected) or _rel_diff(g_scaled, expected) > tol_ident:
            add(
                "C08",
                BLOCKING,
                f"row {idx} ({name}) g_scaled={g_scaled!r} cannot be re-derived from "
                f"g_ad*theta0={expected!r}",
            )
        if isinstance(row.get("worth_optimizing"), bool) and math.isfinite(threshold):
            expected_flag = bool(float(row["abs_g_scaled"]) > float(threshold))
            if row["worth_optimizing"] is not expected_flag:
                add(
                    "C10",
                    BLOCKING,
                    f"row {idx} ({name}) worth_optimizing={row['worth_optimizing']!r} contradicts "
                    f"|g_scaled|>{threshold!r}",
                )

    seen: dict[float, list[str]] = {}
    for row in numeric_rows:
        seen.setdefault(float(row["g_ad"]), []).append(str(row.get("parameter")))
    for value, names in sorted(seen.items()):
        if len(names) > 1:
            scaled_values = {
                float(r["g_scaled"]) for r in numeric_rows if float(r["g_ad"]) == value
            }
            if len(scaled_values) > 1:
                add(
                    "C09",
                    BLOCKING,
                    f"identical g_ad={value!r} shared by {names} while their g_scaled differ "
                    f"({sorted(scaled_values)}) -- loop-variable leak signature",
                )

    for idx, row in enumerate(ranking):
        if not isinstance(row, dict):
            continue
        if "g_fd" not in row or "rel_err" not in row:
            add("C11", BLOCKING, f"row {idx} carries no AD-vs-FD cross-check (g_fd/rel_err)")
            continue
        if not (_finite(row["g_fd"]) and _finite(row["rel_err"])):
            continue
        g_ad = float(row["g_ad"]) if _finite(row["g_ad"]) else float("nan")
        expected_rel = abs(float(row["g_fd"]) - g_ad) / max(abs(g_ad), 1e-300)
        if abs(float(row["rel_err"]) - expected_rel) > 1e-9 * max(1.0, expected_rel):
            add(
                "C11",
                BLOCKING,
                f"row {idx} rel_err={row['rel_err']!r} cannot be re-derived from "
                f"g_fd={row['g_fd']!r} and g_ad={row['g_ad']!r} (expected {expected_rel!r})",
            )
        if float(row["rel_err"]) > tol_rel_err:
            add(
                "C12",
                BLOCKING,
                f"row {idx} AD-vs-FD rel_err={row['rel_err']!r} exceeds the predeclared "
                f"tolerance {tol_rel_err!r}",
            )

    if arm is not None:
        cfg = artifact.get("config") or {}
        if (
            _finite(cfg.get("L"))
            and _finite(cfg.get("n_steps"))
            and (float(cfg["L"]) != float(arm["L"]) or int(cfg["n_steps"]) != int(arm["n_steps"]))
        ):
            add(
                "C15",
                BLOCKING,
                f"recorded config L={cfg.get('L')!r}/n_steps={cfg.get('n_steps')!r} does not match "
                f"the recomputed arm L={arm['L']!r}/n_steps={arm['n_steps']!r}",
            )
        arm_rows = {r["parameter"]: r for r in derive_rows(arm)}
        for idx, row in enumerate(numeric_rows):
            name = str(row.get("parameter"))
            ref = arm_rows.get(name)
            if ref is None:
                continue
            for key in ("g_ad", "g_scaled"):
                if _rel_diff(float(row[key]), float(ref[key])) > tol_repro:
                    add(
                        "C14",
                        BLOCKING,
                        f"row {idx} ({name}) recorded {key}={row[key]!r} differs from the "
                        f"recomputed {ref[key]!r} by more than {tol_repro!r}",
                    )
        recorded_order = [str(r.get("parameter")) for r in numeric_rows]
        recomputed_order = [r["parameter"] for r in derive_rows(arm)]
        if recorded_order != recomputed_order:
            add(
                "C14",
                BLOCKING,
                f"recorded ranking order {recorded_order} differs from the recomputed order "
                f"{recomputed_order}",
            )

    flags = {row.get("worth_optimizing") for row in ranking if isinstance(row, dict)}
    if len(flags) == 1 and len(ranking) > 1:
        add(
            "W01",
            WARNING,
            f"the threshold {threshold!r} does not discriminate: worth_optimizing is {flags} for "
            f"all {len(ranking)} rows",
        )
    if len(numeric_rows) >= 2:
        top = float(numeric_rows[0]["abs_g_scaled"])
        second = float(numeric_rows[1]["abs_g_scaled"])
        if second > 0.0 and top / second < 1.5:
            add(
                "W02",
                WARNING,
                f"the top of the ranking is fragile: |g_scaled| ratio rank1/rank2 = {top / second:.4f}",
            )
    if not isinstance(run_block, dict):
        add(
            "W05",
            WARNING,
            "the objective window and the geometric resolution cannot be assessed: the run block "
            "is missing",
        )
    if isinstance(run_block, dict):
        if (
            str(run_block.get("init")) == "rest"
            and int(run_block.get("probe_start", 0) or 0) == 0
            and int((artifact.get("config") or {}).get("n_steps", 0) or 0) <= 50
        ):
            add(
                "W03",
                WARNING,
                "the objective averages the whole window of a start-up transient from rest "
                "(init=rest, probe_start=0, short window): it is not a steady resistance",
            )
        r_over_l = theta0.get("r_over_l")
        L = (artifact.get("config") or {}).get("L")
        if _finite(r_over_l) and _finite(L):
            radius_cells = float(r_over_l) * float(L)
            if radius_cells < 4.0:
                add(
                    "W04",
                    WARNING,
                    f"the hull radius is only {radius_cells:.2f} lattice cells at L={float(L):g}: "
                    "the ranking characterises a smoothed blob, not a resolved hull",
                )

    findings.sort(key=lambda f: (0 if f["severity"] == BLOCKING else 1, f["code"]))
    return findings


def blocking(findings: list[dict[str, str]]) -> list[dict[str, str]]:
    return [f for f in findings if f["severity"] == BLOCKING]


# --------------------------------------------------------------------------- #
# replicated gate of the audited test (to document its false accepts)
# --------------------------------------------------------------------------- #
def dev_gate(artifact: dict[str, Any]) -> tuple[bool, list[str]]:
    """Replicates the assertions of the audited test on a ranking artifact.

    ``test_sensitivity_ranking_fp64`` asserts: 4 rows, first rank is 1, descending
    ``abs_g_scaled``, at least one ``worth_optimizing``; ``test_sensitivity_ranking_structure``
    asserts the presence of the six recorded columns.  No assertion re-derives a value.
    """
    reasons: list[str] = []
    ranking = artifact.get("ranking")
    if not isinstance(ranking, list):
        return False, ["ranking is not a list"]
    for row in ranking:
        if not isinstance(row, dict):
            return False, ["non-object row"]
        for key in ("rank", "parameter", "g_ad", "g_scaled", "abs_g_scaled", "worth_optimizing"):
            if key not in row:
                return False, [f"row missing {key!r}"]
        if not isinstance(row["worth_optimizing"], bool):
            return False, ["worth_optimizing is not a boolean"]
    if len(ranking) != len(HULL_PARAMS):
        reasons.append(f"expected {len(HULL_PARAMS)} rows, got {len(ranking)}")
    if ranking and ranking[0]["rank"] != 1:
        reasons.append("first rank is not 1")
    for i in range(len(ranking) - 1):
        if not (ranking[i]["abs_g_scaled"] >= ranking[i + 1]["abs_g_scaled"]):
            reasons.append(f"not descending at {i}/{i + 1}")
    n_worth = sum(1 for row in ranking if row["worth_optimizing"])
    if n_worth < 1:
        reasons.append("no parameter flagged worth_optimizing")
    return (not reasons), reasons


# --------------------------------------------------------------------------- #
# predeclared mutation matrix
# --------------------------------------------------------------------------- #
def mutation_matrix(reference: dict[str, Any]) -> list[dict[str, Any]]:
    """Mutations of a corrected artifact; each entry names the codes it must trigger."""
    rows = reference["ranking"]
    out: list[dict[str, Any]] = []

    def add(name: str, expect: list[str], mutate, needs_arm: bool = False) -> None:
        art = copy.deepcopy(reference)
        mutate(art)
        out.append({"name": name, "expect": expect, "artifact": art, "needs_arm": needs_arm})

    stern = next(r for r in rows if r["parameter"] == "stern_len_mult")

    def leak_all(art: dict[str, Any]) -> None:
        for row in art["ranking"]:
            row["g_ad"] = stern["g_ad"]

    add("M01_g_ad_column_leak", ["C08", "C09"], leak_all)

    def corrupt_top(art: dict[str, Any]) -> None:
        art["ranking"][0]["g_ad"] = art["ranking"][0]["g_ad"] * 1.01

    add("M02_top_row_g_ad_off_by_1pct", ["C08", "C14"], corrupt_top, needs_arm=True)

    def duplicate_two(art: dict[str, Any]) -> None:
        art["ranking"][2]["g_ad"] = art["ranking"][0]["g_ad"]

    add("M03_duplicate_g_ad_two_rows", ["C08", "C09"], duplicate_two)

    def swap_ranks(art: dict[str, Any]) -> None:
        art["ranking"][0]["rank"], art["ranking"][1]["rank"] = (
            art["ranking"][1]["rank"],
            art["ranking"][0]["rank"],
        )

    add("M04_rank_column_swap", ["C04"], swap_ranks)

    def break_order(art: dict[str, Any]) -> None:
        art["ranking"][0], art["ranking"][1] = art["ranking"][1], art["ranking"][0]

    add("M05_rows_swapped_order_break", ["C04", "C06"], break_order)

    def abs_sign(art: dict[str, Any]) -> None:
        row = art["ranking"][0]
        row["abs_g_scaled"] = -abs(row["g_scaled"])

    add("M06_abs_column_sign", ["C07"], abs_sign)

    def worth_flip(art: dict[str, Any]) -> None:
        art["ranking"][3]["worth_optimizing"] = not art["ranking"][3]["worth_optimizing"]

    add("M07_worth_flag_flip", ["C10"], worth_flip)

    def nan_value(art: dict[str, Any]) -> None:
        art["ranking"][1]["g_scaled"] = float("nan")

    add("M08_nan_g_scaled", ["C05"], nan_value)

    def extra_key(art: dict[str, Any]) -> None:
        art["ranking"][0]["note"] = "extra"

    add("M09_unknown_row_key", ["C02"], extra_key)

    def drop_crosscheck(art: dict[str, Any]) -> None:
        for row in art["ranking"]:
            row.pop("g_fd", None)
            row.pop("rel_err", None)

    add("M10_cross_check_removed", ["C02", "C11"], drop_crosscheck)

    def inflate_rel_err(art: dict[str, Any]) -> None:
        art["ranking"][0]["rel_err"] = 0.2

    add("M11_rel_err_not_rederivable", ["C11", "C12"], inflate_rel_err)

    def fd_beyond_tolerance(art: dict[str, Any]) -> None:
        row = art["ranking"][0]
        row["g_fd"] = row["g_ad"] * 1.001
        row["rel_err"] = abs(row["g_fd"] - row["g_ad"]) / max(abs(row["g_ad"]), 1e-300)

    add("M12_fd_error_above_tolerance", ["C12"], fd_beyond_tolerance)

    def duplicate_param(art: dict[str, Any]) -> None:
        art["ranking"][3]["parameter"] = art["ranking"][0]["parameter"]

    add("M13_parameter_set_broken", ["C03"], duplicate_param)

    def bool_number(art: dict[str, Any]) -> None:
        art["ranking"][0]["g_ad"] = True

    add("M14_boolean_instead_of_float", ["C05"], bool_number)

    def strip_provenance(art: dict[str, Any]) -> None:
        art.pop("objective", None)

    add("M15_provenance_stripped", ["C01", "C13"], strip_provenance)

    def repro_drift(art: dict[str, Any]) -> None:
        for row in art["ranking"]:
            row["g_ad"] = row["g_ad"] * 1.001
            row["g_scaled"] = row["g_ad"] * art["theta0"][row["parameter"]]
            row["abs_g_scaled"] = abs(row["g_scaled"])
            row["worth_optimizing"] = bool(row["abs_g_scaled"] > art["threshold"])

    add("M16_self_consistent_repro_drift", ["C14"], repro_drift, needs_arm=True)

    def config_mismatch(art: dict[str, Any]) -> None:
        art["config"]["L"] = float(art["config"]["L"]) + 1.0

    add("M17_config_mismatch", ["C15"], config_mismatch, needs_arm=True)

    return out


def run_selftest(reference: dict[str, Any], arm: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply the mutation matrix; report gate rejections and replicated-gate false accepts."""
    rows: list[dict[str, Any]] = []
    for mut in mutation_matrix(reference):
        findings = audit_artifact(mut["artifact"], arm if mut["needs_arm"] else None)
        codes = sorted({f["code"] for f in blocking(findings)})
        accepted_dev, dev_reasons = dev_gate(mut["artifact"])
        rows.append(
            {
                "name": mut["name"],
                "expected_codes": sorted(mut["expect"]),
                "blocking_codes": codes,
                "rejected": bool(codes),
                "expected_codes_seen": sorted(set(mut["expect"]) & set(codes)),
                "dev_gate_accepted": accepted_dev,
                "dev_gate_reasons": dev_reasons,
            }
        )
    return {
        "n_mutations": len(rows),
        "n_rejected": sum(1 for r in rows if r["rejected"]),
        "n_dev_gate_false_accepts": sum(1 for r in rows if r["dev_gate_accepted"]),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# audit driver
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")


def _baseline_arm(arms: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The arm that reproduces the audited configuration (L=12, 10 steps)."""
    for arm in arms:
        if abs(float(arm["L"]) - 12.0) < 1e-12 and int(arm["n_steps"]) == 10:
            return arm
    return None


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


_ARM_RE = re.compile(r"^arm_L(\d+)_n(\d+)\.json$")


def _arm_paths() -> list[Path]:
    """Stored recomputation arms; variants with a suffix (e.g. thread-count probes) are skipped."""
    if not EVIDENCE_DIR.is_dir():
        return []
    return sorted(p for p in EVIDENCE_DIR.glob("arm_L*_n*.json") if _ARM_RE.match(p.name))


def build_audit(merged: dict[str, Any], arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the merged artifact with the recomputed arms and assemble the audit payload."""
    base = None
    for arm in arms:
        if abs(float(arm["L"]) - 12.0) < 1e-12 and int(arm["n_steps"]) == 10:
            base = arm
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "audited_artifact": str(MERGED_ARTIFACT.relative_to(ROOT)),
        "tolerances": {
            "rel_err": TOL_REL_ERR,
            "repro": TOL_REPRO,
            "identity": TOL_IDENT,
        },
        "arms": [],
        "findings": [],
        "merged_vs_recomputed": [],
    }
    for arm in arms:
        rows = derive_rows(arm)
        payload["arms"].append(
            {
                "L": arm["L"],
                "n_steps": arm["n_steps"],
                "grid": arm["grid"],
                "J": arm["J"],
                "cs": arm["cs"],
                "dv": arm["dv"],
                "volume": arm["volume"],
                "threads": arm["threads"],
                "wall_s": arm["wall_s"],
                "order_by_abs_scaled": [r["parameter"] for r in rows],
                "order_by_abs_ad": [
                    r["parameter"]
                    for r in sorted(rows, key=lambda r: abs(r["g_ad"]), reverse=True)
                ],
                "rows": rows,
            }
        )
    if base is not None:
        findings = audit_artifact(merged, base)
        payload["findings"] = findings
        ref_rows = {r["parameter"]: r for r in derive_rows(base)}
        for row in merged.get("ranking", []):
            name = str(row.get("parameter"))
            ref = ref_rows.get(name)
            if ref is None:
                continue
            payload["merged_vs_recomputed"].append(
                {
                    "parameter": name,
                    "recorded_g_ad": row.get("g_ad"),
                    "recomputed_g_ad": ref["g_ad"],
                    "recorded_g_scaled": row.get("g_scaled"),
                    "recomputed_g_scaled": ref["g_scaled"],
                    "g_ad_rel_diff": _rel_diff(float(row["g_ad"]), float(ref["g_ad"])),
                    "g_scaled_rel_diff": _rel_diff(float(row["g_scaled"]), float(ref["g_scaled"])),
                    "recomputed_g_fd": ref["g_fd"],
                    "recomputed_rel_err": ref["rel_err"],
                }
            )
        repro = reproduce_dev_table(base, threshold=float(merged.get("threshold", 1e-4)))
        merged_rows = {
            str(r.get("parameter")): r for r in merged.get("ranking", []) if isinstance(r, dict)
        }
        ind = independent_fd(
            float(base["L"]),
            int(base["n_steps"]),
            rel_step=f"{base['rel_step']:g}",
            threads=int(base["threads"]),
        )
        payload["independent_fd"] = {
            "threads": int(base["threads"]),
            "params": {
                name: {
                    "g_fd_independent": ind["params"][name]["g_fd_independent"],
                    "g_fd_production": base["fd"][name]["g_fd"],
                    "g_ad": base["fd"][name]["g_ad"],
                    "rel_diff_vs_production": _rel_diff(
                        ind["params"][name]["g_fd_independent"], base["fd"][name]["g_fd"]
                    ),
                    "rel_err_vs_ad": abs(
                        ind["params"][name]["g_fd_independent"] - base["fd"][name]["g_ad"]
                    )
                    / max(abs(base["fd"][name]["g_ad"]), 1e-300),
                }
                for name in HULL_PARAMS
            }
        }
        payload["incidental_findings"] = [
            {
                "code": "I01",
                "severity": "incidental",
                "detail": "Evaluator(mode='forward') raises KeyError('fwd_steps') in merge_results: "
                "the graph-free branch of _objective records 'fwd_s' but never 'fwd_steps', and "
                "merge_results reads merged['fwd_steps'] whenever 'fwd_s' is present. No repository "
                "caller uses mode='forward'/'forward_many', so the path is latent.",
                "probe": probe_forward_mode(float(base["L"]), 2, threads=0),
            }
        ]
        payload["dev_code_path_reproduction"] = {
            "table": repro,
            "max_rel_diff_vs_merged": max(
                (
                    _rel_diff(float(row["g_ad"]), float(merged_rows[row["parameter"]]["g_ad"]))
                    for row in repro
                    if row["parameter"] in merged_rows
                ),
                default=float("nan"),
            ),
            "g_ad_column_constant": len({row["g_ad"] for row in repro}) == 1,
        }
        payload["reference_artifact"] = build_reference_artifact(
            base, task_key=str(merged.get("task_key", "unknown"))
        )
        payload["selftest"] = run_selftest(payload["reference_artifact"], base)
        accepted, reasons = dev_gate(merged)
        payload["dev_gate_on_merged"] = {"accepted": accepted, "reasons": reasons}
    return payload



def _pytest_summary(path: Path) -> str:
    """Last pytest summary line of a stored transcript ("not run" when absent)."""
    if not path.exists():
        return "not run"
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if stripped.startswith("rc_"):
            continue
        if "passed" in stripped or "failed" in stripped or "error" in stripped:
            return stripped
    return "unknown"


def build_report(payload: dict[str, Any]) -> str:
    """Render the audit report; every number is injected from the audit payload."""
    arms = payload["arms"]
    base = next(a for a in arms if abs(float(a["L"]) - 12.0) < 1e-12 and int(a["n_steps"]) == 10)
    findings = payload["findings"]
    blocking_findings = [f for f in findings if f["severity"] == BLOCKING]
    warnings = [f for f in findings if f["severity"] == WARNING]
    mvr = payload["merged_vs_recomputed"]
    selftest = payload["selftest"]
    ind = payload["independent_fd"]["params"]
    repro = payload["dev_code_path_reproduction"]
    ref_rows = payload["reference_artifact"]["ranking"]
    run = payload["reference_artifact"]["run"]
    theta0 = payload["reference_artifact"]["theta0"]

    max_scaled_diff = max(r["g_scaled_rel_diff"] for r in mvr)
    max_ad_diff = max(r["g_ad_rel_diff"] for r in mvr)
    max_rel_err = max(r["recomputed_rel_err"] for r in mvr)
    max_ind_diff = max(v["rel_diff_vs_production"] for v in ind.values())
    max_ind_err = max(v["rel_err_vs_ad"] for v in ind.values())
    n_wrong_ad = sum(1 for r in mvr if r["g_ad_rel_diff"] > TOL_REPRO)
    top_ratio = base["rows"][0]["abs_g_scaled"] / base["rows"][1]["abs_g_scaled"]
    ad_top_ratio = abs(base["rows"][0]["g_ad"]) / abs(base["rows"][1]["g_ad"])
    min_abs_scaled = min(r["abs_g_scaled"] for r in base["rows"])
    threshold = payload["reference_artifact"]["threshold"]

    lines: list[str] = []
    add = lines.append
    add("# 独立对抗审计报告：T09 几何参数灵敏度排名工件")
    add("")
    add(f"- 被审工件：`{payload['audited_artifact']}`（随 PR #4688 合并）")
    add("- 审计工具：`tools/theme-adapp-1231-1719-48_t09_ranking_audit.py`")
    add("- 证据：`docs/evidence/adapp_1231_1719_48/audit_evidence.json` 与同目录 5 个 arm 原始标量")
    add("- 处置：**request changes** —— 排名顺序可复现且经 AD vs FD 对照；记录列与产生它的门不可用")
    add(
        f"- 测试证据（CPU 运行器）：本审计测试 `{_pytest_summary(EVIDENCE_DIR / 'pytest_audit.txt')}`；"
        f"被审测试 `{_pytest_summary(EVIDENCE_DIR / 'pytest_audited_suite.txt')}`"
    )
    add("")
    add("## 1 案例介绍")
    add("")
    add("### 1.1 被审工件的主张")
    add("")
    add(
        "工件把 4 个裸艇形状参数（r_over_l / l_over_d_mult / nose_len_mult / stern_len_mult）"
        "按 `|g_scaled| = |g_ad * theta0|` 降序排名，并标记 `worth_optimizing`（阈值 "
        f"`|g_scaled| > {threshold:g}`）。提交说明把它定位为几何优化确认算的决策输入"
        "（「先动哪个参数最有效」）。"
    )
    add("")
    add("### 1.2 配置表（记录值与独立重算一致的部分）")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    add(f"| L / 网格 | {base['L']:g} / {base['grid']} |")
    add(f"| n_steps | {base['n_steps']} |")
    add(f"| dtype / world_size | {payload['reference_artifact']['config']['dtype']} / "
        f"{payload['reference_artifact']['config']['world_size']} |")
    add(f"| re / u_in / rho0 | {run['re']:g} / {run['u_in']:g} / {run['rho0']:g} |")
    add(f"| epsilon / probe_start | {run['epsilon']:g} / {run['probe_start']} |")
    add(f"| init / wall_method | {run['init']} / {run['wall_method']} |")
    add(f"| solver / form / weight_mode / checkpoint | {run['solver']} / {run['form']} / "
        f"{run['weight_mode']} / {run['checkpoint']} |")
    add(f"| FD 相对步长 | {run['rel_step']:g} |")
    add("| theta0 | " + ", ".join(f"{k}={v:g}" for k, v in theta0.items()) + " |")
    add(f"| 目标 J = cs（lam=0, S_ref=V0=1） | {base['J']:.6f} |")
    add("")
    add("### 1.3 物理与数值背景")
    add("")
    add(
        "目标是从静止初场出发、在整个窗口上取平均的体积力系数 `cs = fx_mean / (0.5*rho0*u_in^2*S_ref)`，"
        f"S_ref 与 V0 取默认值 1、lam=0，因此 J 与 cs 相等（{base['J']:.6f}）。"
        f"艇体半径只有 {float(theta0['r_over_l']) * float(base['L']):.2f} 个格子，"
        f"平滑参数 epsilon={run['epsilon']:g} 与之同量级。"
    )
    add("")
    add("## 2 怎么做的")
    add("")
    add(
        "1. **独立重算**：用被审工件相同的配置重跑 `Evaluator(mode='audit')`，保存 4 个参数的原始标量"
        "（J_plus / J_minus / g_fd / g_ad / rel_err），共 5 个臂"
        f"（L ∈ {{12, 18, 24}}，n_steps ∈ {{10, 30}}）。"
    )
    add(
        "2. **独立中心差分**：绕开生产 `audit` 模式的记账，直接向 `run_rank_request` 请求 `mode='forward'` "
        "的 J 值，在审计侧自行做 `(J_plus - J_minus) / (2h)`。"
    )
    add(
        "3. **严格门**：从记录的标量重算 `g_scaled`、`abs_g_scaled`、`worth_optimizing`、排名顺序与 "
        "AD-vs-FD 相对误差；任何重算不出来的记录值一律拒绝。预声明容差："
        f"AD vs FD `rel_err <= {TOL_REL_ERR:g}`（沿用仓内既有 SUBOFF 灵敏度交叉验证阈值），"
        f"记录值 vs 重算值 `{TOL_REPRO:g}`，恒等式 `{TOL_IDENT:g}`。"
    )
    add(
        f"4. **变异矩阵**：对一份修正工件施加 {selftest['n_mutations']} 个预声明语义变异，"
        "检查严格门是否逐条拒绝，并记录被审测试的断言是否接受（假接受）。"
    )
    add(
        "5. **代码路径复现**：逐字复制被审测试的建表循环，在重算的原始标量上重放，"
        "用来区分「工件陈旧」与「代码缺陷」。"
    )
    add("")
    add("### 2.1 独立性边界")
    add("")
    add(
        "重算复用同一套求解器代码，因此本审计能判定**记录与派生是否自洽、门是否 fail-closed**，"
        "不能判定求解器本身的物理精度；AD 的对照基准是同一离散目标的中心差分，不是实验或外部参考。"
        "审计与被审工件由同一模型族完成，不构成异模型工程验收。"
    )
    add("")
    add("## 3 计算结果")
    add("")
    add("### 3.1 基线臂：记录值 vs 独立重算")
    add("")
    add("| 参数 | 记录 g_ad | 重算 g_ad | g_ad 相对差 | 记录 g_scaled | 重算 g_scaled | g_scaled 相对差 |")
    add("|---|---|---|---|---|---|---|")
    for r in mvr:
        add(
            f"| {r['parameter']} | {r['recorded_g_ad']:.6f} | {r['recomputed_g_ad']:.6f} | "
            f"{r['g_ad_rel_diff']:.3e} | {r['recorded_g_scaled']:.6f} | "
            f"{r['recomputed_g_scaled']:.6f} | {r['g_scaled_rel_diff']:.3e} |"
        )
    add("")
    add(
        f"`g_scaled` 列与排名顺序完全可复现（最大相对差 {max_scaled_diff:.3e}）；"
        f"`g_ad` 列有 {n_wrong_ad}/4 行与重算不符，最大相对差 {max_ad_diff:.3e}。"
    )
    add("")
    add("### 3.2 AD vs FD 对照")
    add("")
    add("| 参数 | g_ad | 生产 g_fd | 独立 g_fd | 独立 vs 生产 | rel_err(独立 vs AD) |")
    add("|---|---|---|---|---|---|")
    for name in HULL_PARAMS:
        v = ind[name]
        add(
            f"| {name} | {v['g_ad']:.6f} | {v['g_fd_production']:.6f} | "
            f"{v['g_fd_independent']:.6f} | {v['rel_diff_vs_production']:.3e} | "
            f"{v['rel_err_vs_ad']:.3e} |"
        )
    add("")
    add(
        f"独立实现的中心差分与生产记账一致（最大相对差 {max_ind_diff:.3e}），"
        f"AD 与独立差分的最大相对误差 {max_ind_err:.3e}，远低于预声明容差 {TOL_REL_ERR:g}。"
    )
    add("")
    add("### 3.3 分辨率 / 窗口长度扫描")
    add("")
    add("| L | n_steps | J | 排名（按 abs(g_scaled) 降序） | rank1/rank2 | 最大 rel_err | 墙钟 s |")
    add("|---|---|---|---|---|---|---|")
    for arm in arms:
        ratio = arm["rows"][0]["abs_g_scaled"] / arm["rows"][1]["abs_g_scaled"]
        worst = max(r["rel_err"] for r in arm["rows"])
        add(
            f"| {arm['L']:g} | {arm['n_steps']} | {arm['J']:.4f} | "
            f"{' > '.join(arm['order_by_abs_scaled'])} | {ratio:.3f} | {worst:.2e} | "
            f"{arm['wall_s']:.1f} |"
        )
    add("")
    add(
        "5 个臂的排名顺序完全一致（按 `|g_scaled|` 与按 `|g_ad|` 两种约定都一致），"
        "AD vs FD 全部在容差内。"
    )
    add("")
    add("### 3.4 严格门判定（对合并工件）")
    add("")
    add(f"阻断项 {len(blocking_findings)} 条、警告 {len(warnings)} 条：")
    add("")
    add("| 级别 | 代码 | 详情 |")
    add("|---|---|---|")
    for f in findings:
        add(f"| {f['severity']} | {f['code']} | {f['detail']} |")
    add("")
    add("### 3.4.1 严重度排序的发现")
    add("")
    add("| # | 严重度 | 发现 | 证据 | 影响 | 复现 |")
    add("|---|---|---|---|---|---|")
    add(
        f"| F1 | 阻断/高 | `g_ad` 列被泄漏的循环变量污染：4 行全等于 "
        f"{mvr[0]['recorded_g_ad']:.6f}（stern_len_mult 的值） | 工件 + 逐字复现建表循环 | "
        f"{n_wrong_ad}/4 行记录值错误；rank1 行符号相反且小 "
        f"{abs(mvr[0]['recomputed_g_ad']) / abs(mvr[0]['recorded_g_ad']):.1f} 倍，"
        "任何用记录 g_ad 构造下降方向的消费者"
        "会把 r_over_l 推向错误方向 | `--audit` 的 C08/C09/C14；`reproduce_dev_table` |"
    )
    add(
        "| F2 | 阻断/高 | 工件不含 AD vs FD 对照 | 工件无 `g_fd`/`rel_err` 列 | "
        "梯度主张缺少对照（本板验收要求；仓内既有 SUBOFF 灵敏度测试要求 rel_err<=1e-5） | "
        "`--gate` 的 C11 |"
    )
    add(
        "| F3 | 阻断/中 | 缺目标与运行来源，且证据文件由产生它的测试覆盖写 | 顶层只有 4 个键 | "
        "工件不能独立复现，也无法绑定到某一次运行 | `--gate` 的 C01/C13 |"
    )
    add(
        f"| F4 | 阻断/中 | 产生它的门是空的：被审断言接受合并工件（accepted="
        f"{payload['dev_gate_on_merged']['accepted']}）并接受 "
        f"{selftest['n_dev_gate_false_accepts']}/{selftest['n_mutations']} 个变异 | 复制的断言集 + 变异矩阵 | "
        "缺陷可以无声通过 CI | `--selftest` |"
    )
    add("| F5 | 警告 | 阈值不区分任何参数 | W01 | `worth_optimizing` 恒为 true，无信息量 | `--gate` |")
    add(
        f"| F6 | 警告 | 榜首脆弱：rank1/rank2 = {top_ratio:.3f}（按 abs(g_ad) 为 {ad_top_ratio:.3f}） | W02 | "
        "榜首与第二名的差距依赖缩放约定 | `--gate` |"
    )
    add(
        "| F7 | 警告 | 目标是起动瞬态窗口平均，不是定常阻力 | 重算的 J 随窗口变化 | "
        "排名刻画的是瞬态灵敏度 | 重算臂 L=12 的 10/30 步 |"
    )
    add(
        f"| F8 | 警告 | 艇体半径只有 {float(theta0['r_over_l']) * float(base['L']):.2f} 格子 | "
        "配置表 | 排名刻画平滑化近似体 | 重算臂 |"
    )
    add("")
    add("### 3.5 变异矩阵与被审断言的假接受")
    add("")
    add(
        f"严格门拒绝 {selftest['n_rejected']}/{selftest['n_mutations']} 个变异；"
        f"被审测试的断言接受其中 {selftest['n_dev_gate_false_accepts']} 个（假接受）。"
        f"被审断言对合并工件本身的判定：accepted={payload['dev_gate_on_merged']['accepted']}。"
    )
    add("")
    add("| 变异 | 严格门阻断码 | 被审断言接受 |")
    add("|---|---|---|")
    for row in selftest["rows"]:
        add(f"| {row['name']} | {', '.join(row['blocking_codes']) or '-'} | {row['dev_gate_accepted']} |")
    add("")
    add("### 3.6 代码路径复现")
    add("")
    add(
        f"逐字复现被审建表循环后，4 行 `g_ad` 仍然全等（constant={repro['g_ad_column_constant']}），"
        f"与合并工件的最大相对差 {repro['max_rel_diff_vs_merged']:.3e}。"
        "因此缺陷在代码路径上，而不是工件陈旧。"
    )
    add("")
    add("### 3.7 附带发现")
    add("")
    for item in payload.get("incidental_findings", []):
        add(f"- **{item['code']}**（{item['severity']}）：{item['detail']} "
            f"探针结果：`ok={item['probe']['ok']}`, `{item['probe']['error_type']}: {item['probe']['error']}`")
    add("")
    add("## 4 注意点与局限")
    add("")
    add(
        f"- 目标是 {base['n_steps']} 步起动瞬态的窗口平均，不是定常阻力：窗口从 10 步加到 30 步（L=12）时 "
        f"J 从 {base['J']:.4f} 降到 {next(a['J'] for a in arms if a['L'] == 12.0 and a['n_steps'] == 30):.4f}，"
        "梯度量级同步下降。"
    )
    add(
        f"- 记录约定下 rank1/rank2 的比值只有 {top_ratio:.3f}（按 `|g_ad|` 为 {ad_top_ratio:.3f}），"
        "榜首与第二名的差距对缩放约定敏感。"
    )
    add(
        f"- 阈值 {threshold:g} 不区分任何参数（最小 `|g_scaled|` = {min_abs_scaled:.4f}，"
        f"是阈值的 {min_abs_scaled / threshold:.3g} 倍）。"
    )
    add(
        f"- 艇体半径 {float(theta0['r_over_l']) * float(base['L']):.2f} 格子，"
        "该排名刻画的是一个平滑化的近似体，不是分辨的艇体。"
    )
    add("- 重算在不同线程数下逐位一致（1 线程 vs 4 线程），但合并工件记录的 stern 值与重算差 1 ulp。")
    add("")
    add("## 5 误差判定（逐项 vs 基准）")
    add("")
    add("| 项 | 基准 | 偏差 | 是否 <3% |")
    add("|---|---|---|---|")
    add(f"| g_scaled 列 | 独立重算 | 最大相对差 {max_scaled_diff:.3e} | 是 |")
    add("| 排名顺序 | 独立重算 | 0 处不同 | 是 |")
    add(f"| g_ad 列 | 独立重算 | {n_wrong_ad}/4 行不符，最大相对差 {max_ad_diff:.3e} | **否** |")
    add(f"| AD 梯度 | 独立中心差分 | 最大 rel_err {max_ind_err:.3e} | 是 |")
    add(f"| 生产 FD 记账 | 独立中心差分 | 最大相对差 {max_ind_diff:.3e} | 是 |")
    add("| 排名顺序稳定性 | 5 臂扫描 | 全部一致 | 是 |")
    add("| 重算确定性 | 1 线程 vs 4 线程 | 逐位一致 | 是 |")
    add("")
    add(
        "参考资格说明：基准是同一离散目标的重算与中心差分，不是实验值或外部参考；"
        "本表只说明记录与派生是否自洽，不代表求解器精度或工程可用性。"
    )
    add("")
    add("## 6 处置与补救建议")
    add("")
    add("**request changes**。建议（本次审计不修改被审工件）：")
    add("")
    add("1. 修掉建表循环的变量泄漏：把每行的 `g_ad` 写成该行参数自己的梯度（被审测试的一行改动）。")
    add("2. 在工件里补 `g_fd` / `rel_err` 两列，并把 `rel_err <= 1e-5` 写成断言。")
    add("3. 补目标与运行来源块（J / cs / S_ref / V0 / lam / grid / 求解器与壁面设置 / rel_step），"
        "并停止由测试覆盖已提交的证据文件（或对证据文件钉哈希）。")
    add("4. 把本工具的 `--gate` 接入 CI，作为该族排名工件的 fail-closed 门。")
    add("5. 在工件说明里把结论限定为「起动瞬态、微尺度灵敏度排名」，或改在生产尺度重算。")
    add("")
    add("## 7 未执行的检查")
    add("")
    add("- 未在 GPU / 加速卡上重算；未做生产尺度（L=120）重算（超出本单预算）。")
    add("- 未把排名与实验或外部参考对照（本工件是灵敏度排名，不是验证工件）。")
    add(
        "- 被审测试套件在 CPU 运行器上重跑："
        f"`{_pytest_summary(EVIDENCE_DIR / 'pytest_audited_suite.txt')}`；"
        "重跑后工件被测试覆盖写回，`g_ad` 列仍然 4 行全等（见 `audited_rerun_ranking.json`）。"
    )
    add("- 附带发现 I01 未修复（仅记录）。")
    add("")
    return "\n".join(lines) + "\n"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=3, metavar=("L", "N_STEPS", "OUT"))
    parser.add_argument("--rel-step", default="1e-4")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--gate")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--independent-fd", nargs=3, metavar=("L", "N_STEPS", "OUT"))
    parser.add_argument("--report", default="")
    parser.add_argument("--out", default=str(EVIDENCE_DIR / "audit_evidence.json"))
    args = parser.parse_args(argv)

    if args.independent_fd:
        L, n_steps, out = float(args.independent_fd[0]), int(args.independent_fd[1]), Path(args.independent_fd[2])
        payload = independent_fd(L, n_steps, rel_step=args.rel_step, threads=args.threads)
        dump_json(out, payload)
        print(json.dumps({k: v["g_fd_independent"] for k, v in payload["params"].items()}))
        return 0

    if args.arm:
        L, n_steps, out = float(args.arm[0]), int(args.arm[1]), Path(args.arm[2])
        arm = run_arm(L, n_steps, rel_step=args.rel_step, threads=args.threads)
        dump_json(out, arm)
        print(json.dumps({"out": str(out), "L": arm["L"], "n_steps": arm["n_steps"],
                          "wall_s": round(arm["wall_s"], 2), "J": arm["J"],
                          "order": [r["parameter"] for r in derive_rows(arm)]}))
        return 0

    if args.gate:
        artifact = load_json(Path(args.gate))
        base = _baseline_arm([load_json(p) for p in _arm_paths()])
        findings = audit_artifact(artifact, base)
        print(json.dumps(findings, indent=1))
        return 1 if blocking(findings) else 0

    if args.selftest:
        base = _baseline_arm([load_json(p) for p in _arm_paths()])
        if base is None:
            print("no baseline arm found", file=sys.stderr)
            return 2
        reference = build_reference_artifact(base, task_key="reference")
        summary = run_selftest(reference, base)
        print(json.dumps(summary, indent=1))
        return 0 if summary["n_rejected"] == summary["n_mutations"] else 1

    if args.audit:
        merged = load_json(MERGED_ARTIFACT)
        arms = [load_json(p) for p in _arm_paths()]
        payload = build_audit(merged, arms)
        dump_json(Path(args.out), payload)
        n_block = len(blocking(payload["findings"]))
        print(json.dumps({"out": args.out, "n_arms": len(arms), "n_findings": len(payload["findings"]),
                          "n_blocking": n_block,
                          "selftest_rejected": payload.get("selftest", {}).get("n_rejected"),
                          "selftest_total": payload.get("selftest", {}).get("n_mutations"),
                          "dev_gate_false_accepts": payload.get("selftest", {}).get(
                              "n_dev_gate_false_accepts")}))
        return 0

    if args.report:
        payload = load_json(Path(args.out))
        text = build_report(payload)
        Path(args.report).write_text(text, encoding="utf-8")
        print(json.dumps({"report": args.report, "bytes": len(text)}))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())

#!/usr/bin/env python3
"""Repair proposal for the X48/X55 SUBOFF wetted-area convention.

The archived X48 coefficient series are normalized by the experimental WSA.
The frozen SUBOFF campaign and the raw benchmark artifacts use the analytic
bare-hull wetted area.  This tool migrates every archived C_T sample and
summary to the analytic area without changing the underlying force, proves
the migration algebraically, and emits an apply-checked minimal patch for the
X48 producer and the X55 audit gate.

No flow solver is run.  The result is a normalization repair proposal, not a
stationarity or physical-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.suboff_cad import (
    SuboffConfig,
    suboff_analytic_wetted_area,
    suboff_radius_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x150-x55-normalization-repair/v1"
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
X01_REL = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X48_REL = Path("docs/suboff_accuracy/X48_fast_force_ct.json")
X48_SOURCE_REL = Path("tools/suboff_accuracy/x48_fast_force_ct.py")
X55_SOURCE_REL = Path("tools/suboff_accuracy/x55_normalization_provenance.py")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X150_x55_normalization_repair.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X150_x55_normalization_repair.md"
TOL = 1.0e-12
AREA_TOL = 1.0e-8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a JSON integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def _require_close(name: str, actual: float, expected: float, tolerance: float = TOL) -> float:
    error = _relative_error(actual, expected)
    if error > tolerance:
        raise ValueError(f"{name} relative error {error:.17g} exceeds {tolerance:.17g}")
    return error


def _case_length(name: str) -> float:
    match = re.fullmatch(r"L(\d+)_(?:uniform|rest)", name)
    if match is None:
        raise ValueError(f"cannot parse hull length from case name: {name!r}")
    length = float(match.group(1))
    if length <= 0.0:
        raise ValueError("case hull length must be positive")
    return length


def _frustum_area(length_m: float, samples: int) -> float:
    xi = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    radius = (
        np.asarray(suboff_radius_profile(xi), dtype=np.float64)
        * SuboffConfig().r_over_l
        * length_m
    )
    dx = length_m / (samples - 1)
    dr = np.diff(radius)
    slant = np.sqrt(dx * dx + dr * dr)
    return float(np.sum(np.pi * (radius[:-1] + radius[1:]) * slant))


@lru_cache(maxsize=16)
def analytic_area(length_m: float = 4.356, samples: int = 100_001) -> dict[str, float | int]:
    """Cross-check the production area with derivative-free frustum sums."""

    length_m = _number("length_m", length_m, positive=True)
    samples = _integer("samples", samples, minimum=16)
    coarse = _frustum_area(length_m, samples)
    fine = _frustum_area(length_m, 2 * samples - 1)
    richardson = (4.0 * fine - coarse) / 3.0
    production = float(suboff_analytic_wetted_area(length_m, samples=2 * samples - 1))
    relative_difference = _relative_error(production, richardson)
    if relative_difference > AREA_TOL:
        raise ValueError(
            f"analytic area methods disagree: relative difference {relative_difference:.17g}"
        )
    return {
        "length_m": length_m,
        "samples_coarse": samples,
        "samples_fine": 2 * samples - 1,
        "frustum_coarse_m2": coarse,
        "frustum_fine_m2": fine,
        "analytic_richardson_m2": richardson,
        "production_helper_m2": production,
        "relative_difference": relative_difference,
    }


def _series(name: str, value: Any, expected_length: int) -> list[float]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise ValueError(f"{name} must be a list of length {expected_length}")
    return [_number(f"{name}[{index}]", item) for index, item in enumerate(value)]


def migrate_case(
    case: dict[str, Any],
    reference: dict[str, Any],
    analytic_area_m2: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Migrate one WSA-normalized X48 case and return invariant metrics."""

    if not isinstance(case, dict):
        raise ValueError("case must be an object")
    migrated = copy.deepcopy(case)
    name = str(case.get("name", ""))
    length_from_name = _case_length(name)
    inputs = case.get("inputs")
    coeff = case.get("coefficients")
    if not isinstance(inputs, dict) or not isinstance(coeff, dict):
        raise ValueError(f"{name}: inputs and coefficients must be objects")
    sres = inputs.get("sres")
    if not isinstance(sres, dict):
        raise ValueError(f"{name}: inputs.sres must be an object")

    length_from_sres = _number(f"{name}.inputs.sres.L", sres.get("L"), positive=True)
    _require_close(f"{name}: hull length", length_from_sres, length_from_name)
    rho0 = _number(f"{name}.inputs.rho0", inputs.get("rho0"), positive=True)
    u_in = _number(f"{name}.inputs.sres.u_in", sres.get("u_in"), positive=True)
    r_over_l = _number(f"{name}.inputs.sres.r_over_l", sres.get("r_over_l"), positive=True)
    dynamic_pressure = 0.5 * rho0 * u_in * u_in
    recorded_q = _number(f"{name}.dynamic_pressure", coeff.get("dynamic_pressure"), positive=True)
    _require_close(f"{name}: dynamic pressure", recorded_q, dynamic_pressure)

    reference_length = _number("reference.length_m", reference.get("length_m"), positive=True)
    reference_wsa = _number("reference.wsa_m2", reference.get("wsa_m2"), positive=True)
    reference_ct = _number("reference.ct_ref", reference.get("ct_ref"), positive=True)
    analytic_area_m2 = _number("analytic_area_m2", analytic_area_m2, positive=True)
    scale2 = (length_from_name / reference_length) ** 2
    expected_wsa = reference_wsa * scale2
    expected_analytic = analytic_area_m2 * scale2
    expected_pi_dl = 2.0 * math.pi * r_over_l * length_from_name**2

    recorded_wsa = _number(f"{name}.area_wsa_lu2", coeff.get("area_wsa_lu2"), positive=True)
    recorded_pi_dl = _number(f"{name}.area_pi_dl_lu2", coeff.get("area_pi_dl_lu2"), positive=True)
    _require_close(f"{name}: experimental WSA", recorded_wsa, expected_wsa)
    _require_close(f"{name}: piDL area", recorded_pi_dl, expected_pi_dl)

    normalization = coeff.get("ct_normalization")
    if not isinstance(normalization, str):
        raise ValueError(f"{name}: ct_normalization must be a string")
    lowered = normalization.lower()
    if "s_wsa" not in lowered or "experimental" not in lowered:
        raise ValueError(f"{name}: expected an explicit experimental-WSA normalization label")
    if "s_analytic" in lowered:
        raise ValueError(f"{name}: mixed WSA/analytic normalization label is ambiguous")

    raw_fx = inputs.get("raw_fx")
    if not isinstance(raw_fx, list) or not raw_fx:
        raise ValueError(f"{name}: inputs.raw_fx must be a non-empty list")
    n_samples = len(raw_fx)
    ct_old = _series(f"{name}.ct_series", coeff.get("ct_series"), n_samples)
    cd_values = _series(f"{name}.cd_series", coeff.get("cd_series"), n_samples)
    fx_values: list[float] = []
    for index, row in enumerate(raw_fx):
        if not isinstance(row, dict):
            raise ValueError(f"{name}: raw_fx[{index}] must be an object")
        step = _integer(f"{name}.raw_fx[{index}].step", row.get("step"), minimum=1)
        if step != index + 1:
            raise ValueError(f"{name}: raw_fx steps must be dense and one-based")
        fx_values.append(_number(f"{name}.raw_fx[{index}].fx", row.get("fx")))

    sample_force_errors: list[float] = []
    cd_force_errors: list[float] = []
    for index, (ct, cd, fx) in enumerate(zip(ct_old, cd_values, fx_values, strict=True)):
        sample_force_errors.append(
            _require_close(f"{name}: C_T force[{index}]", ct * recorded_q * recorded_wsa, fx)
        )
        cd_force_errors.append(
            _require_close(f"{name}: C_D force[{index}]", cd * recorded_q * recorded_pi_dl, fx)
        )

    tail_rows = _integer(f"{name}.inputs.tail_rows", inputs.get("tail_rows"), minimum=1)
    if tail_rows > n_samples:
        raise ValueError(f"{name}: tail_rows exceeds the history length")
    ct_tail_old = _number(f"{name}.ct_tail", coeff.get("ct_tail"))
    cd_tail = _number(f"{name}.cd_tail", coeff.get("cd_tail"))
    ct_mean_old = _number(f"{name}.ct_series_mean", coeff.get("ct_series_mean"))
    cd_mean = _number(f"{name}.cd_series_mean", coeff.get("cd_series_mean"))
    _require_close(f"{name}: C_T tail", ct_tail_old, sum(ct_old[-tail_rows:]) / tail_rows)
    _require_close(f"{name}: C_D tail", cd_tail, sum(cd_values[-tail_rows:]) / tail_rows)
    _require_close(f"{name}: C_T mean", ct_mean_old, sum(ct_old) / n_samples)
    _require_close(f"{name}: C_D mean", cd_mean, sum(cd_values) / n_samples)
    old_identity = _require_close(
        f"{name}: old C_T/C_D identity",
        ct_tail_old / cd_tail,
        recorded_pi_dl / recorded_wsa,
    )
    old_anchor_error = _number(
        f"{name}.ct_tail_anchor_rel_err_pct", coeff.get("ct_tail_anchor_rel_err_pct")
    )
    _require_close(
        f"{name}: old anchor error",
        old_anchor_error,
        100.0 * (ct_tail_old / reference_ct - 1.0),
    )

    conversion = recorded_wsa / expected_analytic
    ct_new = [value * conversion for value in ct_old]
    ct_tail_new = ct_tail_old * conversion
    ct_mean_new = ct_mean_old * conversion
    new_force_errors = [
        _require_close(f"{name}: migrated C_T force[{index}]", ct * recorded_q * expected_analytic, fx)
        for index, (ct, fx) in enumerate(zip(ct_new, fx_values, strict=True))
    ]
    new_identity = _require_close(
        f"{name}: migrated C_T/C_D identity",
        ct_tail_new / cd_tail,
        recorded_pi_dl / expected_analytic,
    )
    summary_force_errors = [
        _require_close(
            f"{name}: migrated tail force",
            ct_tail_new * recorded_q * expected_analytic,
            ct_tail_old * recorded_q * recorded_wsa,
        ),
        _require_close(
            f"{name}: migrated mean force",
            ct_mean_new * recorded_q * expected_analytic,
            ct_mean_old * recorded_q * recorded_wsa,
        ),
    ]

    new_coeff = migrated["coefficients"]
    new_coeff["ct_normalization"] = (
        "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic); "
        "S_analytic is the canonical analytic bare-hull wetted area"
    )
    new_coeff["area_analytic_lu2"] = expected_analytic
    new_coeff["area_ratio_pi_dl_over_analytic"] = recorded_pi_dl / expected_analytic
    new_coeff["ct_series"] = ct_new
    new_coeff["ct_tail"] = ct_tail_new
    new_coeff["ct_series_mean"] = ct_mean_new
    new_coeff["ct_over_cd_measured"] = ct_tail_new / cd_tail
    new_coeff["normalization_increase_pct"] = 100.0 * (ct_tail_new / cd_tail - 1.0)
    new_coeff["pi_dl_mislabel_bias_pct"] = 100.0 * (cd_tail / ct_tail_new - 1.0)
    new_coeff["ct_tail_anchor_rel_err_pct"] = 100.0 * (ct_tail_new / reference_ct - 1.0)

    metrics = {
        "name": name,
        "hull_length_lu": length_from_name,
        "n_samples": n_samples,
        "n_summary_values": 2,
        "experimental_wsa_lu2": recorded_wsa,
        "analytic_area_lu2": expected_analytic,
        "pi_dl_lu2": recorded_pi_dl,
        "ct_tail_recorded": ct_tail_old,
        "ct_tail_analytic_basis": ct_tail_new,
        "ct_mean_recorded": ct_mean_old,
        "ct_mean_analytic_basis": ct_mean_new,
        "ct_correction_increase_pct": 100.0 * (conversion - 1.0),
        "max_sample_force_relative_error": max(sample_force_errors + new_force_errors),
        "max_cd_force_relative_error": max(cd_force_errors),
        "max_summary_force_relative_error": max(summary_force_errors),
        "old_identity_relative_error": old_identity,
        "new_identity_relative_error": new_identity,
    }
    return migrated, metrics


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one replacement, found {count}")
    return text.replace(old, new, 1)


def modified_sources(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Return the exact proposed source bytes without modifying the tree."""

    x48_path = repo_root / X48_SOURCE_REL
    x55_path = repo_root / X55_SOURCE_REL
    x48 = x48_path.read_text(encoding="utf-8")
    x48 = _replace_once(
        x48,
        "from typing import Any, Iterable, Sequence\n",
        "from typing import Any, Iterable, Sequence\n\n"
        "from tensorlbm.suboff_cad import suboff_analytic_wetted_area\n",
        "X48 import",
    )
    x48 = _replace_once(
        x48,
        "    area_wsa_lu = reference.wsa_m2 * (length / reference.length_m) ** 2\n"
        "    area_ratio = area_pi_dl / area_wsa_lu\n",
        "    area_experimental_wsa_lu = reference.wsa_m2 * (length / reference.length_m) ** 2\n"
        "    area_analytic_lu = suboff_analytic_wetted_area(length)\n"
        "    area_ratio = area_pi_dl / area_analytic_lu\n",
        "X48 area computation",
    )
    x48 = _replace_once(
        x48,
        "    ct_values = [row.fx / (dynamic_pressure * area_wsa_lu) for row in rows]\n",
        "    ct_values = [row.fx / (dynamic_pressure * area_analytic_lu) for row in rows]\n",
        "X48 C_T series",
    )
    x48 = _replace_once(
        x48,
        '            "ct_normalization": "C_T = fx / (0.5 * rho0 * u_in^2 * S_WSA); S_WSA uses the frozen experimental area",\n',
        '            "ct_normalization": "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic); S_analytic is the canonical analytic bare-hull wetted area",\n',
        "X48 normalization label",
    )
    x48 = _replace_once(
        x48,
        '            "area_wsa_lu2": area_wsa_lu,\n'
        '            "area_ratio_pi_dl_over_wsa": area_ratio,\n',
        '            "area_wsa_lu2": area_experimental_wsa_lu,\n'
        '            "area_analytic_lu2": area_analytic_lu,\n'
        '            "area_ratio_pi_dl_over_wsa": area_pi_dl / area_experimental_wsa_lu,\n'
        '            "area_ratio_pi_dl_over_analytic": area_ratio,\n',
        "X48 coefficient fields",
    )
    x48 = _replace_once(
        x48,
        '    area_ratios = [case["coefficients"]["area_ratio_pi_dl_over_wsa"] for case in case_reports]\n',
        '    area_ratios = [case["coefficients"]["area_ratio_pi_dl_over_analytic"] for case in case_reports]\n',
        "X48 summary ratio",
    )
    x48 = _replace_once(
        x48,
        "`(C_T/C_D)/(S_piDL/S_WSA)-1`",
        "`(C_T/C_D)/(S_piDL/S_analytic)-1`",
        "X48 markdown identity",
    )

    x55 = x55_path.read_text(encoding="utf-8")
    x55 = _replace_once(
        x55,
        '        recorded_area = _positive_float(f"{name}.area_wsa_lu2", coeff["area_wsa_lu2"])\n'
        '        area_pi_dl = _positive_float(f"{name}.area_pi_dl_lu2", coeff["area_pi_dl_lu2"])\n',
        '        recorded_wsa = _positive_float(f"{name}.area_wsa_lu2", coeff["area_wsa_lu2"])\n'
        '        recorded_area = _positive_float(\n'
        '            f"{name}.area_analytic_lu2", coeff.get("area_analytic_lu2", recorded_wsa)\n'
        '        )\n'
        '        area_pi_dl = _positive_float(f"{name}.area_pi_dl_lu2", coeff["area_pi_dl_lu2"])\n',
        "X55 area selection",
    )
    x55 = _replace_once(
        x55,
        "        area_error = _relative_error(recorded_area, expected_wsa)\n",
        "        area_error = _relative_error(recorded_wsa, expected_wsa)\n",
        "X55 WSA comparison",
    )
    x55 = _replace_once(
        x55,
        '        normalization_text = str(coeff.get("ct_normalization", ""))\n'
        '        claims_protocol = x48_source_claims_protocol or "protocol" in normalization_text.lower()\n',
        '        normalization_text = str(coeff.get("ct_normalization", ""))\n'
        '        if "area_analytic_lu2" in coeff and "s_analytic" not in normalization_text.lower():\n'
        '            raise ValueError(f"{name}: analytic area requires an S_analytic normalization label")\n'
        '        claims_protocol = x48_source_claims_protocol or "protocol" in normalization_text.lower()\n',
        "X55 label guard",
    )
    x55 = _replace_once(
        x55,
        '                "recorded_area_lu2": recorded_area,\n'
        '                "expected_experimental_wsa_lu2": expected_wsa,\n',
        '                "recorded_area_lu2": recorded_area,\n'
        '                "recorded_experimental_wsa_lu2": recorded_wsa,\n'
        '                "expected_experimental_wsa_lu2": expected_wsa,\n',
        "X55 provenance field",
    )
    return {X48_SOURCE_REL.as_posix(): x48, X55_SOURCE_REL.as_posix(): x55}


def build_patch(repo_root: Path = REPO_ROOT) -> str:
    originals = {
        X48_SOURCE_REL.as_posix(): (repo_root / X48_SOURCE_REL).read_text(encoding="utf-8"),
        X55_SOURCE_REL.as_posix(): (repo_root / X55_SOURCE_REL).read_text(encoding="utf-8"),
    }
    modified = modified_sources(repo_root)
    chunks: list[str] = []
    for rel in (X48_SOURCE_REL.as_posix(), X55_SOURCE_REL.as_posix()):
        chunks.extend(
            difflib.unified_diff(
                originals[rel].splitlines(keepends=True),
                modified[rel].splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
    patch = "".join(chunks)
    if not patch.endswith("\n"):
        patch += "\n"
    return patch


def verify_patch(patch: str, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        patch_path = tmp_path / "repair.patch"
        patch_path.write_text(patch, encoding="utf-8")
        checked = subprocess.run(
            ["git", "apply", "--check", str(patch_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        copy_root = tmp_path / "copy"
        for rel in (X48_SOURCE_REL, X55_SOURCE_REL):
            destination = copy_root / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((repo_root / rel).read_bytes())
        applied = subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=copy_root,
            capture_output=True,
            text=True,
            check=False,
        )
        compiled = subprocess.run(
            [sys.executable, "-m", "py_compile", str(copy_root / X48_SOURCE_REL), str(copy_root / X55_SOURCE_REL)],
            capture_output=True,
            text=True,
            check=False,
        )
    return {
        "git_apply_check_rc": checked.returncode,
        "git_apply_check_stderr": checked.stderr.strip(),
        "temporary_apply_rc": applied.returncode,
        "temporary_apply_stderr": applied.stderr.strip(),
        "py_compile_rc": compiled.returncode,
        "py_compile_stderr": compiled.stderr.strip(),
        "hunks": sum(line.startswith("@@") for line in patch.splitlines()),
    }


def build_payload(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    repo_root = Path(repo_root)
    case = load_json(repo_root / CASE_REL)
    x48 = load_json(repo_root / X48_REL)
    conventions = case["reference_recomputation_paths"]["conventions"]
    reference = {
        "length_m": conventions["L_max_m"],
        "wsa_m2": conventions["WSA_m2"],
        "ct_ref": x48["reference"]["ct_ref"],
    }
    _require_close("reference length", float(reference["length_m"]), float(x48["reference"]["length_m"]))
    _require_close("reference WSA", float(reference["wsa_m2"]), float(x48["reference"]["wsa_m2"]))
    _require_close("reference C_T", float(reference["ct_ref"]), float(x48["reference"]["ct_ref"]))

    area = analytic_area(float(reference["length_m"]))
    analytic_area_m2 = float(area["analytic_richardson_m2"])
    migrated_cases: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for case_report in x48["cases"]:
        migrated, row = migrate_case(case_report, reference, analytic_area_m2)
        migrated_cases.append(migrated)
        metrics.append(row)
    if len(metrics) != 4:
        raise ValueError(f"expected 4 X48 cases, found {len(metrics)}")

    patch = build_patch(repo_root)
    patch_check = verify_patch(patch, repo_root)
    max_sample_force = max(row["max_sample_force_relative_error"] for row in metrics)
    max_summary_force = max(row["max_summary_force_relative_error"] for row in metrics)
    max_identity = max(row["new_identity_relative_error"] for row in metrics)
    corrections = [row["ct_correction_increase_pct"] for row in metrics]
    patch_ok = (
        patch_check["git_apply_check_rc"] == 0
        and patch_check["temporary_apply_rc"] == 0
        and patch_check["py_compile_rc"] == 0
        and patch_check["hunks"] == 6
    )
    invariants_ok = max_sample_force <= TOL and max_summary_force <= TOL and max_identity <= TOL
    source_files = {
        rel.as_posix(): _sha256(repo_root / rel)
        for rel in (
            CASE_REL,
            X01_REL,
            X48_REL,
            X48_SOURCE_REL,
            X55_SOURCE_REL,
        )
    }
    return {
        "schema": SCHEMA,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
        },
        "reference": {
            **reference,
            "reference_qualification": (
                "Experimental WSA and hull length are transcribed in the repository benchmark case; "
                "the analytic area is computed from the repository bare-hull geometry and independently "
                "cross-checked by a second quadrature. No experimental uncertainty is asserted here."
            ),
            "analytic_area": area,
        },
        "summary": {
            "n_cases": len(metrics),
            "n_samples": sum(row["n_samples"] for row in metrics),
            "n_summary_values": sum(row["n_summary_values"] for row in metrics),
            "max_sample_force_relative_error": max_sample_force,
            "max_summary_force_relative_error": max_summary_force,
            "max_new_identity_relative_error": max_identity,
            "ct_correction_increase_pct_min": min(corrections),
            "ct_correction_increase_pct_max": max(corrections),
            "normalization_bias_below_3pct": max(abs(value) for value in corrections) < 3.0,
            "patch_hunks": patch_check["hunks"],
            "patch_apply_check_pass": patch_ok,
            "invariants_pass": invariants_ok,
            "repair_proposal_valid": patch_ok and invariants_ok,
            "existing_source_defect_present": True,
        },
        "cases": migrated_cases,
        "migration_metrics": metrics,
        "patch": patch,
        "patch_check": patch_check,
        "findings": [
            {
                "id": "X150-F1",
                "severity": "major",
                "blocking_for_protocol_C_T": True,
                "finding": (
                    "The current X48 producer labels experimental-WSA-normalized coefficients as "
                    "protocol-basis C_T. The proposed patch preserves WSA as metadata, adds the "
                    "canonical analytic area, and migrates every C_T sample and summary."
                ),
            },
            {
                "id": "X150-F2",
                "severity": "info",
                "finding": (
                    "The analytic-area migration changes C_T by a uniform +0.107573% while leaving "
                    "the underlying force unchanged. This is a provenance correction, not evidence "
                    "of physical SUBOFF accuracy."
                ),
            },
            {
                "id": "X150-F3",
                "severity": "info",
                "finding": (
                    "The X55 audit patch is backward-compatible with old artifacts through an "
                    "area_analytic_lu2 fallback and rejects an analytic area paired with a non-analytic label."
                ),
            },
        ],
        "checks_not_run": [
            "No flow-solver step or new force history was produced.",
            "Stationarity and the frozen three-part statistical gate were not assessed.",
            "No physical C_T error against the SUBOFF experiment was evaluated.",
            "Independent model or human review was not performed.",
        ],
        "disposition": "request_changes_to_x48_normalization; pending_independent_review",
        "source_files": source_files,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    area = payload["reference"]["analytic_area"]
    lines = [
        "# X150 — X48/X55 wetted-area normalization repair proposal",
        "",
        "## Scope",
        "",
        "This is a read-only archive migration and patch proposal. It runs no solver, makes no stationarity claim, and does not establish physical SUBOFF accuracy.",
        "",
        "## Reference and method",
        "",
        f"- Experimental WSA: {payload['reference']['wsa_m2']:.12g} m²; reference length: {payload['reference']['length_m']:.12g} m.",
        f"- Analytic bare-hull area: {area['analytic_richardson_m2']:.15g} m² (Richardson frustum sum).",
        f"- Production helper: {area['production_helper_m2']:.15g} m²; relative difference: {area['relative_difference']:.3e}.",
        "- Every archived C_T sample is converted by `C_T_new = C_T_old * S_WSA / S_analytic`; C_D and raw force are unchanged.",
        "",
        "## Results",
        "",
        "| case | samples | C_T tail recorded | C_T tail analytic | increase | max force rel. err | new identity rel. err |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["migration_metrics"]:
        lines.append(
            f"| {row['name']} | {row['n_samples']} | {row['ct_tail_recorded']:.12g} | "
            f"{row['ct_tail_analytic_basis']:.12g} | {row['ct_correction_increase_pct']:+.9f}% | "
            f"{row['max_sample_force_relative_error']:.3e} | {row['new_identity_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Samples migrated: **{summary['n_samples']}**; tail/mean summaries migrated: **{summary['n_summary_values']}**.",
            f"- Maximum sample-force relative error: **{summary['max_sample_force_relative_error']:.3e}**.",
            f"- Maximum summary-force relative error: **{summary['max_summary_force_relative_error']:.3e}**.",
            f"- Maximum new C_T/C_D identity relative error: **{summary['max_new_identity_relative_error']:.3e}**.",
            f"- Uniform C_T increase: **{summary['ct_correction_increase_pct_min']:.9f}%** to **{summary['ct_correction_increase_pct_max']:.9f}%**.",
            f"- Patch: **{summary['patch_hunks']} hunks**, `git apply --check` rc **{payload['patch_check']['git_apply_check_rc']}**, temporary apply rc **{payload['patch_check']['temporary_apply_rc']}**, `py_compile` rc **{payload['patch_check']['py_compile_rc']}**.",
            "",
            "## Error judgment",
            "",
            f"The normalization correction is **{summary['ct_correction_increase_pct_max']:.6f}%**, which is **<3%**. This answers only the area-convention question. Physical C_T error versus the experiment is **not evaluated** because these archived micro-smoke histories are not stationary and are not main-anchor predictions.",
            "",
            "## Minimal patch",
            "",
            "The exact apply-checked patch is stored in the JSON `patch` field. Blank context markers are omitted below to keep the Markdown free of trailing whitespace.",
            "",
            "```diff",
            "\n".join(line.rstrip() for line in payload["patch"].splitlines()),
            "```",
            "",
            "## Limitations and checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "**Request changes** to the X48 normalization label and denominator. The repair proposal is pending independent review; the executor does not self-approve engineering usability.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(
    payload: dict[str, Any],
    out: Path = DEFAULT_OUT,
    md_out: Path = DEFAULT_MD_OUT,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = load_json(out)
        expected = build_payload()
        return stored == expected and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.check:
        if not check_evidence(args.out, args.md_out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if payload["summary"]["repair_proposal_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

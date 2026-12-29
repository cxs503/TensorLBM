#!/usr/bin/env python3
"""Trace production SUBOFF fast-path force histories to protocol-basis C_T.

The production ``tensorlbm.suboff_fast_cpu`` summary reports a momentum-
exchange force and a coefficient helper that uses a pi*D*L area.  The frozen
SUBOFF experiment uses a wetted-surface area.  This tool checks the raw force
history against the ``SRES`` summary and computes both coefficients from the
same force, without running a flow solver.

It is an integrity and normalisation gate, not a stationarity or physical
accuracy gate.  A passing micro-smoke only proves that the force history and
the two area conventions are wired consistently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "case.json"
VERDICT_PATH = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "verdict.json"
DEFAULT_TOLERANCE = 1.0e-12
DEFAULT_HISTORY_TOLERANCE = 1.0e-7
DEFAULT_STDOUT_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class FxRow:
    step: int
    fx: float
    fy: float
    fz: float


@dataclass(frozen=True)
class Reference:
    wsa_m2: float
    length_m: float
    ct_ref: float
    sources: dict[str, dict[str, str]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pointer_get(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"JSON pointer must start with '/': {pointer!r}")
    value = document
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            value = value[int(token)]
        elif isinstance(value, dict):
            value = value[token]
        else:
            raise KeyError(pointer)
    return value


def _finite_float(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(name: str, value: Any) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result <= 0 or numeric != float(result):
        raise ValueError(f"{name} must be a positive integer")
    return result


def load_reference(repo_root: Path = REPO_ROOT) -> Reference:
    """Load the frozen area, length, and AFF-1 anchor from repository JSON."""

    case_path = repo_root / "benchmarks" / "LBM-SUBOFF-BENCH" / "case.json"
    verdict_path = repo_root / "benchmarks" / "LBM-SUBOFF-BENCH" / "verdict.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    pointers = {
        "wsa_m2": "/reference_recomputation_paths/conventions/WSA_m2",
        "length_m": "/reference_recomputation_paths/conventions/L_max_m",
        "ct_ref": "/criteria/M1_primary_anchor_error/per_anchor/0/CT_ref_S0",
    }
    values = {
        "wsa_m2": _positive_float("WSA_m2", _pointer_get(case, pointers["wsa_m2"])),
        "length_m": _positive_float("L_max_m", _pointer_get(case, pointers["length_m"])),
        "ct_ref": _positive_float(
            "CT_ref_S0", _pointer_get(verdict, pointers["ct_ref"])
        ),
    }
    sources = {
        "wsa_m2": {
            "path": str(case_path.relative_to(repo_root)),
            "pointer": pointers["wsa_m2"],
            "sha256": _sha256(case_path),
        },
        "length_m": {
            "path": str(case_path.relative_to(repo_root)),
            "pointer": pointers["length_m"],
            "sha256": _sha256(case_path),
        },
        "ct_ref": {
            "path": str(verdict_path.relative_to(repo_root)),
            "pointer": pointers["ct_ref"],
            "sha256": _sha256(verdict_path),
        },
    }
    return Reference(values["wsa_m2"], values["length_m"], values["ct_ref"], sources)


def parse_sres(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse exactly one ``SRES`` record and require a final ``SDONE`` line."""

    records: list[dict[str, Any]] = []
    done = False
    last_nonempty = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        last_nonempty = stripped
        if stripped.startswith("SRES "):
            records.append(json.loads(stripped[5:]))
        elif stripped == "SDONE":
            done = True
        elif done:
            raise ValueError("non-empty output follows SDONE")
    if len(records) != 1:
        raise ValueError(f"expected exactly one SRES record, found {len(records)}")
    if not done or last_nonempty != "SDONE":
        raise ValueError("missing final SDONE line")
    record = records[0]
    if not isinstance(record, dict):
        raise ValueError("SRES payload must be a JSON object")
    return record, {"n_sres": len(records), "final_sdone": done}


def parse_fx_text(text: str) -> list[FxRow]:
    """Parse strict four-column ``step fx fy fz`` rows."""

    rows: list[FxRow] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if line_number == 1 and line.strip() == "# step fx fy fz":
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"fx line {line_number}: expected 4 columns, got {len(fields)}")
        try:
            step = int(fields[0])
        except ValueError as exc:
            raise ValueError(f"fx line {line_number}: step must be an integer") from exc
        if step <= 0 or str(step) != fields[0]:
            raise ValueError(f"fx line {line_number}: step must be a positive canonical integer")
        fx, fy, fz = (_finite_float(f"fx line {line_number} column {i}", fields[i]) for i in range(1, 4))
        rows.append(FxRow(step, fx, fy, fz))
    if not rows:
        raise ValueError("fx history is empty")
    return rows



def parse_fx_stdout(text: str) -> list[FxRow]:
    """Parse the production ``FX step=... fx=... fy=... fz=...`` lines."""

    pattern = re.compile(r"^FX step=(\d+) fx=(\S+) fy=(\S+) fz=(\S+)$")
    rows: list[FxRow] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.startswith("FX "):
            continue
        match = pattern.match(stripped)
        if match is None:
            raise ValueError(f"malformed FX stdout line {line_number}")
        step = int(match.group(1))
        if step <= 0 or str(step) != match.group(1):
            raise ValueError(f"FX stdout line {line_number}: invalid step")
        fx, fy, fz = (
            _finite_float(f"FX stdout line {line_number} column {i}", match.group(i))
            for i in range(2, 5)
        )
        rows.append(FxRow(step, fx, fy, fz))
    if not rows:
        raise ValueError("no FX rows in solver stdout")
    return rows

def expected_logged_steps(total_steps: int, log_every: int) -> list[int]:
    """Reproduce the production logging schedule, including first and last rows."""

    total = _positive_int("total_steps", total_steps)
    interval = _positive_int("log_every", log_every)
    steps = {1, total}
    steps.update(range(interval, total + 1, interval))
    return sorted(steps)


def _scaled_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    *,
    actual: Any = None,
    expected: Any = None,
    tolerance: float | None = None,
    detail: str = "",
) -> None:
    item: dict[str, Any] = {"name": name, "pass": bool(passed)}
    if actual is not None:
        item["actual"] = actual
    if expected is not None:
        item["expected"] = expected
    if tolerance is not None:
        item["tolerance"] = tolerance
    if detail:
        item["detail"] = detail
    checks.append(item)


def _tail(rows: Sequence[FxRow]) -> list[FxRow]:
    return list(rows[-max(1, len(rows) // 10) :])


def audit_case(
    name: str,
    sres: dict[str, Any],
    rows: Sequence[FxRow],
    reference: Reference,
    *,
    rho0: float = 1.0,
    log_every: int = 1,
    tolerance: float = DEFAULT_TOLERANCE,
    history_tolerance: float = DEFAULT_HISTORY_TOLERANCE,
    stdout_tolerance: float = DEFAULT_STDOUT_TOLERANCE,
    stdout_rows: Sequence[FxRow] | None = None,
) -> dict[str, Any]:
    """Audit one force history and return a JSON-serialisable report."""

    if not name:
        raise ValueError("case name must not be empty")
    if not rows:
        raise ValueError("fx history is empty")
    rho = _positive_float("rho0", rho0)
    interval = _positive_int("log_every", log_every)
    tol = _positive_float("tolerance", tolerance)
    history_tol = _positive_float("history_tolerance", history_tolerance)
    stdout_tol = _positive_float("stdout_tolerance", stdout_tolerance)
    if stdout_rows is None:
        raise ValueError("stdout_rows are required for the two-serialization cross-check")
    if not stdout_rows:
        raise ValueError("stdout FX history is empty")
    checks: list[dict[str, Any]] = []

    steps = _positive_int("SRES.steps", sres.get("steps"))
    length = _positive_float("SRES.L", sres.get("L"))
    u_in = _positive_float("SRES.u_in", sres.get("u_in"))
    r_over_l = _positive_float("SRES.r_over_l", sres.get("r_over_l"))
    grid = sres.get("grid")
    if not isinstance(grid, list) or len(grid) != 3:
        raise ValueError("SRES.grid must contain three integers")
    nz, ny, nx = (_positive_int(f"SRES.grid[{i}]", grid[i]) for i in range(3))
    n_cells = _positive_int("SRES.n_cells", sres.get("n_cells"))

    all_finite = all(math.isfinite(row.fx) and math.isfinite(row.fy) and math.isfinite(row.fz) for row in rows)
    _check(checks, "fx_all_finite", all_finite)
    _check(checks, "sres_finite_flag", sres.get("finite") is True, actual=sres.get("finite"), expected=True)
    _check(checks, "grid_cell_count", n_cells == nz * ny * nx, actual=n_cells, expected=nz * ny * nx)
    expected_grid = [int(round(2.1 * length)), int(round(2.1 * length)), int(round(6.0 * length))]
    _check(checks, "grid_shape_from_L", [nz, ny, nx] == expected_grid, actual=[nz, ny, nx], expected=expected_grid)

    observed_steps = [row.step for row in rows]
    expected_steps = expected_logged_steps(steps, interval)
    _check(
        checks,
        "logged_step_schedule",
        observed_steps == expected_steps,
        actual=observed_steps,
        expected=expected_steps,
        detail="production schedule: first step, every log_every, and final step",
    )
    _check(
        checks,
        "steps_strictly_increasing",
        all(a < b for a, b in zip(observed_steps, observed_steps[1:])),
    )
    _check(checks, "last_step_matches_summary", observed_steps[-1] == steps, actual=observed_steps[-1], expected=steps)

    stdout_steps = [row.step for row in stdout_rows]
    _check(
        checks,
        "stdout_step_schedule_matches_fx_file",
        stdout_steps == observed_steps,
        actual=stdout_steps,
        expected=observed_steps,
    )
    stdout_errors: list[float] = []
    for index, (file_row, stdout_row) in enumerate(zip(rows, stdout_rows)):
        for column in ("fx", "fy", "fz"):
            file_value = getattr(file_row, column)
            stdout_value = getattr(stdout_row, column)
            stdout_errors.append(_scaled_error(stdout_value, file_value))
    max_stdout_error = max(stdout_errors)
    _check(
        checks,
        "stdout_values_match_fx_file",
        max_stdout_error <= stdout_tol,
        actual=max_stdout_error,
        expected=0.0,
        tolerance=stdout_tol,
        detail="stdout uses .6e and fx file uses .7e serialization",
    )

    last = rows[-1]
    summary_last = _finite_float("SRES.fx_last", sres.get("fx_last"))
    last_error = _scaled_error(summary_last, last.fx)
    _check(checks, "fx_last_matches_history", last_error <= history_tol, actual=summary_last, expected=last.fx, tolerance=history_tol, detail=f"scaled_error={last_error:.17g}; raw fx text uses .7e serialization")

    tail = _tail(rows)
    tail_values = [row.fx for row in tail]
    tail_stats = {
        "fx_mean_tail": sum(tail_values) / len(tail_values),
        "fx_min_tail": min(tail_values),
        "fx_max_tail": max(tail_values),
    }
    summary_errors: dict[str, float] = {}
    for key, expected in tail_stats.items():
        actual = _finite_float(f"SRES.{key}", sres.get(key))
        error = _scaled_error(actual, expected)
        summary_errors[key] = error
        _check(checks, f"{key}_matches_history", error <= history_tol, actual=actual, expected=expected, tolerance=history_tol, detail=f"scaled_error={error:.17g}; raw fx text uses .7e serialization")

    dynamic_pressure = 0.5 * rho * u_in * u_in
    area_pi_dl = 2.0 * math.pi * r_over_l * length * length
    area_wsa_lu = reference.wsa_m2 * (length / reference.length_m) ** 2
    area_ratio = area_pi_dl / area_wsa_lu
    cd_values = [row.fx / (dynamic_pressure * area_pi_dl) for row in rows]
    ct_values = [row.fx / (dynamic_pressure * area_wsa_lu) for row in rows]
    cd_tail = sum(cd_values[-len(tail) :]) / len(tail)
    ct_tail = sum(ct_values[-len(tail) :]) / len(tail)
    measured_ratio = ct_tail / cd_tail
    ratio_error = _scaled_error(measured_ratio, area_ratio)
    _check(
        checks,
        "ct_over_cd_equals_area_ratio",
        ratio_error <= tol,
        actual=measured_ratio,
        expected=area_ratio,
        tolerance=tol,
        detail=f"scaled_error={ratio_error:.17g}",
    )

    ct_series_mean = sum(ct_values) / len(ct_values)
    cd_series_mean = sum(cd_values) / len(cd_values)
    anchor_error_pct = 100.0 * (ct_tail / reference.ct_ref - 1.0)
    mislabel_bias_pct = 100.0 * (cd_tail / ct_tail - 1.0)
    normalization_increase_pct = 100.0 * (ct_tail / cd_tail - 1.0)

    return {
        "name": name,
        "inputs": {
            "sres": sres,
            "rho0": rho,
            "log_every": interval,
            "n_fx_rows": len(rows),
            "n_fx_stdout_rows": len(stdout_rows),
            "tail_rows": len(tail),
            "raw_fx": [
                {"step": row.step, "fx": row.fx, "fy": row.fy, "fz": row.fz}
                for row in rows
            ],
        },
        "checks": checks,
        "summary": {
            "integrity_pass": all(item["pass"] for item in checks),
            "n_checks": len(checks),
            "n_pass": sum(item["pass"] for item in checks),
            "max_fx_summary_scaled_error": max(summary_errors.values()),
            "history_tolerance": history_tol,
            "stdout_tolerance": stdout_tol,
            "coefficient_tolerance": tol,
            "max_stdout_fx_scaled_error": max_stdout_error,
            "fx_last_scaled_error": last_error,
            "ct_over_cd_scaled_error": ratio_error,
        },
        "coefficients": {
            "ct_normalization": "C_T = fx / (0.5 * rho0 * u_in^2 * S_WSA); S_WSA uses the frozen experimental area",
            "cd_normalization": "C_D = fx / (0.5 * rho0 * u_in^2 * pi*D*L); D = 2*r_over_l*L",
            "dynamic_pressure": dynamic_pressure,
            "area_pi_dl_lu2": area_pi_dl,
            "area_wsa_lu2": area_wsa_lu,
            "area_ratio_pi_dl_over_wsa": area_ratio,
            "ct_over_cd_measured": measured_ratio,
            "cd_tail": cd_tail,
            "ct_tail": ct_tail,
            "cd_series_mean": cd_series_mean,
            "ct_series_mean": ct_series_mean,
            "ct_series": ct_values,
            "cd_series": cd_values,
            "normalization_increase_pct": normalization_increase_pct,
            "pi_dl_mislabel_bias_pct": mislabel_bias_pct,
            "ct_ref": reference.ct_ref,
            "ct_tail_anchor_rel_err_pct": anchor_error_pct,
            "anchor_error_is_diagnostic_only": True,
        },
        "scope": {
            "solver_run_by_this_tool": False,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
            "full_history_hash_verified_against_solver": False,
            "note": "A passing audit cross-checks all logged rows between stdout and fx text, checks summary consistency, and verifies coefficient normalisation. It cannot detect coordinated tampering of both serializations because the solver emits no full-history hash.",
        },
    }


def build_report(
    cases: Iterable[tuple[str, Path, Path]],
    reference: Reference,
    *,
    repo_root: Path = REPO_ROOT,
    rho0: float = 1.0,
    log_every: int = 1,
    generated_at: str | None = None,
    history_tolerance: float = DEFAULT_HISTORY_TOLERANCE,
    stdout_tolerance: float = DEFAULT_STDOUT_TOLERANCE,
) -> dict[str, Any]:
    """Audit all named cases and build one aggregate evidence payload."""

    case_reports: list[dict[str, Any]] = []
    input_files: dict[str, dict[str, str]] = {}
    for name, sres_path, fx_path in cases:
        sres_text = sres_path.read_text(encoding="utf-8")
        sres, parse_meta = parse_sres(sres_text)
        stdout_rows = parse_fx_stdout(sres_text)
        rows = parse_fx_text(fx_path.read_text(encoding="utf-8"))
        report = audit_case(
            name,
            sres,
            rows,
            reference,
            rho0=rho0,
            log_every=log_every,
            history_tolerance=history_tolerance,
            stdout_tolerance=stdout_tolerance,
            stdout_rows=stdout_rows,
        )
        report["inputs"]["sres_parse"] = parse_meta
        report["inputs"]["files"] = {
            "sres": {"path": sres_path.name, "sha256": _sha256(sres_path)},
            "fx": {"path": fx_path.name, "sha256": _sha256(fx_path)},
        }
        case_reports.append(report)
        input_files[name] = {
            "sres_sha256": _sha256(sres_path),
            "fx_sha256": _sha256(fx_path),
        }
    if not case_reports:
        raise ValueError("at least one case is required")

    area_ratios = [case["coefficients"]["area_ratio_pi_dl_over_wsa"] for case in case_reports]
    increases = [case["coefficients"]["normalization_increase_pct"] for case in case_reports]
    biases = [case["coefficients"]["pi_dl_mislabel_bias_pct"] for case in case_reports]
    max_fx_error = max(case["summary"]["max_fx_summary_scaled_error"] for case in case_reports)
    max_stdout_error = max(case["summary"]["max_stdout_fx_scaled_error"] for case in case_reports)
    max_ratio_error = max(case["summary"]["ct_over_cd_scaled_error"] for case in case_reports)
    return {
        "schema": "suboff-fast-force-ct-audit/v1",
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "reference": {
            "wsa_m2": reference.wsa_m2,
            "length_m": reference.length_m,
            "ct_ref": reference.ct_ref,
            "sources": reference.sources,
        },
        "settings": {
            "rho0": float(rho0),
            "log_every": int(log_every),
            "history_tolerance": float(history_tolerance),
            "stdout_tolerance": float(stdout_tolerance),
            "coefficient_tolerance": DEFAULT_TOLERANCE,
        },
        "input_files": input_files,
        "cases": case_reports,
        "summary": {
            "n_cases": len(case_reports),
            "n_integrity_pass": sum(case["summary"]["integrity_pass"] for case in case_reports),
            "overall_integrity_pass": all(case["summary"]["integrity_pass"] for case in case_reports),
            "max_fx_summary_scaled_error": max_fx_error,
            "history_tolerance": float(history_tolerance),
            "stdout_tolerance": float(stdout_tolerance),
            "coefficient_tolerance": DEFAULT_TOLERANCE,
            "max_stdout_fx_scaled_error": max_stdout_error,
            "max_ct_over_cd_scaled_error": max_ratio_error,
            "area_ratio_min": min(area_ratios),
            "area_ratio_max": max(area_ratios),
            "normalization_increase_pct_min": min(increases),
            "normalization_increase_pct_max": max(increases),
            "pi_dl_mislabel_bias_pct_min": min(biases),
            "pi_dl_mislabel_bias_pct_max": max(biases),
        },
        "scope": {
            "solver_run_by_this_tool": False,
            "remote_run": False,
            "stationarity_assessed": False,
            "suboff_ct_accuracy_claim": False,
            "full_history_hash_verified_against_solver": False,
            "note": "Micro-smoke coefficient values are diagnostic. Stdout/fx rows use .6e/.7e serialization and are cross-checked at 1e-6; summary comparisons use 1e-7; the coefficient identity uses 1e-12. Coordinated tampering of both serializations is not detectable without a solver-emitted hash.",
        },
    }


def build_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable evidence table."""

    summary = report["summary"]
    ref = report["reference"]
    lines = [
        "# X48 — SUBOFF fast-path force-history to C_T audit",
        "",
        "## Scope",
        "",
        "This audit reads production `SRES` summaries and raw `fx` histories. It does not run a solver, assess stationarity, or claim SUBOFF physical accuracy.",
        "",
        f"Frozen reference loaded from repository JSON: WSA = {ref['wsa_m2']:.12g} m², L = {ref['length_m']:.12g} m, C_T_ref = {ref['ct_ref']:.15g}.",
        "",
        "## Results",
        "",
        "| case | rows | integrity | max fx summary error | max C_T/C_D error | C_D tail | C_T tail | πDL→WSA increase (%) | πDL mislabel bias (%) | anchor error (%) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in report["cases"]:
        coeff = case["coefficients"]
        lines.append(
            "| {name} | {rows} | {ok} | {fxerr:.3e} | {ratioerr:.3e} | {cd:.9e} | {ct:.9e} | {inc:.9f} | {bias:.9f} | {anchor:.6f} |".format(
                name=case["name"],
                rows=case["inputs"]["n_fx_rows"],
                ok="PASS" if case["summary"]["integrity_pass"] else "FAIL",
                fxerr=case["summary"]["max_fx_summary_scaled_error"],
                ratioerr=case["summary"]["ct_over_cd_scaled_error"],
                cd=coeff["cd_tail"],
                ct=coeff["ct_tail"],
                inc=coeff["normalization_increase_pct"],
                bias=coeff["pi_dl_mislabel_bias_pct"],
                anchor=coeff["ct_tail_anchor_rel_err_pct"],
            )
        )
    lines.extend(
        [
            "",
            f"Overall integrity pass: **{summary['overall_integrity_pass']}** ({summary['n_integrity_pass']}/{summary['n_cases']} cases).",
            "",
            f"All logged rows are cross-checked between stdout (`.6e`) and the `fx` file (`.7e`): maximum scaled error {summary['max_stdout_fx_scaled_error']:.6e} against {summary['stdout_tolerance']:.1e}.",
            f"The maximum summary/history scaled error is {summary['max_fx_summary_scaled_error']:.6e} against the derived {summary['history_tolerance']:.1e} bound; a raw 1e-12 comparison is not resolvable from this text format.",
            f"The coefficient identity is checked separately: maximum `(C_T/C_D)/(S_piDL/S_WSA)-1` scaled error is {summary['max_ct_over_cd_scaled_error']:.6e} against {summary['coefficient_tolerance']:.1e}.",
            "The solver emits no full-history cryptographic hash, so coordinated tampering of both stdout and the fx file remains outside this gate.",
            "",
            "The anchor-error column is diagnostic only: these are short local micro-smokes and are not stationary. The gated result is the force-history/normalisation identity, not agreement with the experiment.",
            "",
            "## Reproduction",
            "",
            "The JSON evidence embeds the raw rows, `SRES` payloads, input hashes, source pointers, and every check. Reproduce the four cases from the repository root with:",
            "",
            "```bash",
            "mkdir -p runs/x48",
            "for L in 12 20; do",
            "  for INIT in uniform rest; do",
            "    NAME=L${L}_${INIT}",
            "    PYTHONPATH=src python3 -m tensorlbm.suboff_fast_cpu --L \"$L\" --steps 40 --log-every 1 --threads 2 --pin none --init \"$INIT\" --fx-file \"runs/x48/${NAME}.fx.txt\" --tag \"x48_${NAME}\" > \"runs/x48/${NAME}.sres.txt\"",
            "  done",
            "done",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x48_fast_force_ct.py \\",
            "  --case L12_uniform runs/x48/L12_uniform.sres.txt runs/x48/L12_uniform.fx.txt \\",
            "  --case L12_rest runs/x48/L12_rest.sres.txt runs/x48/L12_rest.fx.txt \\",
            "  --case L20_uniform runs/x48/L20_uniform.sres.txt runs/x48/L20_uniform.fx.txt \\",
            "  --case L20_rest runs/x48/L20_rest.sres.txt runs/x48/L20_rest.fx.txt \\",
            "  --output docs/suboff_accuracy/X48_fast_force_ct.json \\",
            "  --markdown docs/suboff_accuracy/X48_fast_force_ct.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", nargs=3, action="append", metavar=("NAME", "SRES", "FX"), help="named SRES stdout file and fx history; repeat for multiple cases")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--rho0", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--history-tolerance", type=float, default=DEFAULT_HISTORY_TOLERANCE)
    parser.add_argument("--stdout-tolerance", type=float, default=DEFAULT_STDOUT_TOLERANCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true", help="print a compact JSON summary and return 0/1")
    args = parser.parse_args(argv)
    if not args.case:
        parser.error("at least one --case NAME SRES FX is required")
    try:
        reference = load_reference(args.repo_root)
        report = build_report(
            [(name, Path(sres), Path(fx)) for name, sres, fx in args.case],
            reference,
            repo_root=args.repo_root,
            rho0=args.rho0,
            log_every=args.log_every,
            history_tolerance=args.history_tolerance,
            stdout_tolerance=args.stdout_tolerance,
        )
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.check:
        print(json.dumps(report["summary"], ensure_ascii=False, allow_nan=False))
        return 0 if report["summary"]["overall_integrity_pass"] else 1
    if args.output is None or args.markdown is None:
        parser.error("--output and --markdown are required unless --check is used")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown.write_text(build_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, allow_nan=False))
    return 0 if report["summary"]["overall_integrity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

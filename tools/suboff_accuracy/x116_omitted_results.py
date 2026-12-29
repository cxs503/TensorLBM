from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-accuracy-x116-omitted-result-closure/v1"
ROOT = Path(__file__).resolve().parents[2]
X65_PATH = "docs/suboff_accuracy/X65_x02_completeness_audit.json"
X02_PATH = "docs/suboff_accuracy/X02_literature_table.json"
OUT_JSON = "docs/suboff_accuracy/X116_omitted_result_closure.json"
OUT_MD = "docs/suboff_accuracy/X116_omitted_result_closure.md"
OUT_VERIFICATION = "docs/suboff_accuracy/X116_verification.json"

STATIONARITY_THRESHOLDS = {
    "warmup_flow_through": (2.0, "min"),
    "sample_fraction": (0.20, "min"),
    "half_mean_drift_pct": (2.0, "max"),
    "linear_trend_pct": (1.0, "max"),
    "ci95_pct": (1.0, "max"),
}

MUTATION_IDS = (
    "ct_value_drift",
    "source_hash",
    "source_pointer",
    "source_path_traversal",
    "record_role",
    "run_unit_id",
    "re_value",
    "stationarity_status",
    "comparable_true",
    "gate_eligible_true",
    "rel_err_drift",
    "summary_count",
    "missing_row",
    "extra_row",
    "nonfinite_ct",
    "boolean_ct",
    "x65_hash_match_false",
    "duplicate_group_membership",
    "normalization_class",
    "missing_source",
    "threshold_direction",
    "row_order",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _load_json_strict(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_reject_duplicate_keys)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _pointer_tokens(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _resolve_pointer(data: Any, pointer: str) -> Any:
    node = data
    for token in _pointer_tokens(pointer):
        if isinstance(node, list):
            node = node[int(token)]
        elif isinstance(node, dict):
            node = node[token]
        else:
            raise KeyError(token)
    return node


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _safe_source(root: Path, rel: str) -> Path:
    path = (root / rel).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("source path escapes repository root") from exc
    return path


def _parse_float(pattern: str, text: str, label: str) -> float:
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"could not parse {label}")
    return float(match.group(1))


def _assess_stationarity(
    metrics: dict[str, Any],
    provenance: dict[str, Any],
    *,
    extra_failed: list[str] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    failed = list(extra_failed or [])
    missing: list[str] = []
    checked: dict[str, Any] = {}
    for name, (threshold, direction) in STATIONARITY_THRESHOLDS.items():
        value = metrics.get(name)
        if not _finite_number(value):
            missing.append(name)
            continue
        value = float(value)
        checked[name] = value
        if direction == "min" and value < threshold:
            failed.append(f"{name}<{threshold}")
        elif direction == "max" and value > threshold:
            failed.append(f"{name}>{threshold}")
    if failed:
        status = "未定常"
    elif missing:
        status = "WITHHELD"
    else:
        status = "定常"
    out: dict[str, Any] = {
        "status": status,
        "failed_checks": failed,
        "missing_checks": missing,
        "metrics": metrics,
        "checked_metrics": checked,
        "provenance": provenance,
        "thresholds": {
            "min_warmup_flow_through": 2.0,
            "min_sample_fraction": 0.20,
            "max_half_mean_drift_pct": 2.0,
            "max_linear_trend_pct": 1.0,
            "max_ci95_pct": 1.0,
        },
    }
    if note:
        out["note"] = note
    return out


def _base_metadata(
    *,
    family: str,
    configuration: str,
    run_unit_id: str,
    hull_type: str,
    appendages: bool,
    normalization_class: str,
    ct_normalization: str,
    re_value: float,
    re_pointer: str,
    steps: int,
    steps_pointer: str,
) -> dict[str, Any]:
    return {
        "family": family,
        "configuration": configuration,
        "run_unit_id": run_unit_id,
        "hull_type": hull_type,
        "appendages": appendages,
        "normalization_class": normalization_class,
        "ct_normalization": ct_normalization,
        "Re": float(re_value),
        "Re_provenance": {"pointer": re_pointer},
        "steps": int(steps),
        "steps_provenance": {"pointer": steps_pointer},
    }


def _sail_metadata(data: dict[str, Any], pointer: str) -> dict[str, Any]:
    match = re.search(r"/tiers/(\d+)/Cd_total$", pointer)
    if not match:
        raise ValueError(f"unexpected sail pointer: {pointer}")
    tier = match.group(1)
    formula = str(_resolve_pointer(data, "/reference/formula"))
    re_value = _parse_float(r"Re=([0-9.]+)", formula, "sail Reynolds number")
    config_text = str(_resolve_pointer(data, "/configuration/lattice_collision"))
    u_lb = _parse_float(r"u_lb=([0-9.]+)", config_text, "sail lattice speed")
    boundary = str(_resolve_pointer(data, "/configuration/boundary_misc"))
    force_interval = int(_parse_float(r"force_sample_interval=([0-9.]+)", boundary, "force sample interval"))
    window_samples = int(
        _resolve_pointer(data, f"/e2_standard_verdict_PASS/tiers/L{tier}/window_samples")
    )
    steps = int(_resolve_pointer(data, f"/formal_mix50_verdict_FAIL/tiers/{tier}/steps"))
    sample_steps = window_samples * force_interval
    warmup_steps = steps - sample_steps
    warmup_ft = warmup_steps * u_lb / float(tier)
    sample_fraction = sample_steps / steps
    drift = float(_resolve_pointer(data, f"/formal_mix50_verdict_FAIL/tiers/{tier}/drift_pct"))
    metrics = {
        "warmup_flow_through": warmup_ft,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": drift,
        "linear_trend_pct": None,
        "ci95_pct": None,
    }
    provenance = {
        "warmup_flow_through": {
            "derived_from": [
                f"/formal_mix50_verdict_FAIL/tiers/{tier}/steps",
                f"/e2_standard_verdict_PASS/tiers/L{tier}/window_samples",
                "/configuration/boundary_misc",
                "/configuration/lattice_collision",
            ]
        },
        "sample_fraction": {
            "derived_from": [
                f"/formal_mix50_verdict_FAIL/tiers/{tier}/steps",
                f"/e2_standard_verdict_PASS/tiers/L{tier}/window_samples",
                "/configuration/boundary_misc",
            ]
        },
        "half_mean_drift_pct": {
            "pointer": f"/formal_mix50_verdict_FAIL/tiers/{tier}/drift_pct"
        },
        "linear_trend_pct": {"missing": "source does not store the protocol trend diagnostic"},
        "ci95_pct": {"missing": "source does not store the protocol block CI95 diagnostic"},
    }
    meta = _base_metadata(
        family="SAIL_E2_ARCHIVE",
        configuration=f"with_sail/L{tier}/mix50",
        run_unit_id=f"sail_e2:L{tier}:mix50",
        hull_type="with_sail",
        appendages=True,
        normalization_class="piDL_plus_appendage",
        ct_normalization="pi*D*L plus sail own area",
        re_value=re_value,
        re_pointer="/reference/formula",
        steps=steps,
        steps_pointer=f"/formal_mix50_verdict_FAIL/tiers/{tier}/steps",
    )
    meta["stationarity"] = _assess_stationarity(
        metrics,
        provenance,
        note="The archive stores drift but not the protocol trend and block CI95; status is WITHHELD.",
    )
    return meta


def _re1000_metadata(data: dict[str, Any]) -> dict[str, Any]:
    re_value = float(_resolve_pointer(data, "/reference/Re"))
    steps = int(_resolve_pointer(data, "/primary_config/n_steps"))
    window_steps = int(_resolve_pointer(data, "/primary_config/window_steps"))
    sample_fraction = window_steps / steps
    metrics = {
        "warmup_flow_through": None,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": None,
        "linear_trend_pct": None,
        "ci95_pct": None,
    }
    provenance = {
        "warmup_flow_through": {"missing": "source does not store lattice speed and hull length together"},
        "sample_fraction": {
            "derived_from": ["/primary_config/window_steps", "/primary_config/n_steps"]
        },
        "half_mean_drift_pct": {"missing": "source convergence windows are not the protocol split-half diagnostic"},
        "linear_trend_pct": {"missing": "source does not store the protocol trend diagnostic"},
        "ci95_pct": {"missing": "source does not store the protocol block CI95 diagnostic"},
    }
    meta = _base_metadata(
        family="RE1000_BARE",
        configuration="bare_hull/L80/mix50",
        run_unit_id="re1000:L80:mix50",
        hull_type="bare_hull",
        appendages=False,
        normalization_class="piDL",
        ct_normalization="pi*D*L wetted area",
        re_value=re_value,
        re_pointer="/reference/Re",
        steps=steps,
        steps_pointer="/primary_config/n_steps",
    )
    meta["stationarity"] = _assess_stationarity(
        metrics,
        provenance,
        note="The source verdict uses a Blasius comparison; the frozen protocol triple is incomplete.",
    )
    return meta


def _amr_metadata(data: dict[str, Any], *, resladder: bool) -> dict[str, Any]:
    arm = str(data["arm"])
    re_value = float(data["reynolds_coarse"])
    steps = int(data["steps_completed"])
    flow_passes = float(data["flow_passes"])
    window = data.get("window") or {}
    window_steps = window.get("steps") or [None, None]
    sample_fraction = None
    if (
        len(window_steps) == 2
        and _finite_number(window_steps[0])
        and _finite_number(window_steps[1])
        and steps > 0
    ):
        sample_fraction = (float(window_steps[1]) - float(window_steps[0])) / steps
    metrics = {
        "warmup_flow_through": None,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": None,
        "linear_trend_pct": None,
        "ci95_pct": None,
        "total_flow_passes": flow_passes,
    }
    provenance = {
        "warmup_flow_through": {"missing": "source stores total flow passes, not post-warmup flow passes"},
        "sample_fraction": {
            "derived_from": ["/window/steps", "/steps_completed"]
            if sample_fraction is not None
            else []
        },
        "half_mean_drift_pct": {"missing": "source drift is for ct_bgsub/D_QW, not the protocol ct split-half"},
        "linear_trend_pct": {"missing": "source does not store the protocol trend diagnostic"},
        "ci95_pct": {"missing": "source does not store the protocol block CI95 diagnostic"},
        "total_flow_passes": {"pointer": "/flow_passes"},
    }
    extra_failed = ["total_flow_passes<2.0"] if flow_passes < 2.0 else []
    if resladder:
        rung = str(data.get("rung", arm))
        meta = _base_metadata(
            family="AMR_RESLADDER",
            configuration=f"bare_hull_AMR/resladder_{rung}/Re={re_value:.6g}",
            run_unit_id=f"amr_resladder:{rung}",
            hull_type="bare_hull",
            appendages=False,
            normalization_class="amr_fine_wetted_area",
            ct_normalization="AMR fine-grid wetted area in lattice units",
            re_value=re_value,
            re_pointer="/reynolds_coarse",
            steps=steps,
            steps_pointer="/steps_completed",
        )
    else:
        meta = _base_metadata(
            family="AMR_ARM",
            configuration=f"bare_hull_AMR/{arm}/Re={re_value:.6g}",
            run_unit_id=f"amr_arm:{arm}",
            hull_type="bare_hull",
            appendages=False,
            normalization_class="amr_fine_wetted_area",
            ct_normalization="AMR fine-grid wetted area in lattice units",
            re_value=re_value,
            re_pointer="/reynolds_coarse",
            steps=steps,
            steps_pointer="/steps_completed",
        )
    meta["stationarity"] = _assess_stationarity(
        metrics,
        provenance,
        extra_failed=extra_failed,
        note="Total flow passes below two already falsify the warm-up requirement; other protocol diagnostics are absent.",
    )
    return meta


def _tau_metadata(data: dict[str, Any]) -> dict[str, Any]:
    arm = str(data["arm"])
    re_value = float(data["re_lattice_actual"])
    steps = int(data["n_steps_done"])
    u_lb = float(data["u_lb_actual"])
    domain_lu = float(data["domain_lu"])
    total_flow_passes = steps * u_lb / domain_lu
    metrics = {
        "warmup_flow_through": None,
        "sample_fraction": None,
        "half_mean_drift_pct": None,
        "linear_trend_pct": None,
        "ci95_pct": None,
        "total_flow_passes": total_flow_passes,
    }
    provenance = {
        "warmup_flow_through": {"missing": "source does not separate warm-up from sampling"},
        "sample_fraction": {"missing": "source does not store a protocol sampling window"},
        "half_mean_drift_pct": {"missing": "source does not store the protocol split-half diagnostic"},
        "linear_trend_pct": {"missing": "source does not store the protocol trend diagnostic"},
        "ci95_pct": {"missing": "source does not store the protocol block CI95 diagnostic"},
        "total_flow_passes": {
            "derived_from": ["/n_steps_done", "/u_lb_actual", "/domain_lu"]
        },
    }
    extra_failed = ["total_flow_passes<2.0"] if total_flow_passes < 2.0 else []
    meta = _base_metadata(
        family="TAU_LADDER_L16",
        configuration=f"with_sail/L16/tau={float(data['tau_actual']):.6g}/Re={re_value:.6g}",
        run_unit_id=f"tau_ladder_L16:{arm}",
        hull_type="with_sail",
        appendages=True,
        normalization_class="voxel_or_fallback_wetted_area",
        ct_normalization="geometry wetted area with resolution-squared fallback",
        re_value=re_value,
        re_pointer="/re_lattice_actual",
        steps=steps,
        steps_pointer="/n_steps_done",
    )
    meta["stationarity"] = _assess_stationarity(
        metrics,
        provenance,
        extra_failed=extra_failed,
        note="The 200-step L16 run has only 0.625 total flow passes and no protocol sampling diagnostics.",
    )
    return meta


def _metadata_for(path: str, data: dict[str, Any], pointer: str) -> dict[str, Any]:
    if path.endswith("suboff_w30/inputs/result.json") or path.endswith(
        "verified/suboff_sail_resistance/result.json"
    ):
        return _sail_metadata(data, pointer)
    if path.endswith("verified/suboff_re1000/result.json"):
        return _re1000_metadata(data)
    if "/amr_arms/" in path:
        return _amr_metadata(data, resladder=False)
    if "/amr_resladder_arms/" in path:
        return _amr_metadata(data, resladder=True)
    if "/tau_ladder_cpu_staging/" in path:
        return _tau_metadata(data)
    raise ValueError(f"unhandled source family: {path}")


def _record_role(path: str, pointer: str) -> str:
    if "/window/windows/" in pointer:
        return "subwindow_diagnostic"
    if path.endswith("verified/suboff_sail_resistance/result.json"):
        return "duplicate_archive_summary"
    return "run_summary"


def _x65_index(root: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    data = _load_json(root / X65_PATH)
    files = {item["path"]: item["sha256"] for item in data["corpus_scan"]["files"]}
    omitted = data["corpus_scan"]["omitted_primary_result_files"]
    return files, omitted


def _x02_covered(root: Path) -> set[tuple[str, str]]:
    data = _load_json(root / X02_PATH)
    return {
        (row["source"]["path"], row["source"]["pointer"])
        for row in data["simulation_rows"]
    }


def build_evidence(root: Path = ROOT) -> dict[str, Any]:
    x65_hashes, omitted_files = _x65_index(root)
    x02_covered = _x02_covered(root)
    x02 = _load_json(root / X02_PATH)
    gate_ct = float(x02["reference"]["gate_C_T"])
    gate_re = float(x02["reference"]["gate_Re"])
    if gate_ct != 0.003142 or gate_re != 1.1647e7:
        raise ValueError("frozen main-anchor reference changed")

    rows: list[dict[str, Any]] = []
    source_summaries: dict[str, dict[str, Any]] = {}
    x65_values: dict[tuple[str, str], float] = {}
    for file_entry in omitted_files:
        path = file_entry["path"]
        source_path = _safe_source(root, path)
        source_hash = _sha256_file(source_path)
        data = _load_json(source_path)
        file_pointers = file_entry["pointers"]
        source_summaries[path] = {
            "path": path,
            "sha256": source_hash,
            "x65_sha256": x65_hashes.get(path),
            "x65_hash_match": source_hash == x65_hashes.get(path),
            "n_pointers": len(file_pointers),
            "run_unit_ids": set(),
        }
        for candidate in file_pointers:
            pointer = candidate["pointer"]
            value = _resolve_pointer(data, pointer)
            if not _finite_number(value):
                raise ValueError(f"non-finite or non-numeric C_T at {path}{pointer}")
            value = float(value)
            if value != float(candidate["value"]):
                raise ValueError(f"X65 value mismatch at {path}{pointer}")
            x65_values[(path, pointer)] = float(candidate["value"])
            meta = _metadata_for(path, data, pointer)
            role = _record_role(path, pointer)
            if role == "subwindow_diagnostic":
                stationarity = {
                    "status": "not_applicable_subwindow",
                    "failed_checks": [],
                    "missing_checks": [],
                    "metrics": {},
                    "checked_metrics": {},
                    "provenance": {},
                    "thresholds": meta["stationarity"]["thresholds"],
                    "note": "A subwindow is a diagnostic partition, not an independent C_T run.",
                }
            else:
                stationarity = meta["stationarity"]
            rel_err = (value - gate_ct) / gate_ct * 100.0
            reasons: list[str] = []
            if meta["hull_type"] != "bare_hull":
                reasons.append("hull configuration is not AFF-1 bare hull")
            if meta["appendages"]:
                reasons.append("appendages are present")
            if meta["normalization_class"] != "analytic_bare_wetted_area":
                reasons.append("C_T normalization is not the analytic bare-hull wetted area")
            if not math.isclose(meta["Re"], gate_re, rel_tol=1e-6, abs_tol=0.0):
                reasons.append("Re does not match the main anchor")
            if role != "run_summary":
                reasons.append("record is not the canonical run summary")
            comparable = not reasons
            stationary = stationarity["status"] == "定常"
            row = {
                "row_id": f"x116:{len(rows) + 1:03d}",
                "source": {"path": path, "pointer": pointer, "sha256": source_hash},
                "key": candidate["key"],
                "C_T": value,
                "C_T_ref": gate_ct,
                "rel_err_pct": rel_err,
                "within_5pct_arithmetic": abs(rel_err) <= 5.0,
                "within_3pct_arithmetic": abs(rel_err) <= 3.0,
                "record_role": role,
                "run_unit_id": meta["run_unit_id"],
                "family": meta["family"],
                "configuration": meta["configuration"],
                "hull_type": meta["hull_type"],
                "appendages": meta["appendages"],
                "normalization_class": meta["normalization_class"],
                "ct_normalization": meta["ct_normalization"],
                "Re": meta["Re"],
                "Re_provenance": meta["Re_provenance"],
                "steps": meta["steps"],
                "steps_provenance": meta["steps_provenance"],
                "stationarity": stationarity,
                "comparable_to_main_anchor": comparable,
                "comparability_reasons": reasons,
                "gate_eligible": bool(comparable and stationary and abs(rel_err) <= 5.0),
                "covered_by_x02": (path, pointer) in x02_covered,
                "x65_value_match": value == x65_values[(path, pointer)],
                "duplicate_group_id": None,
                "canonical_row_id": None,
            }
            rows.append(row)
            source_summaries[path]["run_unit_ids"].add(meta["run_unit_id"])

    by_value: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        by_value.setdefault(row["C_T"], []).append(row)
    duplicate_groups: list[dict[str, Any]] = []
    cross_file_groups = 0
    within_run_groups = 0
    for value, group in by_value.items():
        if len(group) < 2:
            continue
        group_id = f"dup{len(duplicate_groups) + 1:03d}"
        paths = {row["source"]["path"] for row in group}
        run_units = {row["run_unit_id"] for row in group}
        if len(paths) > 1:
            kind = "cross_file_archive_duplicate"
            cross_file_groups += 1
        elif len(run_units) == 1:
            kind = "within_run_repeated_window"
            within_run_groups += 1
        else:
            kind = "cross_run_exact_value_collision"
        canonical = group[0]
        for row in group:
            row["duplicate_group_id"] = group_id
            row["canonical_row_id"] = canonical["row_id"]
        duplicate_groups.append(
            {
                "duplicate_group_id": group_id,
                "kind": kind,
                "C_T": value,
                "n_rows": len(group),
                "row_ids": [row["row_id"] for row in group],
                "canonical_row_id": canonical["row_id"],
                "source_pointers": [
                    f"{row['source']['path']}#{row['source']['pointer']}" for row in group
                ],
            }
        )

    for summary in source_summaries.values():
        summary["run_unit_ids"] = sorted(summary["run_unit_ids"])
        summary["n_unique_run_units"] = len(summary["run_unit_ids"])

    unique_runs: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["record_role"] == "subwindow_diagnostic":
            continue
        current = unique_runs.get(row["run_unit_id"])
        if current is None:
            unique_runs[row["run_unit_id"]] = row
        elif current["C_T"] != row["C_T"]:
            raise ValueError(f"conflicting summaries for {row['run_unit_id']}")

    status_counts: dict[str, int] = {}
    for row in unique_runs.values():
        status = row["stationarity"]["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    closest = min(rows, key=lambda row: abs(row["rel_err_pct"]))
    summary = {
        "n_files": len(source_summaries),
        "n_pointers": len(rows),
        "n_unique_run_units": len(unique_runs),
        "n_run_summary_rows": sum(row["record_role"] == "run_summary" for row in rows),
        "n_duplicate_archive_summary_rows": sum(
            row["record_role"] == "duplicate_archive_summary" for row in rows
        ),
        "n_subwindow_rows": sum(row["record_role"] == "subwindow_diagnostic" for row in rows),
        "n_cross_file_duplicate_groups": cross_file_groups,
        "n_within_run_duplicate_groups": within_run_groups,
        "n_exact_duplicate_groups": len(duplicate_groups),
        "n_unique_numeric_values": len(by_value),
        "n_x65_hash_matches": sum(item["x65_hash_match"] for item in source_summaries.values()),
        "n_x65_value_matches": sum(row["x65_value_match"] for row in rows),
        "n_x02_covered_pointers": sum(row["covered_by_x02"] for row in rows),
        "n_comparable_main_anchor_rows": sum(
            row["comparable_to_main_anchor"] for row in rows
        ),
        "n_stationary_unique_run_units": status_counts.get("定常", 0),
        "n_withheld_unique_run_units": status_counts.get("WITHHELD", 0),
        "n_not_stationary_unique_run_units": status_counts.get("未定常", 0),
        "n_gate_eligible_rows": sum(row["gate_eligible"] for row in rows),
        "n_arithmetic_within_5pct": sum(row["within_5pct_arithmetic"] for row in rows),
        "n_arithmetic_within_3pct": sum(row["within_3pct_arithmetic"] for row in rows),
        "closest_arithmetic_row": {
            "row_id": closest["row_id"],
            "run_unit_id": closest["run_unit_id"],
            "C_T": closest["C_T"],
            "rel_err_pct": closest["rel_err_pct"],
            "stationarity": closest["stationarity"]["status"],
            "comparable": closest["comparable_to_main_anchor"],
        },
    }

    expected_counts = {
        "n_files": 19,
        "n_pointers": 67,
        "n_unique_run_units": 20,
        "n_duplicate_archive_summary_rows": 3,
        "n_subwindow_rows": 44,
        "n_cross_file_duplicate_groups": 3,
        "n_within_run_duplicate_groups": 14,
        "n_gate_eligible_rows": 0,
    }
    for key, expected in expected_counts.items():
        if summary[key] != expected:
            raise ValueError(f"predeclared count mismatch for {key}: {summary[key]} != {expected}")

    findings = [
        {
            "severity": "HIGH",
            "title": "Pointer count is not independent-run count",
            "evidence": "67 pointers reduce to 20 unique run units; 44 are subwindows and 3 are duplicate archive summaries.",
        },
        {
            "severity": "HIGH",
            "title": "No omitted result supports a main-anchor accuracy pass",
            "evidence": "0/67 rows are comparable to the frozen AFF-1 main anchor and 0/67 are gate eligible.",
        },
        {
            "severity": "MEDIUM",
            "title": "X02 must be labelled a curated subset",
            "evidence": "0/67 omitted pointers are covered by X02; flattening both tables without canonicalization can mislead coverage claims.",
        },
        {
            "severity": "MEDIUM",
            "title": "Cross-file archives can double-count three sail tiers",
            "evidence": "3 exact duplicate groups link the W30 input archive to the verified sail aggregate.",
        },
        {
            "severity": "LOW",
            "title": "Repeated final-quarter windows are not new evidence",
            "evidence": "14 within-run exact duplicate groups repeat the run mean as the final-quarter subwindow.",
        },
    ]

    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "reference": {
            "gate_C_T": gate_ct,
            "gate_Re": gate_re,
            "gate_relative_tolerance_pct": 5.0,
            "strict_report_tolerance_pct": 3.0,
            "ct_normalization": "analytic bare-hull wetted area",
        },
        "scope": {
            "kind": "local deterministic pointer closure and duplicate adjudication",
            "x65_evidence": X65_PATH,
            "x65_evidence_sha256": _sha256_file(root / X65_PATH),
            "x02_evidence": X02_PATH,
            "x02_evidence_sha256": _sha256_file(root / X02_PATH),
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
        },
        "summary": summary,
        "source_files": [source_summaries[key] for key in sorted(source_summaries)],
        "rows": rows,
        "duplicate_groups": duplicate_groups,
        "unique_run_units": [
            {
                "run_unit_id": row["run_unit_id"],
                "canonical_row_id": row["row_id"],
                "family": row["family"],
                "configuration": row["configuration"],
                "C_T": row["C_T"],
                "Re": row["Re"],
                "steps": row["steps"],
                "stationarity": row["stationarity"]["status"],
                "comparable_to_main_anchor": row["comparable_to_main_anchor"],
                "gate_eligible": row["gate_eligible"],
                "rel_err_pct": row["rel_err_pct"],
            }
            for row in sorted(unique_runs.values(), key=lambda item: item["run_unit_id"])
        ],
        "findings": findings,
        "checks_not_run": [
            "No solver step or new C_T computation.",
            "No remote job or GPU job.",
            "No physical validation of the archived force histories.",
            "No second-model review.",
        ],
        "disposition": "Approve as a supplemental closure table only; do not use it to rank main-anchor accuracy. Pending independent review.",
    }


def _walk_nonfinite(value: Any, pointer: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(value, float) and not math.isfinite(value):
        found.append((pointer or "/", value))
    elif isinstance(value, dict):
        for key, child in value.items():
            found.extend(_walk_nonfinite(child, f"{pointer}/{_escape(str(key))}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_walk_nonfinite(child, f"{pointer}/{index}"))
    return found


def _diff(expected: Any, actual: Any, pointer: str = "") -> list[str]:
    if pointer == "/generated_utc":
        return []
    if type(expected) is not type(actual):
        return [f"{pointer or '/'}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        out: list[str] = []
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys):
            out.append(f"{pointer}/{_escape(key)}: missing key")
        for key in sorted(actual_keys - expected_keys):
            out.append(f"{pointer}/{_escape(key)}: extra key")
        for key in sorted(expected_keys & actual_keys):
            out.extend(_diff(expected[key], actual[key], f"{pointer}/{_escape(key)}"))
        return out
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [f"{pointer or '/'}: length {len(actual)} != {len(expected)}"]
        out = []
        for index, (left, right) in enumerate(zip(expected, actual)):
            out.extend(_diff(left, right, f"{pointer}/{index}"))
        return out
    if expected != actual:
        return [f"{pointer or '/'}: {actual!r} != {expected!r}"]
    return []


def validate_evidence(evidence: Any, root: Path = ROOT) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    if not isinstance(evidence, dict):
        return [{"check_id": "schema.root", "severity": "HIGH", "message": "evidence root is not an object"}]
    for pointer, value in _walk_nonfinite(evidence):
        findings.append(
            {
                "check_id": "json.finite",
                "severity": "HIGH",
                "message": f"non-finite number at {pointer}: {value!r}",
            }
        )
    try:
        expected = build_evidence(root)
    except Exception as exc:  # defensive: malformed source evidence must become a finding
        return findings + [
            {
                "check_id": "source.rebuild",
                "severity": "HIGH",
                "message": f"could not rebuild expected evidence: {type(exc).__name__}: {exc}",
            }
        ]
    for difference in _diff(expected, evidence):
        findings.append(
            {
                "check_id": "evidence.mismatch",
                "severity": "HIGH",
                "message": difference,
            }
        )
    return findings


def _first_row(evidence: dict[str, Any]) -> dict[str, Any]:
    return evidence["rows"][0]


def _first_subwindow(evidence: dict[str, Any]) -> dict[str, Any]:
    return next(row for row in evidence["rows"] if row["record_role"] == "subwindow_diagnostic")


def _first_duplicate(evidence: dict[str, Any]) -> dict[str, Any]:
    return next(row for row in evidence["rows"] if row["duplicate_group_id"] is not None)


def apply_mutation(evidence: dict[str, Any], mutation_id: str) -> dict[str, Any]:
    if mutation_id not in MUTATION_IDS:
        raise ValueError(f"unknown mutation: {mutation_id}")
    mutated = copy.deepcopy(evidence)
    row = _first_row(mutated)
    if mutation_id == "ct_value_drift":
        row["C_T"] += 1e-6
    elif mutation_id == "source_hash":
        row["source"]["sha256"] = "0" * 64
    elif mutation_id == "source_pointer":
        row["source"]["pointer"] = "/missing"
    elif mutation_id == "source_path_traversal":
        row["source"]["path"] = "../outside.json"
    elif mutation_id == "record_role":
        _first_subwindow(mutated)["record_role"] = "run_summary"
    elif mutation_id == "run_unit_id":
        row["run_unit_id"] = "forged_run"
    elif mutation_id == "re_value":
        row["Re"] = 1.1647e7
    elif mutation_id == "stationarity_status":
        row["stationarity"]["status"] = "定常"
    elif mutation_id == "comparable_true":
        row["comparable_to_main_anchor"] = True
    elif mutation_id == "gate_eligible_true":
        row["gate_eligible"] = True
    elif mutation_id == "rel_err_drift":
        row["rel_err_pct"] += 1.0
    elif mutation_id == "summary_count":
        mutated["summary"]["n_pointers"] += 1
    elif mutation_id == "missing_row":
        mutated["rows"].pop(0)
    elif mutation_id == "extra_row":
        extra = copy.deepcopy(row)
        extra["row_id"] = "x116:extra"
        mutated["rows"].append(extra)
    elif mutation_id == "nonfinite_ct":
        row["C_T"] = float("nan")
    elif mutation_id == "boolean_ct":
        row["C_T"] = True
    elif mutation_id == "x65_hash_match_false":
        mutated["source_files"][0]["x65_hash_match"] = False
    elif mutation_id == "duplicate_group_membership":
        _first_duplicate(mutated)["duplicate_group_id"] = "dup999"
    elif mutation_id == "normalization_class":
        row["normalization_class"] = "analytic_bare_wetted_area"
    elif mutation_id == "missing_source":
        row.pop("source")
    elif mutation_id == "threshold_direction":
        row["stationarity"]["thresholds"]["min_warmup_flow_through"] = -2.0
    elif mutation_id == "row_order":
        mutated["rows"][0], mutated["rows"][1] = mutated["rows"][1], mutated["rows"][0]
    return mutated


def run_mutation_audit(evidence: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    results = []
    for mutation_id in MUTATION_IDS:
        mutated = apply_mutation(evidence, mutation_id)
        try:
            findings = validate_evidence(mutated, root)
            crash = None
        except Exception as exc:  # defensive: audit must record, not hide, validator crashes
            findings = []
            crash = f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "mutation_id": mutation_id,
                "rejected": bool(findings) and crash is None,
                "n_findings": len(findings),
                "crash": crash,
            }
        )
    return {
        "n_cases": len(results),
        "n_rejected": sum(item["rejected"] for item in results),
        "n_crashes": sum(item["crash"] is not None for item in results),
        "results": results,
    }


def _fmt(value: Any, digits: int = 9) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render_markdown(evidence: dict[str, Any]) -> str:
    s = evidence["summary"]
    lines = [
        "# X116 — T14 omitted-result closure and duplicate adjudication",
        "",
        "## 1. Case and frozen reference",
        "",
        "This audit closes the 67 primary-result-like C_T pointers that X65 reported as omitted from X02. "
        "The frozen main anchor is AFF-1 bare hull at Re_L=1.1647e7 and C_T=0.003142; only total C_T is considered. "
        "No new flow field is produced, so no field cloud is generated.",
        "",
        "## 2. Method",
        "",
        "The scope is the 19 files in `X65_x02_completeness_audit.json`. Each pointer is resolved independently from its source JSON, "
        "the source SHA-256 is recomputed, and the value is compared with the X65 snapshot only after extraction. "
        "Rows are classified as canonical run summaries, duplicate archive summaries, or subwindow diagnostics. "
        "Exact numeric duplicates are grouped without changing the source values. "
        "Stationarity applies the frozen protocol thresholds; missing diagnostics remain WITHHELD.",
        "",
        "## 3. Results",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key in (
        "n_files",
        "n_pointers",
        "n_unique_run_units",
        "n_run_summary_rows",
        "n_duplicate_archive_summary_rows",
        "n_subwindow_rows",
        "n_cross_file_duplicate_groups",
        "n_within_run_duplicate_groups",
        "n_unique_numeric_values",
        "n_x65_hash_matches",
        "n_x65_value_matches",
        "n_x02_covered_pointers",
        "n_comparable_main_anchor_rows",
        "n_stationary_unique_run_units",
        "n_withheld_unique_run_units",
        "n_not_stationary_unique_run_units",
        "n_gate_eligible_rows",
        "n_arithmetic_within_5pct",
        "n_arithmetic_within_3pct",
    ):
        lines.append(f"| {key} | {s[key]} |")
    lines.extend(
        [
            "",
            "### 3.1 Unique run units",
            "",
            "| run unit | configuration | C_T | Re | steps | stationarity | comparable | rel_err vs 0.003142 (%) |",
            "|---|---|---:|---:|---:|---|---|---:|",
        ]
    )
    for row in evidence["unique_run_units"]:
        lines.append(
            "| {run_unit_id} | {configuration} | {C_T} | {Re} | {steps} | {stationarity} | {comparable} | {rel_err} |".format(
                run_unit_id=row["run_unit_id"],
                configuration=row["configuration"],
                C_T=_fmt(row["C_T"], 12),
                Re=_fmt(row["Re"], 12),
                steps=row["steps"],
                stationarity=row["stationarity"],
                comparable=str(row["comparable_to_main_anchor"]).lower(),
                rel_err=_fmt(row["rel_err_pct"], 12),
            )
        )
    lines.extend(
        [
            "",
            "### 3.2 Exact duplicate groups",
            "",
            "| group | kind | C_T | rows | canonical |",
            "|---|---|---:|---:|---|",
        ]
    )
    for group in evidence["duplicate_groups"]:
        lines.append(
            f"| {group['duplicate_group_id']} | {group['kind']} | {_fmt(group['C_T'], 12)} | "
            f"{group['n_rows']} | {group['canonical_row_id']} |"
        )
    lines.extend(
        [
            "",
            "### 3.3 Source-file closure",
            "",
            "| source | pointers | unique run units | X65 hash match |",
            "|---|---:|---:|---|",
        ]
    )
    for item in evidence["source_files"]:
        lines.append(
            f"| `{item['path']}` | {item['n_pointers']} | {item['n_unique_run_units']} | "
            f"{str(item['x65_hash_match']).lower()} |"
        )
    lines.extend(
        [
            "",
            "## 4. Interpretation",
            "",
            "The 67 pointers are not 67 independent simulations. They reduce to 20 unique run units. "
            "Three sail-tier summaries are serialized twice across two archives, and 44 rows are subwindow diagnostics. "
            "Four unique run units have incomplete protocol diagnostics and are WITHHELD; sixteen fail the two-flow-through warm-up requirement and are not stationary. "
            "No row is comparable to the frozen main anchor, so no main-anchor accuracy conclusion can be drawn from this omitted set.",
            "",
            "## 5. Limitations and checks not run",
            "",
            "- No solver step, remote job, GPU job, or new C_T computation was performed.",
            "- Source force histories were not independently re-simulated or physically validated.",
            "- X65 and X02 are used as scope and reference snapshots; their own semantics are not re-proved here.",
            "- No second-model review has been performed; disposition is pending independent review.",
            "",
            "## 6. Error decision",
            "",
            "The closest arithmetic row is `{closest}` with C_T={ct} and relative error {err}% versus 0.003142. "
            "It is not comparable and not gate eligible. The explicit answer to whether any key C_T is below 3% is **no**; "
            "the arithmetic pass count is 0, and no omitted result is a valid main-anchor candidate.".format(
                closest=s["closest_arithmetic_row"]["row_id"],
                ct=_fmt(s["closest_arithmetic_row"]["C_T"], 12),
                err=_fmt(s["closest_arithmetic_row"]["rel_err_pct"], 12),
            ),
            "",
            "## 7. Evidence index and reproduction",
            "",
            "- `docs/suboff_accuracy/X116_omitted_result_closure.json`: machine-readable rows, source hashes, duplicate groups, and summary.",
            "- `docs/suboff_accuracy/X116_omitted_result_closure.md`: this report.",
            "- `docs/suboff_accuracy/X116_verification.json`: semantic check and 22-case mutation audit receipt.",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x116_omitted_results.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x116_test_omitted_results.py",
            "```",
            "",
            "**Disposition:** approve as a supplemental closure table only; do not use it to rank main-anchor accuracy. Pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(root: Path = ROOT) -> dict[str, Any]:
    evidence = build_evidence(root)
    json_path = root / OUT_JSON
    md_path = root / OUT_MD
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate committed evidence without rewriting it")
    parser.add_argument("--write", action="store_true", help="regenerate JSON and Markdown evidence")
    parser.add_argument("--verify", action="store_true", help="write the semantic-check and mutation-audit receipt")
    args = parser.parse_args(argv)
    if sum(bool(flag) for flag in (args.check, args.write, args.verify)) != 1:
        parser.error("choose exactly one of --check, --write, or --verify")
    root = ROOT
    if args.write:
        evidence = write_outputs(root)
        print(json.dumps({"ok": True, "mode": "write", "summary": evidence["summary"]}, ensure_ascii=False))
        return 0
    try:
        evidence = _load_json_strict(root / OUT_JSON)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 1
    if args.verify:
        findings = validate_evidence(evidence, root)
        audit = run_mutation_audit(evidence, root)
        ok = not findings and audit["n_rejected"] == audit["n_cases"] and audit["n_crashes"] == 0
        receipt = {
            "schema": "suboff-accuracy-x116-verification/v1",
            "generated_utc": _utc_now(),
            "ok": ok,
            "n_semantic_findings": len(findings),
            "semantic_findings": findings,
            "mutation_audit": audit,
            "summary": evidence["summary"],
            "reviewed": {
                "tool": "tools/suboff_accuracy/x116_omitted_results.py",
                "tool_sha256": _sha256_file(root / "tools/suboff_accuracy/x116_omitted_results.py"),
                "evidence": OUT_JSON,
                "evidence_sha256": _sha256_file(root / OUT_JSON),
                "markdown": OUT_MD,
                "markdown_sha256": _sha256_file(root / OUT_MD),
                "test": "tools/suboff_accuracy/x116_test_omitted_results.py",
                "test_sha256": _sha256_file(root / "tools/suboff_accuracy/x116_test_omitted_results.py"),
            },
            "checks_not_run": [
                "No solver step or new C_T computation.",
                "No remote job or GPU job.",
                "No second-model review.",
            ],
        }
        (root / OUT_VERIFICATION).write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"ok": ok, "mode": "verify", "n_semantic_findings": len(findings), "mutation_audit": {"n_cases": audit["n_cases"], "n_rejected": audit["n_rejected"], "n_crashes": audit["n_crashes"]}}, ensure_ascii=False))
        return 0 if ok else 1
    findings = validate_evidence(evidence, root)
    result = {
        "ok": not findings,
        "mode": "check",
        "n_findings": len(findings),
        "findings": findings[:20],
        "summary": evidence.get("summary", {}) if isinstance(evidence, dict) else {},
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())

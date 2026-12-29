#!/usr/bin/env python3
"""X88 - adversarial contract audit of the X82 uncertainty evidence.

The audit replays the real X82 source/evidence paths, applies predeclared
single-defect mutations to isolated copies, and compares X82's acceptance with
an independent fail-closed validator.  It runs no flow solver.

Usage:
    python3 tools/suboff_accuracy/x88_x82_contract_audit.py
    python3 tools/suboff_accuracy/x88_x82_contract_audit.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tools.suboff_accuracy import x82_uncertainty_sensitivity as x82

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = REPO_ROOT / "docs/suboff_accuracy/X56_sensitivity_robustness.json"
EVIDENCE_PATH = REPO_ROOT / "docs/suboff_accuracy/X82_uncertainty_sensitivity.json"
MD_PATH = REPO_ROOT / "docs/suboff_accuracy/X82_uncertainty_sensitivity.md"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X88_x82_contract_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X88_x82_contract_audit.md"

SCHEMA = "suboff-accuracy/x88-x82-contract-audit/v1"
EXPECTED_SOURCE_SHA256 = "a78783d27799a100951be1016e4417adf03080429513131b4a18461c4721ff26"
EXPECTED_GENERATOR_SHA256 = "ff4b4beb2629ba0e2ac59679b4234244436a48a2857c477cc53fff22b27bf287"
EXPECTED_SOURCE_CREATED_AT = "2026-12-29T17:52:50Z"
REVIEWED_COMMIT = "d3f68523c5e3bf26ff8f7221a66bc962ebb64ecb"
EXPECTED_NORMALIZATION = "fx/(0.5*rho0*u_in^2*variant_wetted_area)"
EXPECTED_SCOPE = {
    "solver_steps": 0,
    "remote_jobs": 0,
    "gpu_jobs": 0,
    "valid_C_T_claim": False,
    "C_T": None,
    "C_T_ref": None,
    "stationarity": "not_stationary",
    "note": "Temporal bootstrap of deterministic non-stationary micro-runs; not physical or model uncertainty.",
}
EXPECTED_METHOD = {
    "point_estimator": "log-central elasticity from archived C_T window means, with dense fx lineage independently validated",
    "normalization": "fx/C_T scale inferred independently from all three archived windows",
    "bootstrap": "paired circular moving-block bootstrap; identical indices across base/plus/minus and all parameters",
    "replicates": 2000,
    "block_lengths": [3, 5, 10],
    "primary_block_length": 5,
    "seed": 20261229,
    "ci_method": "2.5th and 97.5th percentiles",
    "windows": ["tail20", "tail50"],
    "last1_treatment": "not bootstrapped; single-sample window has no temporal resampling distribution",
}
TOP_LEVEL_KEYS = {
    "schema", "generated_at", "source", "method", "reproduction", "groups",
    "summary", "hypothesis_checks", "hypothesis_confirmed",
    "hypothesis_falsified", "scope", "generator_sha256", "wall_s",
}
GROUP_KEYS = {
    "length_lu", "h_rel", "window", "block_length", "n_samples",
    "replicates_requested", "replicates_valid", "replicates_invalid", "rows", "ranking",
}
ROW_KEYS = {
    "param", "point_log_central", "ci95_low", "ci95_high", "ci95_half_width",
    "median", "sign_stability", "ci95_includes_zero",
}
RANKING_KEYS = {
    "param", "rank_probabilities", "top1_probability", "mean_rank", "median_rank",
}
REPEAT_VARIANTS = {
    ("r_over_l", 0.05, 1),
    ("l_over_d_mult", 0.1, -1),
    ("eps", 0.1, -1),
    ("re", 0.05, 1),
    ("u_in", 0.01, 1),
    ("nose_len_mult", 0.05, 1),
}
VARIANT_TAG_RE = re.compile(
    r"^L(12|20)_(u_in|re|eps|r_over_l|l_over_d_mult|nose_len_mult|stern_len_mult)_h(0\.01|0\.05|0\.1)_s([+-]1)_r([01])$"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _close(observed: Any, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> bool:
    return _is_number(observed) and math.isclose(float(observed), expected, rel_tol=rel, abs_tol=abs_)


def expected_run_tags() -> set[str]:
    tags: set[str] = set()
    for length in x82.LENGTHS:
        tags.add(f"L{length}_base_start")
        tags.add(f"L{length}_base_end")
        for param in x82.PARAMS:
            for h_rel in x82.H_VALUES:
                for sign in (-1, 1):
                    tags.add(f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r0")
        for param, h_rel, sign in REPEAT_VARIANTS:
            tags.add(f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r1")
    return tags


def validate_source(source: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(source, dict):
        return ["source is not an object"]
    if source.get("schema") != x82.SOURCE_SCHEMA:
        problems.append("source schema mismatch")
    if source.get("created_at") != EXPECTED_SOURCE_CREATED_AT:
        problems.append("source created_at mismatch")
    design = source.get("design")
    expected_design = {
        "lengths_lu": [12, 20],
        "steps": 60,
        "threads": 2,
        "procs": 1,
        "h_rel": [0.01, 0.05, 0.1],
        "windows": ["last1", "tail20", "tail50"],
        "params": list(x82.PARAMS),
        "seed": 20261229,
        "run_count": 100,
        "remote_jobs": 0,
        "physical_accuracy_claim": False,
    }
    if design != expected_design:
        problems.append("source design metadata differs from the frozen contract")
    runs = source.get("runs")
    if not isinstance(runs, dict):
        return problems + ["source runs is not an object"]
    expected_tags = expected_run_tags()
    if set(runs) != expected_tags:
        missing = sorted(expected_tags - set(runs))
        extra = sorted(set(runs) - expected_tags)
        problems.append(f"source run-key set mismatch: missing={missing[:3]} extra={extra[:3]}")
    for tag, run in runs.items():
        if not isinstance(run, dict):
            problems.append(f"{tag}: run is not an object")
            continue
        if run.get("tag") != tag:
            problems.append(f"{tag}: run.tag mismatch")
        if run.get("steps") != 60 or run.get("threads") != 2 or run.get("procs") != 1:
            problems.append(f"{tag}: execution metadata mismatch")
        if run.get("ct_normalization") != EXPECTED_NORMALIZATION:
            problems.append(f"{tag}: ct_normalization mismatch")
        if run.get("finite") is not True:
            problems.append(f"{tag}: finite flag is not true")
        stationarity = run.get("stationarity")
        if not isinstance(stationarity, dict) or stationarity.get("stationary") is not False:
            problems.append(f"{tag}: stationarity must be explicitly false")
        elif stationarity.get("stationarity_verdict") != "not_stationary":
            problems.append(f"{tag}: stationarity verdict mismatch")
        if not _is_number(run.get("area_lu2")) or float(run["area_lu2"]) <= 0.0:
            problems.append(f"{tag}: area_lu2 must be positive and finite")
        for key in ("s_per_step", "wall_s"):
            if not _is_number(run.get(key)) or float(run[key]) < 0.0:
                problems.append(f"{tag}: {key} must be nonnegative and finite")

        length: int
        param: str | None = None
        h_rel = 0.0
        sign = 0
        if tag.endswith("_base_start") or tag.endswith("_base_end"):
            length = int(tag[1:tag.index("_")])
            expected_u_in, expected_re, expected_eps = 0.06, 1000.0, 0.5
            expected_mults = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
        else:
            match = VARIANT_TAG_RE.match(tag)
            if not match:
                problems.append(f"{tag}: unrecognized variant tag")
                continue
            length = int(match.group(1))
            param = match.group(2)
            h_rel = float(match.group(3))
            sign = 1 if match.group(4) == "+1" else -1
            factor = 1.0 + sign * h_rel
            expected_u_in = 0.06 * factor if param == "u_in" else 0.06
            expected_re = 1000.0 * factor if param == "re" else 1000.0
            expected_eps = 0.5 * factor if param == "eps" else 0.5
            expected_mults = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
            if param in expected_mults:
                expected_mults[param] = factor
            elif param == "r_over_l":
                expected_mults["r_over_l"] = None
        if run.get("length_lu") != length:
            problems.append(f"{tag}: length_lu mismatch")
        if not _close(run.get("u_in"), expected_u_in):
            problems.append(f"{tag}: u_in metadata mismatch")
        if not _close(run.get("re"), expected_re):
            problems.append(f"{tag}: re metadata mismatch")
        if not _close(run.get("eps"), expected_eps):
            problems.append(f"{tag}: eps metadata mismatch")
        mults = run.get("mults")
        if not isinstance(mults, dict) or set(mults) != set(expected_mults):
            problems.append(f"{tag}: mults key set mismatch")
        else:
            for key, expected in expected_mults.items():
                if expected is None:
                    if not _is_number(mults[key]) or float(mults[key]) <= 0.0:
                        problems.append(f"{tag}: r_over_l multiplier must be positive")
                elif not _close(mults[key], expected):
                    problems.append(f"{tag}: {key} multiplier mismatch")
    elasticities = source.get("elasticities")
    if not isinstance(elasticities, list) or len(elasticities) != 126:
        problems.append("source must contain 126 elasticity rows")
    return problems


def _group_key(group: dict[str, Any]) -> tuple[int, float, str, int]:
    return (group["length_lu"], group["h_rel"], group["window"], group["block_length"])


def expected_group_keys() -> set[tuple[int, float, str, int]]:
    return {
        (length, h_rel, window, block_length)
        for block_length in x82.BLOCK_LENGTHS
        for length in x82.LENGTHS
        for h_rel in x82.H_VALUES
        for window in x82.TAIL_WINDOWS
    }


def _median_rank(probabilities: Sequence[float]) -> float:
    positive_ranks = [index + 1 for index, value in enumerate(probabilities) if value > 0.0]
    if not positive_ranks:
        return float("nan")
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if cumulative > 0.5 + 1.0e-15:
            return float(index + 1)
        if abs(cumulative - 0.5) <= 1.0e-15:
            next_rank = next((rank for rank in positive_ranks if rank > index + 1), None)
            return float(index + 1) if next_rank is None else float((index + 1 + next_rank) / 2.0)
    return float(positive_ranks[-1])


def validate_groups(groups: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(groups, list) or len(groups) != 36:
        return ["groups must contain exactly 36 objects"]
    keys: list[tuple[int, float, str, int]] = []
    for index, group in enumerate(groups):
        prefix = f"groups[{index}]"
        if not isinstance(group, dict) or set(group) != GROUP_KEYS:
            problems.append(f"{prefix}: key set mismatch")
            continue
        try:
            key = _group_key(group)
            hash(key)
        except Exception:
            problems.append(f"{prefix}: malformed group key")
            continue
        keys.append(key)
        length, h_rel, window, block_length = key
        if length not in x82.LENGTHS or h_rel not in x82.H_VALUES or window not in x82.TAIL_WINDOWS or block_length not in x82.BLOCK_LENGTHS:
            problems.append(f"{prefix}: unsupported group key {key}")
        expected_samples = 12 if window == "tail20" else 30
        if group.get("n_samples") != expected_samples:
            problems.append(f"{prefix}: n_samples mismatch")
        if group.get("replicates_requested") != 2000 or group.get("replicates_valid") != 2000 or group.get("replicates_invalid") != 0:
            problems.append(f"{prefix}: replicate accounting mismatch")
        rows = group.get("rows")
        ranking = group.get("ranking")
        if not isinstance(rows, list) or [row.get("param") if isinstance(row, dict) else None for row in rows] != list(x82.PARAMS):
            problems.append(f"{prefix}: rows parameter order mismatch")
        else:
            for row in rows:
                if set(row) != ROW_KEYS:
                    problems.append(f"{prefix}/{row.get('param')}: row key set mismatch")
                    continue
                name = row["param"]
                numeric = ["point_log_central", "ci95_low", "ci95_high", "ci95_half_width", "median"]
                if not all(_is_number(row.get(field)) for field in numeric):
                    problems.append(f"{prefix}/{name}: non-finite or nonnumeric row field")
                    continue
                low, high, half_width = float(row["ci95_low"]), float(row["ci95_high"]), float(row["ci95_half_width"])
                if low > high:
                    problems.append(f"{prefix}/{name}: ci95_low exceeds ci95_high")
                if not _close(half_width, (high - low) / 2.0):
                    problems.append(f"{prefix}/{name}: ci95_half_width inconsistent")
                expected_zero = low <= 0.0 <= high
                if row.get("ci95_includes_zero") is not expected_zero:
                    problems.append(f"{prefix}/{name}: ci95_includes_zero inconsistent")
                if not low <= float(row["median"]) <= high:
                    problems.append(f"{prefix}/{name}: median outside CI95")
                point = float(row["point_log_central"])
                stability = row.get("sign_stability")
                if point == 0.0:
                    if stability is not None:
                        problems.append(f"{prefix}/{name}: zero point must have null sign_stability")
                elif not _is_number(stability) or not 0.0 <= float(stability) <= 1.0:
                    problems.append(f"{prefix}/{name}: sign_stability outside [0,1]")
        if not isinstance(ranking, list) or [row.get("param") if isinstance(row, dict) else None for row in ranking] != list(x82.PARAMS):
            problems.append(f"{prefix}: ranking parameter order mismatch")
        else:
            for row in ranking:
                if set(row) != RANKING_KEYS:
                    problems.append(f"{prefix}/{row.get('param')}: ranking key set mismatch")
                    continue
                name = row["param"]
                probabilities = row.get("rank_probabilities")
                if not isinstance(probabilities, list) or len(probabilities) != len(x82.PARAMS) or not all(_is_number(value) and 0.0 <= float(value) <= 1.0 for value in probabilities):
                    problems.append(f"{prefix}/{name}: invalid rank_probabilities")
                    continue
                if not _close(math.fsum(probabilities), 1.0):
                    problems.append(f"{prefix}/{name}: rank_probabilities do not sum to one")
                if not _close(row.get("top1_probability"), probabilities[0]):
                    problems.append(f"{prefix}/{name}: top1_probability inconsistent")
                expected_mean = math.fsum((rank + 1) * probability for rank, probability in enumerate(probabilities))
                if not _close(row.get("mean_rank"), expected_mean):
                    problems.append(f"{prefix}/{name}: mean_rank inconsistent")
                if not _close(row.get("median_rank"), _median_rank(probabilities)):
                    problems.append(f"{prefix}/{name}: median_rank inconsistent")
    if len(keys) != len(set(keys)):
        problems.append("duplicate group keys")
    if set(keys) != expected_group_keys():
        problems.append("group key set differs from the frozen 36-group design")
    return problems


def independent_summary(groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    primary = [group for group in groups if group["block_length"] == 5]
    if len(primary) != 12:
        raise ValueError("primary analysis requires exactly twelve block-length-5 groups")
    rows = [{row["param"]: row for row in group["rows"]} for group in primary]
    rankings = [{row["param"]: row for row in group["ranking"]} for group in primary]
    eps_top1 = [float(ranking["eps"]["top1_probability"]) for ranking in rankings]
    u_rank2 = [float(ranking["u_in"]["rank_probabilities"][1]) for ranking in rankings]
    u_sign = [float(row["u_in"]["sign_stability"]) for row in rows]
    zero_crossings = {
        param: sum(bool(row[param]["ci95_includes_zero"]) for row in rows)
        for param in x82.PARAMS
    }
    robustness_eps = [
        float(next(row for row in group["ranking"] if row["param"] == "eps")["top1_probability"])
        for group in groups
        if group["block_length"] in x82.BLOCK_LENGTHS
    ]
    decision_rows: list[dict[str, Any]] = []
    for param in x82.PARAMS:
        point_values = [abs(float(row[param]["point_log_central"])) for row in rows]
        ci_half_widths = [float(row[param]["ci95_half_width"]) for row in rows]
        sign_values = [float(row[param]["sign_stability"]) for row in rows]
        top1_values = [float(ranking[param]["top1_probability"]) for ranking in rankings]
        rank_values = [float(ranking[param]["mean_rank"]) for ranking in rankings]
        decision_rows.append({
            "param": param,
            "median_abs_point_elasticity": float(np.median(point_values)),
            "median_ci95_half_width": float(np.median(ci_half_widths)),
            "max_ci95_half_width": max(ci_half_widths),
            "min_sign_stability": min(sign_values),
            "mean_top1_probability": float(np.mean(top1_values)),
            "mean_rank": float(np.mean(rank_values)),
            "zero_crossing_groups": zero_crossings[param],
        })
    decision_rows.sort(key=lambda row: (-row["mean_top1_probability"], row["mean_rank"], row["param"]))
    return {
        "primary_group_count": len(primary),
        "eps_top1_min_primary": min(eps_top1),
        "eps_top1_all_primary_pass": all(value >= 0.95 for value in eps_top1),
        "u_in_rank2_min_primary": min(u_rank2),
        "u_in_rank2_all_primary_pass": all(value >= 0.90 for value in u_rank2),
        "u_in_sign_stability_min_primary": min(u_sign),
        "u_in_sign_all_primary_pass": all(value >= 0.99 for value in u_sign),
        "zero_crossing_groups_by_param": zero_crossings,
        "zero_crossing_max_groups": max(zero_crossings.values()),
        "zero_crossing_params_ge_6": [param for param, count in zero_crossings.items() if count >= 6],
        "robustness_group_count": len(robustness_eps),
        "eps_top1_min_robustness": min(robustness_eps),
        "eps_top1_all_robustness_pass": len(robustness_eps) == 36 and all(value >= 0.95 for value in robustness_eps),
        "decision_table": decision_rows,
    }


def independent_checks(reproduction: dict[str, Any], summary: dict[str, Any], groups: Sequence[dict[str, Any]]) -> dict[str, bool]:
    primary = [group for group in groups if group["block_length"] == 5]
    u_in_points = [
        next(row for row in group["rows"] if row["param"] == "u_in")["point_log_central"]
        for group in primary
    ]
    return {
        "H1_reproduction": bool(reproduction.get("pass") is True and reproduction.get("raw_history_pass") is True),
        "H2_eps_rank": bool(summary["eps_top1_all_primary_pass"]),
        "H3_inflow_rank": bool(
            summary["u_in_rank2_all_primary_pass"]
            and summary["u_in_sign_all_primary_pass"]
            and all(float(value) < 0.0 for value in u_in_points)
        ),
        "H4_zero_crossing": bool(summary["zero_crossing_max_groups"] >= 6),
        "H5_block_length": bool(summary["eps_top1_all_robustness_pass"]),
    }


def validate_evidence(
    evidence: Any,
    source_path: Path = SOURCE_PATH,
    md_path: Path | None = MD_PATH,
    *,
    recomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    problems: list[str] = []
    try:
        source = load_json_strict(source_path)
    except Exception as exc:
        return {"ok": False, "problems": [f"source JSON load failed: {type(exc).__name__}: {exc}"], "check_count": 0}
    problems.extend(f"source: {problem}" for problem in validate_source(source))
    source_hash = _sha256_file(source_path)
    if source_hash != EXPECTED_SOURCE_SHA256:
        problems.append("source sha256 differs from the reviewed X56 artifact")
    generator_hash = _sha256_file(Path(x82.__file__))
    if generator_hash != EXPECTED_GENERATOR_SHA256:
        problems.append("X82 generator sha256 differs from the reviewed implementation")
    if not isinstance(evidence, dict):
        return {"ok": False, "problems": problems + ["evidence is not an object"], "check_count": 0}
    if set(evidence) != TOP_LEVEL_KEYS:
        problems.append("evidence top-level key set mismatch")
    if evidence.get("schema") != x82.SCHEMA:
        problems.append("evidence schema mismatch")
    if evidence.get("generator_sha256") != EXPECTED_GENERATOR_SHA256:
        problems.append("evidence generator_sha256 mismatch")
    if not isinstance(evidence.get("generated_at"), str):
        problems.append("generated_at must be a string")
    if not _is_number(evidence.get("wall_s")) or float(evidence["wall_s"]) < 0.0:
        problems.append("wall_s must be nonnegative and finite")
    if recomputed is None:
        recomputed = x82.build_evidence(source_path)
    stable_keys = TOP_LEVEL_KEYS - {"generated_at", "wall_s"}
    differing = sorted(key for key in stable_keys if evidence.get(key) != recomputed.get(key))
    if differing:
        problems.append(f"stable payload mismatch: {differing}")

    source_meta = evidence.get("source")
    expected_source_meta = {
        "path": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
        "sha256": EXPECTED_SOURCE_SHA256,
        "schema": x82.SOURCE_SCHEMA,
        "created_at": EXPECTED_SOURCE_CREATED_AT,
        "run_count": 100,
        "nonstationary_run_count": 100,
    }
    if source_meta != expected_source_meta:
        problems.append("evidence source metadata mismatch")
    if evidence.get("method") != EXPECTED_METHOD:
        problems.append("evidence method metadata mismatch")
    if evidence.get("scope") != EXPECTED_SCOPE:
        problems.append("evidence scope mismatch")

    reproduction = evidence.get("reproduction")
    if not isinstance(reproduction, dict):
        problems.append("reproduction is not an object")
    else:
        if reproduction.get("pass") is not True:
            problems.append("reproduction.pass must be true")
        if reproduction.get("raw_history_pass") is not True:
            problems.append("reproduction.raw_history_pass must be true")
        if reproduction.get("row_count") != 126:
            problems.append("reproduction.row_count must be 126")
        if not _is_number(reproduction.get("max_relative_difference")) or float(reproduction["max_relative_difference"]) > 1.0e-12:
            problems.append("reproduction.max_relative_difference exceeds gate")
        if not _is_number(reproduction.get("raw_history_max_relative_difference")) or float(reproduction["raw_history_max_relative_difference"]) > 1.0e-12:
            problems.append("reproduction.raw_history_max_relative_difference exceeds gate")

    groups = evidence.get("groups")
    group_problems = validate_groups(groups)
    problems.extend(group_problems)
    summary = evidence.get("summary")
    checks = evidence.get("hypothesis_checks")
    if not group_problems and isinstance(summary, dict) and isinstance(checks, dict):
        try:
            expected_summary = independent_summary(groups)
            if summary != expected_summary:
                problems.append("summary differs from independent recomputation")
            expected_checks = independent_checks(reproduction, expected_summary, groups)
            if checks != expected_checks:
                problems.append("hypothesis_checks differ from independent contract")
            expected_confirmed = [key for key, value in expected_checks.items() if value]
            expected_falsified = [key for key, value in expected_checks.items() if not value]
            if evidence.get("hypothesis_confirmed") != expected_confirmed:
                problems.append("hypothesis_confirmed mismatch")
            if evidence.get("hypothesis_falsified") != expected_falsified:
                problems.append("hypothesis_falsified mismatch")
        except Exception as exc:
            problems.append(f"independent summary failed: {type(exc).__name__}: {exc}")
    else:
        problems.append("summary/hypothesis checks unavailable for independent validation")

    if md_path is not None:
        try:
            saved_md = md_path.read_text(encoding="utf-8")
            expected_md = x82.render_markdown(recomputed)
            if saved_md != expected_md:
                problems.append("Markdown report differs from regenerated evidence")
        except Exception as exc:
            problems.append(f"Markdown read failed: {type(exc).__name__}: {exc}")
    return {"ok": not problems, "problems": problems, "check_count": 38}


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _source_mutation(source: dict[str, Any], mutation_id: str) -> dict[str, Any]:
    mutated = copy.deepcopy(source)
    if mutation_id == "M01_published_elasticity_drift":
        mutated["elasticities"][0]["log_central"] += 1.0e-6
    elif mutation_id == "M02_design_run_count":
        mutated["design"]["run_count"] = 999
    elif mutation_id == "M03_run_tag_identity":
        mutated["runs"]["L12_base_start"]["tag"] = "L12_base_end"
    elif mutation_id == "M04_u_in_metadata":
        mutated["runs"]["L12_u_in_h0.05_s+1_r0"]["u_in"] *= 1.01
    elif mutation_id == "M05_normalization_metadata":
        mutated["runs"]["L12_base_start"]["ct_normalization"] = "fx/(0.5*rho0*u_in^2*piDL)"
    elif mutation_id == "M06_stationarity_scope":
        for run in mutated["runs"].values():
            run["stationarity"]["stationary"] = True
            run["stationarity"]["stationarity_verdict"] = "stationary"
    else:
        raise KeyError(mutation_id)
    return mutated


def _mutate_groups(evidence: dict[str, Any], mutation_id: str) -> dict[str, Any]:
    mutated = copy.deepcopy(evidence)
    groups = mutated["groups"]
    if mutation_id == "M07_duplicate_missing_group":
        groups[-1] = copy.deepcopy(groups[0])
    elif mutation_id == "M08_positive_u_in":
        for group in groups:
            for row in group["rows"]:
                if row["param"] == "u_in":
                    row["point_log_central"] = abs(float(row["point_log_central"]))
                    row["sign_stability"] = 1.0
    elif mutation_id == "M09_ci_flag_inconsistent":
        primary = [group for group in groups if group["block_length"] == 5]
        for group in primary[:6]:
            for row in group["rows"]:
                if row["param"] == "re":
                    row["ci95_includes_zero"] = True
    elif mutation_id == "M10_top1_inconsistent":
        for group in groups:
            for row in group["ranking"]:
                if row["param"] == "eps":
                    row["rank_probabilities"][0] = 0.0
                    row["top1_probability"] = 1.0
    elif mutation_id == "M11_rank_sum_inconsistent":
        for group in groups:
            for row in group["ranking"]:
                if row["param"] == "eps":
                    row["rank_probabilities"] = [0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    row["top1_probability"] = 0.99
    else:
        raise KeyError(mutation_id)
    return mutated


MUTATIONS = [
    ("M01_published_elasticity_drift", "published elasticity drift makes reproduction fail", "source", True),
    ("M02_design_run_count", "design run_count contradicts the 100 real runs", "source", True),
    ("M03_run_tag_identity", "run.tag disagrees with its dictionary identity", "source", True),
    ("M04_u_in_metadata", "u_in variant metadata drifts while its tag is unchanged", "source", True),
    ("M05_normalization_metadata", "C_T normalization provenance is replaced", "source", True),
    ("M06_stationarity_scope", "all source runs claim stationary while scope says otherwise", "source", True),
    ("M07_duplicate_missing_group", "one expected group is replaced by a duplicate", "group", True),
    ("M08_positive_u_in", "u_in point elasticity is positive but H3 still passes", "group", True),
    ("M09_ci_flag_inconsistent", "CI zero-crossing flag contradicts its bounds", "group", True),
    ("M10_top1_inconsistent", "top-1 probability contradicts rank_probabilities[0]", "group", True),
    ("M11_rank_sum_inconsistent", "rank probabilities sum to 0.99 but H2 still passes", "group", True),
    ("M12_scope_overclaim", "scope claims a valid C_T without solver evidence", "evidence", False),
    ("M13_duplicate_json_key", "duplicate schema key is ambiguous to strict consumers", "json", True),
    ("M14_markdown_tamper", "Markdown report is altered without changing JSON", "report", True),
]


def build_audit() -> dict[str, Any]:
    started = time.perf_counter()
    source = load_json_strict(SOURCE_PATH)
    baseline = load_json_strict(EVIDENCE_PATH)
    baseline_md = MD_PATH.read_text(encoding="utf-8")
    recomputed = x82.build_evidence(SOURCE_PATH)
    x82_baseline = x82.check_evidence(EVIDENCE_PATH, SOURCE_PATH)
    x88_baseline = validate_evidence(baseline, SOURCE_PATH, MD_PATH, recomputed=recomputed)
    results: list[dict[str, Any]] = []
    for mutation_id, title, kind, expected_x82_pass in MUTATIONS:
        row: dict[str, Any] = {
            "id": mutation_id,
            "title": title,
            "class": kind,
            "expected_x82_pass": expected_x82_pass,
            "x82_pass": None,
            "x82_detail": {},
            "x88_ok": None,
            "x88_problems": [],
            "x82_crash": None,
            "x88_crash": None,
        }
        try:
            if kind == "source":
                mutated_source = _source_mutation(source, mutation_id)
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    source_path = tmp_path / "source.json"
                    evidence_path = tmp_path / "evidence.json"
                    md_path = tmp_path / "evidence.md"
                    _write_json(source_path, mutated_source)
                    mutated_evidence = x82.build_evidence(source_path)
                    _write_json(evidence_path, mutated_evidence)
                    md_path.write_text(x82.render_markdown(mutated_evidence), encoding="utf-8")
                    x82_result = x82.check_evidence(evidence_path, source_path)
                    row["x82_pass"] = bool(x82_result["pass"])
                    row["x82_detail"] = {
                        "reproduction_pass": x82_result["reproduction_pass"],
                        "problems": x82_result["problems"],
                    }
                    x88_result = validate_evidence(mutated_evidence, source_path, md_path, recomputed=mutated_evidence)
                    row["x88_ok"] = bool(x88_result["ok"])
                    row["x88_problems"] = x88_result["problems"]
            elif kind == "group":
                mutated_evidence = _mutate_groups(baseline, mutation_id)
                summary = x82.summarize_groups(mutated_evidence["groups"])
                if mutation_id == "M07_duplicate_missing_group":
                    x82_pass = summary["eps_top1_all_primary_pass"] and summary["u_in_rank2_all_primary_pass"] and summary["eps_top1_all_robustness_pass"]
                elif mutation_id == "M08_positive_u_in":
                    x82_pass = summary["u_in_rank2_all_primary_pass"] and summary["u_in_sign_all_primary_pass"]
                elif mutation_id == "M09_ci_flag_inconsistent":
                    x82_pass = summary["zero_crossing_max_groups"] >= 6
                else:
                    x82_pass = summary["eps_top1_all_primary_pass"] and summary["eps_top1_all_robustness_pass"]
                row["x82_pass"] = bool(x82_pass)
                row["x82_detail"] = {
                    "eps_top1_all_primary_pass": summary["eps_top1_all_primary_pass"],
                    "u_in_rank2_all_primary_pass": summary["u_in_rank2_all_primary_pass"],
                    "u_in_sign_all_primary_pass": summary["u_in_sign_all_primary_pass"],
                    "zero_crossing_max_groups": summary["zero_crossing_max_groups"],
                    "eps_top1_all_robustness_pass": summary["eps_top1_all_robustness_pass"],
                }
                x88_result = validate_evidence(mutated_evidence, SOURCE_PATH, None, recomputed=recomputed)
                row["x88_ok"] = bool(x88_result["ok"])
                row["x88_problems"] = x88_result["problems"]
            elif kind == "evidence":
                mutated_evidence = copy.deepcopy(baseline)
                mutated_evidence["scope"]["valid_C_T_claim"] = True
                mutated_evidence["scope"]["C_T"] = 0.003142
                with tempfile.TemporaryDirectory() as tmp:
                    evidence_path = Path(tmp) / "evidence.json"
                    _write_json(evidence_path, mutated_evidence)
                    x82_result = x82.check_evidence(evidence_path, SOURCE_PATH)
                    row["x82_pass"] = bool(x82_result["pass"])
                    row["x82_detail"] = {"problems": x82_result["problems"]}
                x88_result = validate_evidence(mutated_evidence, SOURCE_PATH, None, recomputed=recomputed)
                row["x88_ok"] = bool(x88_result["ok"])
                row["x88_problems"] = x88_result["problems"]
            elif kind == "json":
                text = json.dumps(baseline, ensure_ascii=False, indent=2) + "\n"
                schema_line = f'  "schema": "{x82.SCHEMA}",\n'
                text = text.replace(schema_line, schema_line + schema_line, 1)
                with tempfile.TemporaryDirectory() as tmp:
                    evidence_path = Path(tmp) / "evidence.json"
                    evidence_path.write_text(text, encoding="utf-8")
                    x82_result = x82.check_evidence(evidence_path, SOURCE_PATH)
                    row["x82_pass"] = bool(x82_result["pass"])
                    row["x82_detail"] = {"problems": x82_result["problems"]}
                    try:
                        load_json_strict(evidence_path)
                        row["x88_ok"] = True
                        row["x88_problems"] = ["strict loader unexpectedly accepted duplicate key"]
                    except Exception as exc:
                        row["x88_ok"] = False
                        row["x88_problems"] = [f"strict JSON load failed: {type(exc).__name__}: {exc}"]
            elif kind == "report":
                x82_result = x82.check_evidence(EVIDENCE_PATH, SOURCE_PATH)
                row["x82_pass"] = bool(x82_result["pass"])
                row["x82_detail"] = {"problems": x82_result["problems"]}
                with tempfile.TemporaryDirectory() as tmp:
                    md_path = Path(tmp) / "evidence.md"
                    md_path.write_text(baseline_md + "\nunauthorized report mutation\n", encoding="utf-8")
                    x88_result = validate_evidence(baseline, SOURCE_PATH, md_path, recomputed=recomputed)
                    row["x88_ok"] = bool(x88_result["ok"])
                    row["x88_problems"] = x88_result["problems"]
            else:
                raise KeyError(kind)
        except Exception as exc:
            row["x82_crash"] = f"{type(exc).__name__}: {exc}"
        results.append(row)

    x82_false_passes = sum(row["x82_pass"] is True for row in results)
    x88_rejections = sum(row["x88_ok"] is False for row in results)
    crashes = sum(bool(row["x82_crash"] or row["x88_crash"]) for row in results)
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "reviewed_commit": REVIEWED_COMMIT,
            "source_path": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
            "source_sha256": EXPECTED_SOURCE_SHA256,
            "evidence_path": "docs/suboff_accuracy/X82_uncertainty_sensitivity.json",
            "evidence_sha256": _sha256_file(EVIDENCE_PATH),
            "markdown_path": "docs/suboff_accuracy/X82_uncertainty_sensitivity.md",
            "markdown_sha256": _sha256_file(MD_PATH),
            "generator_path": "tools/suboff_accuracy/x82_uncertainty_sensitivity.py",
            "generator_sha256": EXPECTED_GENERATOR_SHA256,
        },
        "baseline": {
            "x82_check": x82_baseline,
            "x88_validation": x88_baseline,
            "elasticity_rows": baseline["reproduction"]["row_count"],
            "bootstrap_groups": len(baseline["groups"]),
            "hypothesis_checks": baseline["hypothesis_checks"],
            "max_elasticity_relative_difference": baseline["reproduction"]["max_relative_difference"],
            "max_raw_history_relative_difference": baseline["reproduction"]["raw_history_max_relative_difference"],
        },
        "mutations": results,
        "summary": {
            "mutation_classes": len(results),
            "x82_false_pass_classes": x82_false_passes,
            "x82_expected_false_pass_classes": sum(row["expected_x82_pass"] for row in results),
            "x88_rejections": x88_rejections,
            "x88_accepts": sum(row["x88_ok"] is True for row in results),
            "crashes": crashes,
            "pass": bool(
                x82_baseline["pass"] and x88_baseline["ok"]
                and x82_false_passes >= 10 and x88_rejections == len(results)
                and crashes == 0
            ),
        },
        "findings": [
            {
                "severity": "HIGH",
                "id": "X88-F1",
                "claim": "X82 --check can pass with reproduction.pass=false.",
                "evidence": "M01 regenerates a stable evidence payload whose reproduction fails; X82 check_evidence returns pass=true.",
                "remediation": "Require reproduction.pass and raw_history_pass in the evidence gate.",
            },
            {
                "severity": "HIGH",
                "id": "X88-F2",
                "claim": "X82 does not enforce source identity or physical-scope metadata.",
                "evidence": "M02-M06 preserve X82 pass=true after design, tag, inflow, normalization, or stationarity metadata drift.",
                "remediation": "Pin the reviewed source hash and validate design/run/normalization/stationarity semantics.",
            },
            {
                "severity": "HIGH",
                "id": "X88-F3",
                "claim": "X82 hypothesis summaries trust inconsistent derived fields and group multiplicity.",
                "evidence": "M07-M11 preserve relevant X82 hypothesis passes despite duplicate groups, positive u_in, or inconsistent CI/rank fields.",
                "remediation": "Validate the exact 36-group key set, CI/rank identities, and the predicted negative u_in sign.",
            },
            {
                "severity": "MEDIUM",
                "id": "X88-F4",
                "claim": "X82 --check does not bind the Markdown report or reject duplicate JSON keys.",
                "evidence": "M13-M14 preserve X82 pass=true; the strict loader/report comparator rejects both.",
                "remediation": "Use duplicate-key-rejecting JSON parsing and compare the regenerated Markdown byte-for-byte.",
            },
        ],
        "independence_limitations": [
            "Same executor and working-tree context; no second model or external reviewer repeated the audit.",
            "The audit reviews X82 as an evidence contract; it does not validate the physical SUBOFF solution or the bootstrap model itself.",
        ],
        "checks_not_run": [
            "No flow-solver step, force computation, stationarity re-analysis, grid convergence, or experimental accuracy assessment.",
            "No remote job, GPU job, primary-source re-transcription, or full-repository test suite.",
        ],
        "disposition": "Request changes before X82 is used as a standalone fail-closed evidence gate; approve with notes as a diagnostic bootstrap generator. X88 pending independent review.",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "valid_C_T_claim": False,
            "C_T": None,
            "C_T_ref": None,
            "stationarity": "not_applicable_contract_audit",
        },
        "wall_s": time.perf_counter() - started,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    baseline = audit["baseline"]
    summary = audit["summary"]
    lines = [
        "# X88 - X82 uncertainty-evidence contract audit",
        "",
        "## Scope and method",
        "",
        f"- Reviewed commit `{audit['target']['reviewed_commit']}` and the real X82 generator, X56 source artifact, X82 JSON evidence, and Markdown report.",
        "- Replayed the X82 build/check path and applied 14 predeclared single-defect mutations to isolated copies.",
        "- Independently validated source identity, exact group design, CI/rank identities, hypothesis semantics, scope, duplicate keys, and report regeneration.",
        "- No solver step or remote job was run. This is a contract audit, not a physical C_T validation.",
        "",
        "## Baseline reproduction",
        "",
        f"- X82 check pass: **{baseline['x82_check']['pass']}**; X88 strict validation: **{baseline['x88_validation']['ok']}**.",
        f"- Elasticity rows: **{baseline['elasticity_rows']}/126**; bootstrap groups: **{baseline['bootstrap_groups']}/36**.",
        f"- Maximum elasticity relative difference: **{baseline['max_elasticity_relative_difference']:.3e}**.",
        f"- Maximum raw-history relative difference: **{baseline['max_raw_history_relative_difference']:.3e}**.",
        "",
        "## Mutation results",
        "",
        "| ID | Mutation | X82 pass | X88 reject |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(f"| {row['id']} | {row['title']} | {row['x82_pass']} | {row['x88_ok'] is False} |")
    lines.extend([
        "",
        "## Reproduction",
        "",
        "- `PYTHONPATH=$PWD python3 tools/suboff_accuracy/x88_x82_contract_audit.py --check`",
        "- `PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x82_test_uncertainty_sensitivity.py tools/suboff_accuracy/x88_test_x82_contract_audit.py`",
        "",
        "## Severity-ranked findings",
        "",
    ])
    for finding in audit["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']}** — {finding['claim']} {finding['evidence']} Remediation: {finding['remediation']}")
    lines.extend([
        "",
        "## Overstated claims",
        "",
        "- X82 `--check` is an integrity comparator, not a fail-closed acceptance gate: reproduction failure can still return `pass=true`.",
        "- The recorded source hash is not pinned to the reviewed X56 artifact, and run/normalization/stationarity metadata are not enforced.",
        "- H3's negative-u_in prediction is not enforced; stable positive point estimates satisfy the implemented sign-stability check.",
        "- The Markdown report is not bound by `--check`, and duplicate JSON keys are silently resolved by the standard parser.",
        "",
        "## Decision and limits",
        "",
        f"- X82 false-pass classes: **{summary['x82_false_pass_classes']}/{summary['mutation_classes']}**.",
        f"- X88 rejections: **{summary['x88_rejections']}/{summary['mutation_classes']}**; unexpected crashes: **{summary['crashes']}**.",
        f"- Disposition: {audit['disposition']}",
        "- Checks not run: no solver, force, stationarity, convergence, experimental-accuracy, remote, GPU, primary-source, or full-repository validation.",
        "- Independence limitation: same executor and working-tree context; no second model or external reviewer repeated the audit.",
        "",
        "Status: pending independent review.",
        "",
    ])
    return "\n".join(lines)


def _stable_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key not in {"generated_at", "wall_s"}}


def check_audit(path: Path = DEFAULT_OUT, md_path: Path = DEFAULT_MD) -> dict[str, Any]:
    saved = load_json_strict(path)
    recomputed = build_audit()
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if _stable_payload(saved) != _stable_payload(recomputed):
        saved_stable = _stable_payload(saved)
        recomputed_stable = _stable_payload(recomputed)
        for key in sorted(set(saved_stable) | set(recomputed_stable)):
            if saved_stable.get(key) != recomputed_stable.get(key):
                problems.append(key)
    try:
        if md_path.read_text(encoding="utf-8") != render_markdown(recomputed):
            problems.append("markdown mismatch")
    except Exception as exc:
        problems.append(f"markdown read failed: {type(exc).__name__}: {exc}")
    return {"pass": not problems, "problems": problems, "summary": recomputed["summary"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_audit(args.out, args.md)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    audit = build_audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.out, audit)
    args.md.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({
        "out": args.out.relative_to(REPO_ROOT).as_posix(),
        "md": args.md.relative_to(REPO_ROOT).as_posix(),
        "baseline_x82_pass": audit["baseline"]["x82_check"]["pass"],
        "baseline_x88_ok": audit["baseline"]["x88_validation"]["ok"],
        "summary": audit["summary"],
        "wall_s": audit["wall_s"],
    }, ensure_ascii=False, indent=2))
    return 0 if audit["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

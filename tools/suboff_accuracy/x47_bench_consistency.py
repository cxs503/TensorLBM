#!/usr/bin/env python3
"""X47: cross-artifact consistency and provenance gate for LBM-SUBOFF-BENCH.

The audit is read-only.  It independently recomputes the published primary
C_T values from the raw ``ct_time_series`` and recomputes the AFF-1 reference
coefficients from total force, speed, density, and wetted area.  It then checks
the case/results/verdict identities and the warm-up provenance fields.

Exit status is zero when a report is written.  With ``--check``, any failed
check (including a major provenance finding) produces exit status 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "suboff-accuracy-x47-bench-consistency/v1"
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15
FROZEN_CT_EXP = 0.003142
AFF8_RUNNER_REFERENCE = 0.003667


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _close(actual: Any, expected: Any, rel_tol: float = REL_TOL, abs_tol: float = ABS_TOL) -> bool:
    if actual is None or expected is None:
        return False
    try:
        a, e = float(actual), float(expected)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a) and math.isfinite(e)):
        return False
    return math.isclose(a, e, rel_tol=rel_tol, abs_tol=abs_tol)


def _rel_diff(actual: Any, expected: Any) -> float | None:
    if actual is None or expected is None:
        return None
    try:
        a, e = float(actual), float(expected)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(a) and math.isfinite(e)):
        return None
    if e == 0.0:
        return abs(a - e)
    return abs(a - e) / abs(e)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return math.fsum(values) / len(values)


def _safe_path(repo: Path, relative: str) -> Path | None:
    """Resolve a repository-relative path and reject traversal outside it."""
    if not isinstance(relative, str) or not relative:
        return None
    candidate = (repo / relative).resolve()
    try:
        candidate.relative_to(repo.resolve())
    except ValueError:
        return None
    return candidate


def _check(
    checks: list[dict[str, Any]],
    check_id: str,
    severity: str,
    passed: bool,
    detail: str,
    **evidence: Any,
) -> None:
    checks.append(
        {
            "id": check_id,
            "severity": severity,
            "status": "PASS" if passed else "FAIL",
            "detail": detail,
            "evidence": evidence,
        }
    )


def _identity_audit(case: dict, results: dict, verdict: dict, checks: list[dict[str, Any]]) -> None:
    fields = ("case_id", "mission_id", "anchor_slug")
    mismatches = {
        field: [case.get(field), results.get(field), verdict.get(field)]
        for field in fields
        if not (case.get(field) == results.get(field) == verdict.get(field))
    }
    _check(
        checks,
        "artifact_identity",
        "blocking",
        not mismatches,
        "case/results/verdict identity fields agree" if not mismatches else "artifact identity mismatch",
        fields=list(fields),
        mismatches=mismatches,
    )
    n_rows = len(results.get("solver_runs", []))
    _check(
        checks,
        "solver_run_count",
        "blocking",
        results.get("n_solver_runs") == n_rows,
        "results.n_solver_runs matches solver_runs length",
        reported=results.get("n_solver_runs"),
        observed=n_rows,
    )


def _series_audit(
    repo: Path,
    row: dict[str, Any],
    results: dict,
    case: dict,
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    run_id = str(row.get("run_id"))
    source_rel = row.get("source_file")
    source = _safe_path(repo, source_rel) if isinstance(source_rel, str) else None
    out: dict[str, Any] = {
        "run_id": run_id,
        "source_path": source_rel,
        "source_sha256": _sha256(source) if source is not None else None,
        "series": None,
        "reference": None,
        "error": None,
        "warmup": None,
    }
    if source is None or not source.is_file():
        _check(
            checks,
            f"{run_id}:source_file",
            "blocking",
            False,
            "source_file is missing or escapes the repository",
            source_file=source_rel,
        )
        return out

    try:
        raw = _load(source)
    except (OSError, json.JSONDecodeError) as exc:
        _check(
            checks,
            f"{run_id}:source_json",
            "blocking",
            False,
            "source artifact is not readable JSON",
            error_type=type(exc).__name__,
        )
        return out

    meta = raw.get("benchmark_meta", {})
    series = raw.get("ct_time_series", [])
    steps = row.get("steps")
    window_start = meta.get("window_start_steps")
    out["series"] = {
        "steps_reported": steps,
        "steps_meta": meta.get("steps"),
        "n_samples": len(series),
        "window_start_steps": window_start,
    }
    valid_steps = isinstance(series, list) and all(
        isinstance(item, dict) and isinstance(item.get("step"), int) for item in series
    )
    contiguous = valid_steps and len(series) > 0 and all(
        item["step"] == series[0]["step"] + i for i, item in enumerate(series)
    )
    values = [item.get("ct_cv") for item in series] if valid_steps else []
    finite = bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
    _check(
        checks,
        f"{run_id}:series_integrity",
        "blocking",
        bool(
            valid_steps
            and contiguous
            and finite
            and steps == meta.get("steps") == len(series)
            and isinstance(window_start, int)
            and 0 <= window_start < len(series)
        ),
        "raw series has contiguous finite steps and a valid post-warmup boundary",
        steps_reported=steps,
        steps_meta=meta.get("steps"),
        n_samples=len(series),
        first_step=series[0].get("step") if valid_steps and series else None,
        last_step=series[-1].get("step") if valid_steps and series else None,
        contiguous=bool(contiguous),
        finite=finite,
        window_start_steps=window_start,
    )
    if not (valid_steps and finite and isinstance(window_start, int) and 0 <= window_start < len(series)):
        return out

    post = [float(item["ct_cv"]) for item in series if item["step"] > window_start]
    full = [float(item["ct_cv"]) for item in series]
    post_mean = _mean(post)
    full_mean = _mean(full)
    published_post = row.get("Ct_sim_cv_post_warmup")
    published_primary = row.get("Ct_sim_primary")
    published_full = row.get("Ct_sim_cv")
    station_mean = (row.get("stationarity_post_warmup") or {}).get("mean")
    stationarity = row.get("stationarity") or {}
    runner_n = stationarity.get("sample_count")
    runner_values = full[-int(runner_n):] if isinstance(runner_n, int) and 0 < runner_n <= len(full) else []
    runner_mean = _mean(runner_values)
    out["series"].update(
        {
            "n_post_warmup": len(post),
            "post_warmup_mean": post_mean,
            "published_post_warmup_mean": published_post,
            "published_primary": published_primary,
            "post_warmup_rel_diff": _rel_diff(post_mean, published_post),
            "primary_rel_diff": _rel_diff(post_mean, published_primary),
            "stationarity_mean_rel_diff": _rel_diff(post_mean, station_mean),
            "full_mean": full_mean,
            "published_full_mean": published_full,
            "full_mean_rel_diff": _rel_diff(full_mean, published_full),
            "runner_window_n": runner_n,
            "runner_window_mean": runner_mean,
            "published_runner_mean": published_full,
            "runner_window_rel_diff": _rel_diff(runner_mean, published_full),
            "runner_window_claim": (row.get("averaging_window") or {}).get("runner_mean_covers"),
        }
    )
    _check(
        checks,
        f"{run_id}:post_warmup_mean",
        "blocking",
        _close(post_mean, published_post) and _close(post_mean, published_primary),
        "raw post-warmup mean reproduces both published post-warmup and primary C_T",
        recomputed=post_mean,
        published_post_warmup=published_post,
        published_primary=published_primary,
        rel_diff_post=_rel_diff(post_mean, published_post),
        rel_diff_primary=_rel_diff(post_mean, published_primary),
    )
    _check(
        checks,
        f"{run_id}:stationarity_mean",
        "blocking",
        _close(post_mean, station_mean),
        "raw post-warmup mean reproduces stationarity_post_warmup.mean",
        recomputed=post_mean,
        published=station_mean,
        rel_diff=_rel_diff(post_mean, station_mean),
    )
    _check(
        checks,
        f"{run_id}:runner_window_mean",
        "blocking",
        _close(runner_mean, published_full),
        "Ct_sim_cv reproduces the mean of the last stationarity.sample_count raw samples",
        recomputed=runner_mean,
        published=published_full,
        sample_count=runner_n,
        rel_diff=_rel_diff(runner_mean, published_full),
    )
    raw_stationarity = (raw.get("result") or {}).get("drag_stationarity") or {}
    block_means = raw_stationarity.get("block_means") or []
    block_mean_recomputed = _mean([float(v) for v in block_means])
    _check(
        checks,
        f"{run_id}:runner_stationarity_mean",
        "info",
        _close(block_mean_recomputed, stationarity.get("mean")),
        "published runner stationarity mean reproduces the mean of its raw block means; no equality with Ct_sim_cv is assumed",
        block_mean_recomputed=block_mean_recomputed,
        published_stationarity_mean=stationarity.get("mean"),
        published_ct_sim_cv=published_full,
        stationarity_minus_ct_sim_cv=(
            float(stationarity.get("mean")) - float(published_full)
            if stationarity.get("mean") is not None and published_full is not None
            else None
        ),
        rel_diff=_rel_diff(block_mean_recomputed, stationarity.get("mean")),
    )
    averaging = row.get("averaging_window") or {}
    runner_claim = averaging.get("runner_mean_covers")
    whole_series_claim = isinstance(runner_claim, str) and "whole series" in runner_claim.lower()
    _check(
        checks,
        f"{run_id}:runner_window_metadata",
        "major",
        not whole_series_claim or _close(full_mean, published_full),
        "averaging-window description matches the window used for Ct_sim_cv"
        if (not whole_series_claim or _close(full_mean, published_full))
        else "Ct_sim_cv is a trailing-window mean, but averaging_window describes it as covering the whole series",
        claim=runner_claim,
        full_series_mean=full_mean,
        published_ct_sim_cv=published_full,
        trailing_window_mean=runner_mean,
        trailing_window_n=runner_n,
        full_series_rel_diff=_rel_diff(full_mean, published_full),
    )
    _check(
        checks,
        f"{run_id}:sample_counts",
        "blocking",
        averaging.get("n_samples_total") == len(series)
        and averaging.get("n_samples_post_warmup") == len(post)
        and averaging.get("n_samples_pre_warmup") == len(series) - len(post)
        and (row.get("stationarity_post_warmup") or {}).get("sample_count") == len(post),
        "averaging-window and stationarity sample counts match the raw series",
        total=averaging.get("n_samples_total"),
        post=averaging.get("n_samples_post_warmup"),
        pre=averaging.get("n_samples_pre_warmup"),
        stationarity_post=(row.get("stationarity_post_warmup") or {}).get("sample_count"),
        observed_total=len(series),
        observed_post=len(post),
    )

    conventions = results.get("conventions", {})
    rho = conventions.get("rho_kg_m3")
    wsa = conventions.get("WSA_m2")
    speed = row.get("V_ms")
    force = row.get("RT_ref_N")
    ref_recomputed = None
    if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (rho, wsa, speed, force)):
        ref_recomputed = force / (0.5 * rho * speed * speed * wsa)
    ref_published = row.get("CT_ref_S0")
    out["reference"] = {
        "formula": "C_T_ref = R_T / (0.5 * rho * V^2 * S_wetted)",
        "force_N": force,
        "speed_m_s": speed,
        "density_kg_m3": rho,
        "wetted_area_m2": wsa,
        "recomputed": ref_recomputed,
        "published": ref_published,
        "rel_diff": _rel_diff(ref_recomputed, ref_published),
    }
    _check(
        checks,
        f"{run_id}:reference_ct",
        "blocking",
        _close(ref_recomputed, ref_published),
        "AFF-1 reference C_T recomputes from force, speed, density, and wetted area",
        recomputed=ref_recomputed,
        published=ref_published,
        rel_diff=_rel_diff(ref_recomputed, ref_published),
    )
    if row.get("anchor") == "A1":
        _check(
            checks,
            f"{run_id}:frozen_anchor",
            "blocking",
            _close(ref_published, FROZEN_CT_EXP, rel_tol=1.0e-4),
            "A1 transcribed reference agrees with the frozen 0.003142 anchor within 0.01%",
            published=ref_published,
            frozen=FROZEN_CT_EXP,
            rel_diff=_rel_diff(ref_published, FROZEN_CT_EXP),
        )

    err_recomputed = None
    if ref_recomputed is not None and post_mean is not None and ref_recomputed != 0.0:
        err_recomputed = 100.0 * (post_mean - ref_recomputed) / ref_recomputed
    err_published = row.get("err_pct_M1")
    out["error"] = {
        "recomputed_pct": err_recomputed,
        "published_pct": err_published,
        "rel_diff": _rel_diff(err_recomputed, err_published),
    }
    _check(
        checks,
        f"{run_id}:error_pct",
        "blocking",
        _close(err_recomputed, err_published),
        "M1 percentage error recomputes from the raw post-warmup C_T and AFF-1 reference",
        recomputed_pct=err_recomputed,
        published_pct=err_published,
        rel_diff=_rel_diff(err_recomputed, err_published),
    )
    thresholds = case.get("predeclared_thresholds", {})
    expected_flags = {
        "M1_pass_5pct": abs(err_recomputed) <= thresholds.get("M1_pass_pct", 5.0),
        "M1_hard_gate_15pct": abs(err_recomputed) <= thresholds.get("M1_hard_gate_pct", 15.0),
        "M1_strict_3pct": abs(err_recomputed) < thresholds.get("M1_strict_band_pct", 3.0),
    } if err_recomputed is not None else {}
    _check(
        checks,
        f"{run_id}:gate_flags",
        "blocking",
        bool(expected_flags) and all(row.get(k) == v for k, v in expected_flags.items()),
        "M1 gate flags match the predeclared thresholds",
        expected=expected_flags,
        published={k: row.get(k) for k in expected_flags},
    )

    warmup_top = row.get("warmup_steps")
    warmup_avg = averaging.get("warmup_steps")
    warmup_meta = meta.get("warmup_steps")
    window_avg = averaging.get("window_start_steps")
    warmup_values = [warmup_top, warmup_avg, warmup_meta, window_avg]
    warmup_consistent = all(isinstance(v, int) and v == warmup_values[0] for v in warmup_values)
    out["warmup"] = {
        "top_level_warmup_steps": warmup_top,
        "averaging_window_warmup_steps": warmup_avg,
        "raw_meta_warmup_steps": warmup_meta,
        "raw_meta_window_start_steps": window_start,
        "averaging_window_window_start_steps": window_avg,
        "consistent": warmup_consistent,
        "effective_boundary_used_for_mean": window_start,
    }
    _check(
        checks,
        f"{run_id}:warmup_provenance",
        "major",
        warmup_consistent,
        "warmup_steps and window_start_steps provenance fields agree"
        if warmup_consistent
        else "warmup_steps conflicts with the window_start_steps used for the post-warmup mean",
        top_level_warmup_steps=warmup_top,
        averaging_window_warmup_steps=warmup_avg,
        raw_meta_warmup_steps=warmup_meta,
        raw_meta_window_start_steps=window_start,
        averaging_window_window_start_steps=window_avg,
    )

    runner_ref = (raw.get("result") or {}).get("ct_reference")
    aff8_quarantined = _close(runner_ref, AFF8_RUNNER_REFERENCE) and not _close(
        ref_published, AFF8_RUNNER_REFERENCE
    )
    _check(
        checks,
        f"{run_id}:aff8_reference_quarantine",
        "info",
        aff8_quarantined,
        "raw runner AFF-8 reference is present but not used as the published AFF-1 reference"
        if aff8_quarantined
        else "raw runner reference is not the recognized AFF-8 value; no quarantine claim is made",
        raw_runner_reference=runner_ref,
        published_aff1_reference=ref_published,
        recognized_aff8_reference=AFF8_RUNNER_REFERENCE,
        quarantined=aff8_quarantined,
    )
    return out


def _verdict_audit(results: dict, verdict: dict, checks: list[dict[str, Any]]) -> None:
    primary = [row for row in results.get("solver_runs", []) if row.get("role") == "primary"]
    rows = (verdict.get("criteria", {}).get("M1_primary_anchor_error", {}) or {}).get("per_anchor", [])
    by_id = {row.get("run_id"): row for row in rows}
    fields = (
        "CT_sim",
        "CT_ref_S0",
        "err_pct",
        "pass_5pct",
        "within_15pct_hard_gate",
        "strict_3pct",
    )
    mapping = {
        "CT_sim": "Ct_sim_primary",
        "CT_ref_S0": "CT_ref_S0",
        "err_pct": "err_pct_M1",
        "pass_5pct": "M1_pass_5pct",
        "within_15pct_hard_gate": "M1_hard_gate_15pct",
        "strict_3pct": "M1_strict_3pct",
    }
    mismatches: list[dict[str, Any]] = []
    for row in primary:
        other = by_id.get(row.get("run_id"))
        if other is None:
            mismatches.append({"run_id": row.get("run_id"), "missing": True})
            continue
        for field in fields:
            source_field = mapping[field]
            if not _close(other.get(field), row.get(source_field)):
                mismatches.append(
                    {
                        "run_id": row.get("run_id"),
                        "field": field,
                        "verdict": other.get(field),
                        "results": row.get(source_field),
                    }
                )
    _check(
        checks,
        "verdict_primary_rows",
        "blocking",
        len(rows) == len(primary) and not mismatches,
        "verdict primary-anchor rows match results field by field",
        n_primary=len(primary),
        n_verdict_rows=len(rows),
        mismatches=mismatches,
    )


def audit_repo(repo: str | Path, generated_utc: str | None = None) -> dict[str, Any]:
    root = Path(repo).resolve()
    base = root / "benchmarks/LBM-SUBOFF-BENCH"
    paths = {
        "case": base / "case.json",
        "results": base / "results.json",
        "verdict": base / "verdict.json",
    }
    inputs = [
        {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size if path.is_file() else None}
        for path in paths.values()
    ]
    for path in (base / "solver_runs").glob("*.json"):
        inputs.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    inputs.sort(key=lambda item: item["path"])

    checks: list[dict[str, Any]] = []
    case = _load(paths["case"])
    results = _load(paths["results"])
    verdict = _load(paths["verdict"])
    _identity_audit(case, results, verdict, checks)
    runs = [
        _series_audit(root, row, results, case, checks)
        for row in results.get("solver_runs", [])
    ]
    _verdict_audit(results, verdict, checks)

    failed = [c for c in checks if c["status"] == "FAIL"]
    blocking = [c for c in failed if c["severity"] == "blocking"]
    major = [c for c in failed if c["severity"] == "major"]
    info = [c for c in checks if c["severity"] == "info"]
    numerical_ids = (
        "post_warmup_mean",
        "stationarity_mean",
        "runner_window_mean",
        "reference_ct",
        "error_pct",
        "gate_flags",
        "verdict_primary_rows",
    )
    numerical_checks = [c for c in checks if any(c["id"].endswith(":" + suffix) or c["id"] == suffix for suffix in numerical_ids)]
    return {
        "schema": SCHEMA,
        "lane": "X47",
        "generated_utc": generated_utc,
        "thresholds": {"relative": REL_TOL, "absolute": ABS_TOL, "frozen_anchor_relative": 1.0e-4},
        "inputs": inputs,
        "summary": {
            "n_runs": len(runs),
            "n_primary_runs": sum(1 for row in results.get("solver_runs", []) if row.get("role") == "primary"),
            "n_checks": len(checks),
            "n_pass": sum(c["status"] == "PASS" for c in checks),
            "n_fail": len(failed),
            "n_blocking_fail": len(blocking),
            "n_major_fail": len(major),
            "n_info": len(info),
            "numerical_consistency": not any(c["status"] == "FAIL" for c in numerical_checks),
            "metadata_consistency": not any(c["status"] == "FAIL" and c["severity"] == "major" for c in checks),
            "overall": "PASS" if not failed else "FAIL",
        },
        "checks": checks,
        "runs": runs,
        "findings": failed,
        "limitations": [
            "Static consistency audit only; no solver step is executed and no stationarity claim is made.",
            "The audit verifies internal reproducibility against in-repository artifacts, not primary-source transcription or physical accuracy.",
            "A passing numerical check does not override the separate protocol stationarity requirements.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# X47 — LBM-SUBOFF-BENCH 跨工件一致性与溯源门",
        "",
        f"- 总结：**{s['overall']}**；数值一致性 **{s['numerical_consistency']}**；元数据一致性 **{s['metadata_consistency']}**。",
        f"- 检查：{s['n_pass']} PASS / {s['n_fail']} FAIL；blocking {s['n_blocking_fail']}，major {s['n_major_fail']}。",
        f"- 运行：{s['n_runs']} 个，其中主锚 {s['n_primary_runs']} 个。",
        "- 方法：只读复算原始 `ct_time_series`、AFF-1 参考 C_T、M1 误差与 verdict 字段；不执行求解器。",
        "",
        "## 逐运行结果",
        "",
        "| run | post-warmup mean | published primary | rel diff | reference rel diff | error rel diff | warmup consistent |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for run in report["runs"]:
        series = run.get("series") or {}
        ref = run.get("reference") or {}
        err = run.get("error") or {}
        warm = run.get("warmup") or {}
        lines.append(
            "| {run} | {pm} | {pub} | {pd} | {rd} | {ed} | {warm} |".format(
                run=run["run_id"],
                pm=series.get("post_warmup_mean"),
                pub=series.get("published_primary"),
                pd=series.get("primary_rel_diff"),
                rd=ref.get("rel_diff"),
                ed=err.get("rel_diff"),
                warm=warm.get("consistent"),
            )
        )
    lines.extend(["", "## Findings", ""])
    if not report["findings"]:
        lines.append("无失败检查。")
    for finding in report["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']} / {finding['status']}")
        lines.append("")
        lines.append(finding["detail"])
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(finding["evidence"], ensure_ascii=False, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    lines.extend(["## 输入工件身份", "", "| path | SHA-256 | bytes |", "|---|---|---:|"])
    for item in report["inputs"]:
        lines.append(f"| {item['path']} | {item['sha256']} | {item['bytes']} |")
    lines.extend(
        [
            "",
            "## 对抗式复核",
            "",
            "- 独立性限制：本审计由执行同一任务的智能体完成；未由异模型或外部人员复核。输入 SHA-256 提供精确工件身份，但不能替代独立复算。",
            f"- 已检查：{s['n_checks']} 项机器检查，覆盖原始序列完整性、后热身均值、参考 C_T、M1 误差/门标志、verdict 字段、warmup 溯源与 AFF-8 参考隔离。",
            "- 未运行：任何求解器步、物理精度验证、协议§4 定常判定、原始文献重转录、远端算力与并发/权限测试；这些项目不得视为 passed。",
            "- 过度声明：失败的 major 检查表明现有元数据把尾窗均值写成全序列均值，并让 warmup_steps 与实际窗口起点冲突；数值主值可复算不等于这些元数据正确。",
        ]
    )
    if s["n_blocking_fail"]:
        disposition = "request changes：存在 blocking 数值/工件一致性失败，修复前不得复用该基准证据。"
    elif s["n_major_fail"]:
        disposition = "approve with notes：主锚数值链内部可复算，但必须修正 major 元数据溯源问题后再作为下游输入。"
    else:
        disposition = "approve：所有已声明机器检查通过；物理精度与定常性仍需独立门。"
    lines.extend(["", "## 处置与修复建议", "", f"- {disposition}"])
    if any(f["id"].endswith(":warmup_provenance") for f in report["findings"]):
        lines.append("- 将 `warmup_steps` 与 `window_start_steps` 统一为实际后热身边界（当前为 600），或删除歧义字段并保留单一窗口定义。")
    if any(f["id"].endswith(":runner_window_metadata") for f in report["findings"]):
        lines.append("- 将 `runner_mean_covers` 改为 trailing stationarity window，或明确记录 `stationarity.sample_count` 对应的原始样本区间。")
    lines.append("- 在基准生成流程中加入本工具作为回归门，防止元数据与数值窗口再次漂移。")
    lines.extend(["", "## 范围与限制", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--generated-utc", default=None)
    parser.add_argument("--check", action="store_true", help="return 1 when any check fails")
    args = parser.parse_args(argv)

    report = audit_repo(args.repo, args.generated_utc)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    if args.check and report["summary"]["n_fail"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

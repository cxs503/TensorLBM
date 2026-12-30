#!/usr/bin/env python3
"""X155 — independent audit of the X151 inlet-turbulence evidence gate.

The audit reproduces the X151 numeric micro campaign on six key arms, recomputes
the tail comparison from raw C_T series, and tests whether X151 binds its evidence
to the preregistration hypothesis rather than merely to a preregistration hash.
No existing file is modified.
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
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x151_inlet_turbulence_sensitivity as x151  # noqa: E402

SCHEMA = "suboff-accuracy/x155-x151-prereg-audit/v1"
TARGET_PAYLOAD = REPO_ROOT / "docs/suboff_accuracy/X151_inlet_turbulence_sensitivity.json"
TARGET_PREREG = REPO_ROOT / "docs/suboff_accuracy/X151_prereg.json"
TARGET_RECEIPT = REPO_ROOT / "docs/suboff_accuracy/X151_report_receipt.json"
TARGET_TOOL = REPO_ROOT / "tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py"
TARGET_TEST = REPO_ROOT / "tools/suboff_accuracy/x151_test_inlet_turbulence_sensitivity.py"
PREREG = REPO_ROOT / "docs/suboff_accuracy/X155_prereg.json"
EVIDENCE = REPO_ROOT / "docs/suboff_accuracy/X155_x151_prereg_audit.json"
MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X155_x151_prereg_audit.md"
VERIFICATION = REPO_ROOT / "docs/suboff_accuracy/X155_verification.json"
EXPECTED_SOURCE_COMMIT = "05cacc4f21ee5e727bdafb49a7a566526e2a65c3"
SEMANTIC_TOKENS = ("入口湍流", "C_T", "TI=5%", "phase", "80 步", "L=20")
MAX_TAIL_EXPECTED = 35.41224557985552


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict_text(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def load_json_strict(path: Path) -> Any:
    return load_json_strict_text(path.read_text(encoding="utf-8"))


def parse_utc(value: Any) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("timestamp must be an ISO UTC datetime")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("timestamp must carry a zero UTC offset")
    return parsed.astimezone(timezone.utc)


def is_utc(value: Any) -> bool:
    try:
        parse_utc(value)
        return True
    except (TypeError, ValueError):
        return False


def mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / len(values)


def trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    xs = list(range(len(values)))
    xm, ym = mean(xs), mean(values)
    sxx = math.fsum((x - xm) ** 2 for x in xs)
    slope = math.fsum((x - xm) * (y - ym) for x, y in zip(xs, values)) / sxx
    return abs(slope) * len(values) / abs(ym) * 100.0 if ym != 0.0 else math.inf


def window_size(n_samples: int) -> int:
    return max(1, int(math.ceil(0.20 * n_samples)))


def independent_comparison(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    a = [float(value) for value in left["ct_series"]]
    b = [float(value) for value in right["ct_series"]]
    if len(a) != len(b):
        raise ValueError("comparison series length mismatch")
    scale = abs(mean(b))
    if scale <= 1.0e-30:
        raise ValueError("baseline C_T scale is too small")
    size = window_size(len(a))
    abs_delta = [abs(x - y) for x, y in zip(a, b)]
    early = mean(abs_delta[:size]) / scale * 100.0
    tail = mean(abs_delta[-size:]) / scale * 100.0
    decay = tail / early if early > 0.0 else None
    signed = (mean(a[-size:]) - mean(b[-size:])) / scale * 100.0
    return {
        "L": left["L"],
        "profile": left["variant"],
        "reference": right["variant"],
        "window_samples": size,
        "early_abs_delta_pct": early,
        "tail_abs_delta_pct": tail,
        "decay_ratio": decay,
        "signed_tail_delta_pct": signed,
    }


def independent_stationarity(series: Sequence[float], *, L: int) -> dict[str, Any]:
    values = [float(value) for value in series]
    total_steps, warmup_steps, u_in = 80, 20, 0.06
    if len(values) != total_steps - warmup_steps:
        raise ValueError("series length mismatch")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("series must be finite")
    flow_through_steps = 2.0 * L / u_in
    half = len(values) // 2
    half_diff = abs(mean(values[:half]) - mean(values[half : 2 * half])) / abs(mean(values)) * 100.0
    trend = trend_pct(values[half : 2 * half])
    n_complete = int(math.floor(len(values) / flow_through_steps + 1.0e-12))
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = len(values) / total_steps
    reasons: list[str] = []
    if warmup_ftt < 2.0:
        reasons.append("warmup_lt_2_ftt")
    if window_fraction < 0.20:
        reasons.append("window_lt_20pct")
    if half_diff > 2.0 or trend > 1.0:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < 8:
        reasons.append("fewer_than_8_complete_ftt_blocks")
    return {
        "stationary": not reasons,
        "label": "定常" if not reasons else "未定常",
        "flow_through_steps": flow_through_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "half_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "ci95_pct": None,
        "n_complete_ftt_blocks": n_complete,
        "reasons": reasons,
    }


def semantic_hits(prereg: dict[str, Any]) -> dict[str, bool]:
    text = json.dumps(prereg, ensure_ascii=False).lower()
    return {token: token.lower() in text for token in SEMANTIC_TOKENS}


def expected_report_binding() -> dict[str, Any]:
    receipt = load_json_strict(TARGET_RECEIPT)
    return {
        "id": receipt["report_id"],
        "title": receipt["title"],
        "markdown_sha256": receipt["markdown_sha256"],
        "figures_count": receipt["figures_count"],
    }


def _all_finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    return True


@contextmanager
def _x151_with_prereg(prereg: dict[str, Any], path: Path | None = None) -> Iterator[None]:
    original = x151.PREREG
    temporary: Path | None = None
    try:
        if path is None:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
                json.dump(prereg, handle, ensure_ascii=False, sort_keys=True)
                temporary = Path(handle.name)
            path = temporary
        x151.PREREG = path
        yield
    finally:
        x151.PREREG = original
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def x151_accepts(payload: dict[str, Any], prereg: dict[str, Any], path: Path | None = None) -> tuple[bool, str | None]:
    try:
        with _x151_with_prereg(prereg, path):
            x151.validate_payload(payload)
        return True, None
    except Exception as exc:  # audit records the exact failure class/message
        return False, f"{type(exc).__name__}: {exc}"


def strict_reasons(
    payload: dict[str, Any], prereg: dict[str, Any], prereg_path: Path | None = None
) -> list[str]:
    reasons: list[str] = []
    if payload.get("schema") != x151.SCHEMA:
        reasons.append("schema_mismatch")
    if not _all_finite(payload):
        reasons.append("nonfinite_value")
    required = (
        "hypothesis",
        "predicted_sign",
        "predicted_magnitude",
        "distinguishing_experiment",
        "falsification_condition",
        "planned_runs",
        "created_at",
    )
    for key in required:
        if key not in prereg or prereg[key] in (None, "", [], {}):
            reasons.append(f"prereg_missing_{key}")
    if prereg.get("lane") != "X151":
        reasons.append("prereg_lane_mismatch")
    if prereg.get("kind") != "hypothesis" or prereg.get("target") is not None:
        reasons.append("prereg_kind_or_target_mismatch")
    hits = semantic_hits(prereg)
    if not all(hits.values()):
        reasons.append("prereg_semantic_tokens_missing_" + ",".join(k for k, v in hits.items() if not v))
    if "Q1 确认算预算表" in str(prereg.get("hypothesis", "")):
        reasons.append("prereg_is_unrelated_budget_hypothesis")
    if not is_utc(prereg.get("created_at")):
        reasons.append("prereg_created_at_not_utc")
    try:
        numeric_error = None
        with _x151_with_prereg(prereg, prereg_path):
            x151.validate_payload(payload)
    except Exception as exc:
        numeric_error = f"{type(exc).__name__}: {exc}"
        reasons.append("x151_numeric_validation_failed")
    embedded = payload.get("prereg", {})
    for key in ("lane", "kind", "target", "created_at"):
        if embedded.get(key) != prereg.get(key):
            reasons.append(f"embedded_prereg_{key}_mismatch")
    if embedded.get("sha256") != canonical_sha256(prereg):
        reasons.append("embedded_prereg_hash_mismatch")
    runs = payload.get("runs", [])
    if runs:
        try:
            prereg_time = parse_utc(prereg.get("created_at"))
        except ValueError:
            prereg_time = None
        for run in runs:
            if run.get("source_commit") != EXPECTED_SOURCE_COMMIT:
                reasons.append(f"source_commit_mismatch:{run.get('run_id')}")
            if not is_utc(run.get("date")):
                reasons.append(f"run_date_not_utc:{run.get('run_id')}")
            elif prereg_time is not None and parse_utc(run["date"]) < prereg_time:
                reasons.append(f"run_before_prereg:{run.get('run_id')}")
    if payload.get("report") != expected_report_binding():
        reasons.append("report_binding_missing_or_mismatched")
    if prereg_path is not None:
        try:
            if prereg_path.is_symlink():
                reasons.append("prereg_path_is_symlink")
            resolved = prereg_path.resolve()
            if not resolved.is_relative_to(REPO_ROOT.resolve()):
                reasons.append("prereg_path_outside_repository")
            if file_sha256(prereg_path) != file_sha256(TARGET_PREREG) and prereg == load_json_strict(TARGET_PREREG):
                reasons.append("prereg_file_content_mismatch")
        except OSError as exc:
            reasons.append(f"prereg_path_unreadable:{type(exc).__name__}")
    return sorted(set(reasons))


def _write_prereg(directory: Path, name: str, prereg: dict[str, Any]) -> Path:
    path = directory / name
    path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def build_mutations(payload: dict[str, Any], prereg: dict[str, Any], directory: Path) -> list[dict[str, Any]]:
    mutations: list[dict[str, Any]] = []

    def add(name: str, *, p: dict[str, Any] | None = None, r: dict[str, Any] | None = None, path: Path | None = None, text: str | None = None) -> None:
        mutations.append({"name": name, "payload": copy.deepcopy(p if p is not None else payload), "prereg": copy.deepcopy(r if r is not None else prereg), "path": path, "text": text})

    add("M01_unrelated_budget_prereg_actual", path=TARGET_PREREG)

    wrong_lane = copy.deepcopy(prereg)
    wrong_lane["lane"] = "X149"
    p = copy.deepcopy(payload)
    p["prereg"]["sha256"] = canonical_sha256(wrong_lane)
    add("M02_wrong_lane_with_updated_hash", p=p, r=wrong_lane)

    late = copy.deepcopy(prereg)
    late["created_at"] = (max(parse_utc(run["date"]) for run in payload["runs"]) + timedelta(seconds=1)).isoformat()
    p = copy.deepcopy(payload)
    p["prereg"]["sha256"] = canonical_sha256(late)
    add("M03_postrun_prereg_with_updated_hash", p=p, r=late)

    minimal = {key: copy.deepcopy(prereg[key]) for key in ("lane", "kind", "target", "created_at")}
    minimal["hypothesis"] = "入口湍流 C_T TI=5% phase 80 L=20"
    p = copy.deepcopy(payload)
    p["prereg"]["sha256"] = canonical_sha256(minimal)
    add("M04_minimal_prereg_missing_contract_fields", p=p, r=minimal)

    p = copy.deepcopy(payload)
    p["runs"][0].pop("source_commit", None)
    add("M05_missing_run_source_commit", p=p, path=TARGET_PREREG)

    p = copy.deepcopy(payload)
    p["runs"][0]["source_commit"] = "f" * 40
    add("M06_fabricated_run_source_commit", p=p, path=TARGET_PREREG)

    p = copy.deepcopy(payload)
    p["runs"][0]["date"] = "2026-12-30T05:49:33"
    add("M07_naive_run_timestamp", p=p, path=TARGET_PREREG)

    add("M08_absent_report_binding", path=TARGET_PREREG)

    p = copy.deepcopy(payload)
    p["report"] = expected_report_binding()
    p["report"]["id"] = 0
    add("M09_false_report_id", p=p, path=TARGET_PREREG)

    p = copy.deepcopy(payload)
    p["ignored_nonfinite"] = float("nan")
    add("M10_ignored_nonfinite_field", p=p, path=TARGET_PREREG)

    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    text = text.replace(f'"schema": "{x151.SCHEMA}"', f'"schema": "tampered", "schema": "{x151.SCHEMA}"', 1)
    add("M11_duplicate_schema_key", path=TARGET_PREREG, text=text)

    link = directory / "M12_symlink.json"
    link.symlink_to(TARGET_PREREG)
    add("M12_symlink_prereg_outside_repository", path=link)
    return mutations


def make_control_prereg(variant: int) -> dict[str, Any]:
    prereg = {
        "lane": "X151",
        "kind": "hypothesis",
        "target": None,
        "hypothesis": "在相同 SUBOFF 微型算例中，壁面相容、零均值、三维随时间脉动的入口湍流强度会改变 C_T 力史；TI=5% 的早期平均绝对差应 >0.1%，且两个独立相位 realization 的尾段差应比各自对 TI=0 的差更小，以支持强度而非确定性相位是主导因素。",
        "predicted_sign": "TI=5% relative to TI=0 is detectable; the phase-reversed control distinguishes intensity from deterministic phase.",
        "predicted_magnitude": "For L=20 and L=30, 80 步 at Re=1000: early absolute difference >0.1%, tail threshold 2%, decay-ratio threshold 0.8.",
        "distinguishing_experiment": "Compare TI=0/1%/5% and a TI=5% phase-reversed realization on the same production micro grids; use domain FTT=2L/u_in.",
        "falsification_condition": "Falsify intensity dominance if the phase-reversed tail difference exceeds 2% or the decay criteria are not met.",
        "planned_runs": ["L=20 ti0/ti1/ti5/ti5_phase_reversed/ti0_repeat", "L=30 ti0/ti1/ti5/ti5_phase_reversed/ti0_repeat"],
        "created_at": "2026-12-30T05:38:59.653770+00:00",
    }
    if variant == 2:
        prereg["updates"] = [{"created_at": "2026-12-30T05:39:40.138116+00:00", "note": "Append-only supplemental phase-control contract fixture."}]
    elif variant == 3:
        prereg["planned_runs"] = "Ten predeclared 80-step arms at L=20/30; no remote jobs."
    elif variant == 4:
        prereg["resource_budget"] = {"local_micro_runs": 10, "steps_per_run": 80, "max_L": 30, "remote_jobs": 0}
    return prereg


def make_control_payload(payload: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    control = copy.deepcopy(payload)
    control["prereg"] = {
        "lane": prereg["lane"],
        "kind": prereg["kind"],
        "target": prereg["target"],
        "created_at": prereg["created_at"],
        "sha256": canonical_sha256(prereg),
    }
    control["report"] = expected_report_binding()
    control["control_notice"] = "Synthetic contract control only; not scientific evidence and not a retroactive repair of X151."
    return control


def evaluate_mutations(payload: dict[str, Any], prereg: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x155_mutations_") as temporary:
        directory = Path(temporary)
        for mutation in build_mutations(payload, prereg, directory):
            if mutation["text"] is not None:
                try:
                    parsed = json.loads(mutation["text"])
                    accepted, error = x151_accepts(parsed, mutation["prereg"], mutation["path"])
                except Exception as exc:
                    accepted, error = False, f"{type(exc).__name__}: {exc}"
                try:
                    load_json_strict_text(mutation["text"])
                    strict_errors: list[str] = []
                except Exception as exc:
                    strict_errors = [f"strict_json_loader:{type(exc).__name__}:{exc}"]
            else:
                accepted, error = x151_accepts(mutation["payload"], mutation["prereg"], mutation["path"])
                strict_errors = strict_reasons(mutation["payload"], mutation["prereg"], mutation["path"])
            results.append({
                "name": mutation["name"],
                "x151_accepted": accepted,
                "x151_error": error,
                "strict_accepted": not strict_errors,
                "strict_reasons": strict_errors,
            })
    return results


def evaluate_controls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index in range(1, 5):
        prereg = make_control_prereg(index)
        control = make_control_payload(payload, prereg)
        accepted, error = x151_accepts(control, prereg)
        reasons = strict_reasons(control, prereg)
        results.append({
            "name": f"C{index:02d}_synthetic_contract_control",
            "x151_accepted": accepted,
            "x151_error": error,
            "strict_accepted": not reasons,
            "strict_reasons": reasons,
            "notice": "Schema-level control only; not admissible scientific evidence.",
        })
    return results


def _run_command(command: list[str]) -> dict[str, Any]:
    started = time.perf_counter()
    proc = subprocess.run(command, cwd=REPO_ROOT, text=True, capture_output=True)
    return {
        "command": " ".join(command),
        "exit_code": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-1000:],
        "wall_s": time.perf_counter() - started,
    }


def shared_registry_observations() -> dict[str, Any]:
    prereg_path = os.environ.get("X155_SHARED_PREREG")
    hypotheses_path = os.environ.get("X155_HYPOTHESES")
    result: dict[str, Any] = {"available": False}
    if not prereg_path or not hypotheses_path:
        return result
    shared = load_json_strict(Path(prereg_path))
    rows = [json.loads(line) for line in Path(hypotheses_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    x151_rows = [row for row in rows if row.get("lane") == "X151"]
    inlet_rows = [row for row in rows if "入口湍流" in row.get("hypothesis", "")]
    result = {
        "available": True,
        "shared_prereg_sha256": file_sha256(Path(prereg_path)),
        "repo_prereg_sha256": file_sha256(TARGET_PREREG),
        "shared_prereg_equals_repo": shared == load_json_strict(TARGET_PREREG),
        "shared_prereg_core_equals_repo": {k: v for k, v in shared.items() if k != "updates"} == load_json_strict(TARGET_PREREG),
        "shared_x151_is_budget": "Q1 确认算预算表" in shared.get("hypothesis", ""),
        "x151_hypothesis_rows": len(x151_rows),
        "x151_inlet_hypothesis_rows": sum("入口湍流" in row.get("hypothesis", "") for row in x151_rows),
        "inlet_hypothesis_lanes": sorted({row.get("lane") for row in inlet_rows}),
        "preexisting_inlet_hypothesis_lanes": sorted({row.get("lane") for row in inlet_rows if row.get("lane") != "X155"}),
        "hypotheses_file_sha256": file_sha256(Path(hypotheses_path)),
    }
    return result


def source_commit_observations() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()

    source_tool = subprocess.check_output(
        ["git", "show", f"{EXPECTED_SOURCE_COMMIT}:tools/suboff_accuracy/x149_inlet_turbulence_sensitivity.py"],
        cwd=REPO_ROOT,
        text=True,
    )
    normalized = source_tool.replace("X149", "X151").replace("x149", "x151")
    return {
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "exists": git("cat-file", "-t", EXPECTED_SOURCE_COMMIT) == "commit",
        "subject": git("show", "-s", "--format=%s", EXPECTED_SOURCE_COMMIT),
        "source_tool_sha256": hashlib.sha256(source_tool.encode()).hexdigest(),
        "current_tool_sha256": file_sha256(TARGET_TOOL),
        "lane_normalized_tool_equal": normalized.encode() == TARGET_TOOL.read_bytes(),
    }


def run_six_arms(payload: dict[str, Any], raw_dir: Path | None = None) -> dict[str, Any]:
    archived = {(run["L"], run["variant"]): run for run in payload["runs"] if not run["repeat"]}
    records: list[dict[str, Any]] = []
    for L in (20, 30):
        for variant in ("ti0", "ti5", "ti5_phase_reversed"):
            if raw_dir is None:
                run = x151.run_arm(L=L, variant=variant, keep_field=False)
            else:
                run = load_json_strict(raw_dir / f"x155_L{L}_{variant}.json")
            reference = archived[(L, variant)]
            max_abs = max(abs(a - b) for a, b in zip(run["ct_series"], reference["ct_series"]))
            records.append({
                "run_id": run["run_id"],
                "L": L,
                "variant": variant,
                "steps": run["steps"],
                "warmup_steps": run["warmup_steps"],
                "C_T": mean(run["ct_series"]),
                "ct_series": run["ct_series"],
                "force_series": run["force_series"],
                "ct_series_sha256": canonical_sha256(run["ct_series"]),
                "max_abs_ct_delta_vs_archive": max_abs,
                "stationarity": independent_stationarity(run["ct_series"], L=L),
                "wall_s": run["wall_s"],
                "source_commit": run["source_commit"],
                "date": run["date"],
            })
    local = {(record["L"], record["variant"]): record for record in records}
    comparisons = []
    for L in (20, 30):
        comparisons.append(independent_comparison(local[(L, "ti5")], local[(L, "ti0")]))
        comparisons.append(independent_comparison(local[(L, "ti5_phase_reversed")], local[(L, "ti0")]))
        comparisons.append(independent_comparison(local[(L, "ti5")], local[(L, "ti5_phase_reversed")]))
    return {
        "records": records,
        "comparisons": comparisons,
        "max_abs_ct_delta_vs_archive": max(record["max_abs_ct_delta_vs_archive"] for record in records),
        "max_tail_abs_delta_pct": max(row["tail_abs_delta_pct"] for row in comparisons if row["reference"] == "ti0"),
        "max_phase_control_tail_abs_delta_pct": max(row["tail_abs_delta_pct"] for row in comparisons if row["reference"] == "ti5_phase_reversed"),
        "all_nonstationary": all(not record["stationarity"]["stationary"] for record in records),
        "solver_steps": sum(record["steps"] for record in records),
        "wall_s_sum": sum(record["wall_s"] for record in records),
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0,
    }


def render_figure(evidence: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = evidence["rerun"]["records"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for variant, label in (("ti0", "TI=0"), ("ti5", "TI=5%"), ("ti5_phase_reversed", "TI=5% reversed")):
        record = next(row for row in records if row["L"] == 30 and row["variant"] == variant)
        axes[0].plot(range(20, 80), record["ct_series"], label=label, linewidth=1.4)
    axes[0].set_xlabel("solver step")
    axes[0].set_ylabel("diagnostic C_T")
    axes[0].set_title("L=30 independent rerun (non-stationary)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    mutations = evidence["mutations"]
    x = list(range(len(mutations)))
    axes[1].bar([i - 0.2 for i in x], [int(row["x151_accepted"]) for row in mutations], width=0.4, label="X151 accepts")
    axes[1].bar([i + 0.2 for i in x], [int(row["strict_accepted"]) for row in mutations], width=0.4, label="X155 strict accepts")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([row["name"].split("_")[0] for row in mutations], rotation=45, fontsize=7)
    axes[1].set_ylim(-0.1, 1.1)
    axes[1].set_ylabel("accept (1) / reject (0)")
    axes[1].set_title("Predeclared evidence mutations")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_markdown(evidence: dict[str, Any]) -> str:
    prereg = evidence["target_prereg"]
    rerun = evidence["rerun"]
    mutations = evidence["mutations"]
    controls = evidence["controls"]
    lines = [
        "# X155 — independent audit of X151 preregistration and evidence provenance",
        "",
        f"**Disposition: REQUEST_CHANGES.** X151 `--check` exits 0 although its preregistration is an unrelated Q1 budget hypothesis. The six key numeric arms reproduce, but the evidence is not admissibly preregistered.",
        "",
        "## Scope and method",
        "",
        "The audit freezes the X151 payload, preregistration, tool, tests, and report receipt; independently reruns L=20/30 TI=0, TI=5%, and phase-reversed arms; recomputes tail comparisons from raw C_T series; and applies 12 predeclared evidence mutations plus four schema-level controls.",
        "",
        "## Preregistration defect",
        "",
        f"- X151 prereg lane/kind: `{prereg['lane']}` / `{prereg['kind']}`.",
        f"- Hypothesis prefix: `{prereg['hypothesis_prefix']}`.",
        f"- Inlet-semantic token hits: `{prereg['semantic_hit_count']}/6`.",
        f"- Shared-registry observation available: `{evidence['shared_registry']['available']}`.",
        f"- X151 `--check` exit code: `{evidence['baseline_commands']['x151_check']['exit_code']}`.",
        "",
        "## Independent numeric reproduction",
        "",
        "| L | variant | C_T | max abs delta vs archive | stationary | wall s |",
        "|---:|:---|---:|---:|:---|---:|",
    ]
    for record in rerun["records"]:
        lines.append(f"| {record['L']} | {record['variant']} | {record['C_T']:.12g} | {record['max_abs_ct_delta_vs_archive']:.3g} | {record['stationarity']['label']} | {record['wall_s']:.3f} |")
    lines += [
        "",
        f"- Maximum absolute C_T-series difference versus archive: **{rerun['max_abs_ct_delta_vs_archive']:.12g}**.",
        f"- Independently recomputed maximum tail absolute difference: **{rerun['max_tail_abs_delta_pct']:.12g}%**.",
        f"- All six reruns non-stationary: **{rerun['all_nonstationary']}**.",
        "",
        "## Mutation results",
        "",
        "| mutation | X151 accepts | X155 strict accepts | strict reasons |",
        "|:---|:---:|:---:|:---|",
    ]
    for row in mutations:
        lines.append(f"| {row['name']} | {row['x151_accepted']} | {row['strict_accepted']} | {'; '.join(row['strict_reasons'])} |")
    lines += [
        "",
        f"- X151 false accepts: **{sum(row['x151_accepted'] for row in mutations)}/{len(mutations)}**.",
        f"- Strict rejections: **{sum(not row['strict_accepted'] for row in mutations)}/{len(mutations)}**.",
        f"- Schema-level controls accepted: **{sum(row['strict_accepted'] for row in controls)}/{len(controls)}** (synthetic contract controls, not scientific evidence).",
        "",
        "## Limits and claim boundary",
        "",
        "The rerun uses the same production operator implementation; independence is in execution and arithmetic, not in an independently implemented inlet model. No remote or GPU job was used. No main-anchor C_T accuracy is claimed. The four accepted controls test gate discrimination only and do not repair X151 retroactively.",
        "",
        "## Verification",
        "",
        f"- X151 pytest: {evidence['baseline_commands']['x151_pytest']['stdout_tail'].strip().splitlines()[-1] if evidence['baseline_commands']['x151_pytest']['stdout_tail'].strip() else 'see JSON'}",
        "- X155 `--check` validates this evidence without rerunning solver steps.",
        "- X155 pytest and strict site-scan receipts: `X155_verification.json`.",
        "- Status: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def build_evidence(raw_dir: Path | None = None) -> dict[str, Any]:
    payload = load_json_strict(TARGET_PAYLOAD)
    prereg = load_json_strict(TARGET_PREREG)
    own_prereg = load_json_strict(PREREG)
    baseline_check = _run_command([sys.executable, "tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py", "--check"])
    baseline_pytest = _run_command([sys.executable, "-m", "pytest", "-q", "tools/suboff_accuracy/x151_test_inlet_turbulence_sensitivity.py"])
    mutations = evaluate_mutations(payload, prereg)
    controls = evaluate_controls(payload)
    rerun = run_six_arms(payload, raw_dir)
    evidence = {
        "schema": SCHEMA,
        "lane": "X155",
        "kind": "audit",
        "target": "X151 inlet-turbulence preregistration and evidence gate",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prereg": {"lane": own_prereg["lane"], "kind": own_prereg["kind"], "created_at": own_prereg["created_at"], "sha256": file_sha256(PREREG)},
        "target_files": {path.name: file_sha256(path) for path in (TARGET_PAYLOAD, TARGET_PREREG, TARGET_RECEIPT, TARGET_TOOL, TARGET_TEST)},
        "target_prereg": {
            "lane": prereg["lane"],
            "kind": prereg["kind"],
            "created_at": prereg["created_at"],
            "hypothesis_prefix": prereg["hypothesis"][:80],
            "semantic_hits": semantic_hits(prereg),
            "semantic_hit_count": sum(semantic_hits(prereg).values()),
            "sha256": file_sha256(TARGET_PREREG),
        },
        "shared_registry": shared_registry_observations(),
        "source_commit": source_commit_observations(),
        "baseline_commands": {"x151_check": baseline_check, "x151_pytest": baseline_pytest},
        "mutations": mutations,
        "controls": controls,
        "rerun": rerun,
        "summary": {
            "x151_check_exit_code": baseline_check["exit_code"],
            "x151_pytest_exit_code": baseline_pytest["exit_code"],
            "x151_false_accepts": sum(row["x151_accepted"] for row in mutations),
            "mutation_count": len(mutations),
            "strict_rejections": sum(not row["strict_accepted"] for row in mutations),
            "controls_accepted": sum(row["strict_accepted"] for row in controls),
            "control_count": len(controls),
            "max_abs_ct_delta_vs_archive": rerun["max_abs_ct_delta_vs_archive"],
            "max_tail_abs_delta_pct": rerun["max_tail_abs_delta_pct"],
            "all_nonstationary": rerun["all_nonstationary"],
        },
        "independence": "Independent execution and arithmetic by the audit executor; same production inlet operator; no second-model review.",
        "disposition": "REQUEST_CHANGES",
        "overstated_claims": [
            "X151 --check PASS does not establish valid preregistration.",
            "The reproduced micro C_T values are diagnostic and non-stationary, not main-anchor accuracy.",
            "Synthetic contract controls are not scientific evidence and do not repair X151 retroactively.",
        ],
    }
    return evidence


def validate_evidence(evidence: dict[str, Any]) -> None:
    if evidence.get("schema") != SCHEMA or evidence.get("lane") != "X155":
        raise ValueError("evidence schema/lane mismatch")
    for name, expected in evidence["target_files"].items():
        path = REPO_ROOT / "docs/suboff_accuracy" / name if name.startswith("X151_") else REPO_ROOT / "tools/suboff_accuracy" / name
        if file_sha256(path) != expected:
            raise ValueError(f"target hash mismatch: {name}")
    if file_sha256(PREREG) != evidence["prereg"]["sha256"]:
        raise ValueError("X155 prereg hash mismatch")
    summary = evidence["summary"]
    if summary["x151_check_exit_code"] != 0 or summary["x151_pytest_exit_code"] != 0:
        raise ValueError("X151 baseline command failed")
    if summary["x151_false_accepts"] < 10 or summary["mutation_count"] != 12:
        raise ValueError("mutation prediction not met")
    if summary["strict_rejections"] != 12 or summary["controls_accepted"] != 4:
        raise ValueError("strict gate prediction not met")
    if summary["max_abs_ct_delta_vs_archive"] > 1.0e-12:
        raise ValueError("numeric reproduction tolerance exceeded")
    if not math.isclose(summary["max_tail_abs_delta_pct"], MAX_TAIL_EXPECTED, rel_tol=1.0e-10, abs_tol=1.0e-12):
        raise ValueError("tail comparison mismatch")
    if summary["all_nonstationary"] is not True:
        raise ValueError("stationarity label mismatch")
    records = evidence["rerun"]["records"]
    if len(records) != 6 or evidence["rerun"]["solver_steps"] != 480:
        raise ValueError("rerun scope mismatch")
    for record in records:
        if canonical_sha256(record["ct_series"]) != record["ct_series_sha256"]:
            raise ValueError("rerun series hash mismatch")
        if record["stationarity"]["stationary"] is not False:
            raise ValueError("rerun stationarity mismatch")
    local = {(record["L"], record["variant"]): record for record in records}
    recomputed = max(
        independent_comparison(local[(30, "ti5")], local[(30, "ti0")])["tail_abs_delta_pct"],
        independent_comparison(local[(30, "ti5_phase_reversed")], local[(30, "ti0")])["tail_abs_delta_pct"],
    )
    if not math.isclose(recomputed, summary["max_tail_abs_delta_pct"], rel_tol=1.0e-13, abs_tol=1.0e-13):
        raise ValueError("stored comparison does not match raw series")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run the audit campaign and write evidence")
    mode.add_argument("--arm", nargs=2, metavar=("L", "VARIANT"), help="run one raw audit arm")
    mode.add_argument("--assemble", action="store_true", help="assemble evidence from raw audit arms")
    mode.add_argument("--check", action="store_true", help="validate checked-in audit evidence")
    mode.add_argument("--figure", type=Path, help="render the audit figure from checked-in evidence")
    parser.add_argument("--raw-out", type=Path, help="raw output path for --arm")
    parser.add_argument("--raw-dir", type=Path, help="raw arm directory for --assemble")
    args = parser.parse_args(argv)
    if args.arm:
        if args.raw_out is None:
            parser.error("--arm requires --raw-out")
        L = int(args.arm[0])
        variant = args.arm[1]
        if L not in (20, 30) or variant not in ("ti0", "ti5", "ti5_phase_reversed"):
            parser.error("unsupported audit arm")
        run = x151.run_arm(L=L, variant=variant, keep_field=False)
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(run, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"wrote {args.raw_out}")
        return 0
    if args.assemble:
        if args.raw_dir is None:
            parser.error("--assemble requires --raw-dir")
        evidence = build_evidence(args.raw_dir)
        validate_evidence(evidence)
        EVIDENCE.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        MARKDOWN.write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps(evidence["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    if args.run:
        evidence = build_evidence()
        validate_evidence(evidence)
        EVIDENCE.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        MARKDOWN.write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps(evidence["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    evidence = load_json_strict(EVIDENCE)
    validate_evidence(evidence)
    if args.figure:
        render_figure(evidence, args.figure)
        print(f"wrote {args.figure}")
    else:
        print(json.dumps(evidence["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

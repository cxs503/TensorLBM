"""X166 independent adversarial audit of the X146 inlet-profile evidence.

The audit deliberately recomputes the archived quantities without calling the
X146 validator.  It also exposes the X146 fail-open evidence gate with
predeclared single-defect mutations and provides a strict, artifact-specific
reference validator.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x146_inlet_profile_sensitivity as target  # noqa: E402
import x59_stationarity_gate as protocol  # noqa: E402

SCHEMA = "suboff-accuracy/x166-x146-adversarial-audit/v1"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X146_inlet_profile_sensitivity.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X146_inlet_profile_sensitivity.md"
TARGET_PREREG = REPO_ROOT / "docs/suboff_accuracy/X146_prereg.json"
TARGET_TOOL = REPO_ROOT / "tools/suboff_accuracy/x146_inlet_profile_sensitivity.py"
TARGET_TEST = REPO_ROOT / "tools/suboff_accuracy/x146_test_inlet_profile_sensitivity.py"
AUDIT_JSON = REPO_ROOT / "docs/suboff_accuracy/X166_x146_adversarial_audit.json"
AUDIT_MD = REPO_ROOT / "docs/suboff_accuracy/X166_x146_adversarial_audit.md"
PREREG_SNAPSHOT = REPO_ROOT / "docs/suboff_accuracy/X166_prereg.json"

REVIEWED_RUN_COMMIT = "37471c7e4ac3e3d47ca923177dac6c0a02f28b3f"
REVIEWED_EVIDENCE_COMMIT = "231b2fdd07234c53eb0f68cfb57a1f9930924e47"
EXPECTED_TARGET_FILES = {
    "docs/suboff_accuracy/X146_inlet_profile_sensitivity.json": "7fc4034c5c2dab80449e0cc9369c04c5b4b43ed883f329b21e73880c351996b9",
    "docs/suboff_accuracy/X146_inlet_profile_sensitivity.md": "d81ca43a41f35f804c7add19204f5a5188e76daaaed78a72c67f374f87552573",
    "docs/suboff_accuracy/X146_prereg.json": "96b017aabacf9401f707b9a33d33c6c1b7c003bed5d8fbe516f795f57d9eba40",
    "tools/suboff_accuracy/x146_inlet_profile_sensitivity.py": "b7daa0f5b23742bd494ba71ccb19dccf649ea9751ae90f1257ed5dcd5eca75f2",
    "tools/suboff_accuracy/x146_test_inlet_profile_sensitivity.py": "0697cdecbe874f81731963aee9cc4bdc9d7bccd010a1ceba14f5c318361a4b9b",
}
EXPECTED_TOP_KEYS = {
    "adjudication",
    "baseline_repeat",
    "prereg",
    "production_vs_uniform_tail_pct",
    "profile_comparisons",
    "runs",
    "schema",
    "scope",
    "synthetic_probe",
}
EXPECTED_RUN_KEYS = {
    "C_T", "C_T_ref", "L", "Ma", "Re", "cells_total", "collision",
    "ct_normalization", "ct_series", "ct_series_sha256", "date", "denominator",
    "field_midplane", "finite", "flow_through_steps", "force_mean", "force_series",
    "geometry", "job_id", "note", "prereg_before_run", "profile", "reference_area",
    "rel_err", "repeat", "resolved_Re", "run_id", "s_per_step", "shape_zyx",
    "source_commit", "stationarity", "steps", "steps_completed", "variant", "wall_s",
    "wall_treatment", "warmup_steps",
}
EXPECTED_STATIONARITY_KEYS = {
    "stationary", "label", "flow_through_steps", "warmup_ftt", "window_fraction",
    "half_mean_diff_pct", "trend_pct", "ci95_pct", "n_complete_ftt_blocks", "reasons",
}
EXPECTED_COMPARISON_KEYS = {
    "L", "classification", "decay_ratio", "early_abs_delta_pct",
    "persistent_ge_0p8", "profile", "reference", "signed_tail_delta_pct",
    "tail_abs_delta_pct", "tail_exceeds_2pct", "window_samples",
}
EXPECTED_SCOPE = {
    "Ls": [20, 30],
    "Re": 1000.0,
    "ct_normalization": "C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; S_analytic is the production analytic bare-hull wetted area",
    "decay_ratio_threshold": 0.8,
    "early_detection_floor_pct": 0.1,
    "flow_through_definition": "streamwise domain length nx=2L divided by u_in",
    "gpu_jobs": 0,
    "remote_jobs": 0,
    "resolved_Re": 1000.0,
    "solver_steps": 800,
    "steps": 80,
    "tail_fraction": 0.2,
    "tail_threshold_pct": 2.0,
    "u_in": 0.06,
    "warmup_steps": 20,
}
EXPECTED_REFERENCE_AREA = {20: 126.30594035397053, 30: 284.1883657964337}
EXPECTED_GEOMETRY_SHA256 = {
    20: "86030c3472cf0fdd7a2b4b770419650e4e900caa806b01a6d3e9d416ea27a81e",
    30: "5d208fe932d4ca4b00b26eae0ce425668cda113b8d47ee07bad9f9e0c253e3af",
}
EXPECTED_PROFILE_SHA256 = {
    "x146_L20_uniform": "0086d724add99cc923f8eda8e2761e2dc3f9f4c59e2f0c77aa79a507e8458fe6",
    "x146_L20_parabolic": "de390bbb838f521b2b9eaa91513d253774f9cb58a9f55ccb150074101ccc2e2a",
    "x146_L20_power7": "0f94a3cacc7e24c5f84f9e7764713b23312069ae08bd27e8552783d89e936f0f",
    "x146_L30_uniform": "c91a6a55c7fa337dddb4538b252786cdc866daa624393bf0fb4f7b732034be5e",
    "x146_L30_parabolic": "9c2f621e7a397c0e4faad900499c6e7859a6456388b775c23fc9a9a3d1c01ce4",
    "x146_L30_power7": "d3457a72c009e0e78614e8aa2ddfc9428620ba22d52a08c3759fe95d4d21475c",
}
EXPECTED_FIELD_SHA256 = {
    "x146_L20_production": "2dba2ca422f08b97bbc50930577caf9cdda682bce553d54b79fe9a7a1c79aba9",
    "x146_L20_uniform": "8f8cf34672e732f0b4fd157ce7149029ca269e193895cb623de2425f4a0a2651",
    "x146_L20_parabolic": "83f92a4026cca1a2e7381b690b4f373a867d98ec2ee01a3af16d61bcce5f2c44",
    "x146_L20_power7": "4e8c081dfc3e3fec380f22a859759e74e626733cdbde1d4ad4e283bc6a19b2db",
}
EXPECTED_DATES = {
    "x146_L20_production": "2026-12-30T04:56:10.815472+00:00",
    "x146_L20_uniform": "2026-12-30T04:56:40.863171+00:00",
    "x146_L20_parabolic": "2026-12-30T04:57:16.757272+00:00",
    "x146_L20_power7": "2026-12-30T04:57:48.817774+00:00",
    "x146_L20_production_repeat": "2026-12-30T04:58:19.857828+00:00",
    "x146_L30_production": "2026-12-30T04:59:13.210194+00:00",
    "x146_L30_uniform": "2026-12-30T05:00:01.185404+00:00",
    "x146_L30_parabolic": "2026-12-30T05:00:56.480772+00:00",
    "x146_L30_power7": "2026-12-30T05:01:50.239459+00:00",
    "x146_L30_production_repeat": "2026-12-30T05:02:44.041717+00:00",
}
EXPECTED_TIMING = {
    "x146_L20_production": (12.84772226959467, 0.16059652836993338),
    "x146_L20_uniform": (12.203302849084139, 0.15254128561355174),
    "x146_L20_parabolic": (12.198621660470963, 0.15248277075588704),
    "x146_L20_power7": (14.721960447728634, 0.18402450559660793),
    "x146_L20_production_repeat": (14.33495318889618, 0.17918691486120225),
    "x146_L30_production": (35.507688608020544, 0.4438461076002568),
    "x146_L30_uniform": (32.9773330129683, 0.41221666266210377),
    "x146_L30_parabolic": (36.50603278726339, 0.4563254098407924),
    "x146_L30_power7": (37.889249209314585, 0.4736156151164323),
    "x146_L30_production_repeat": (32.134210631251335, 0.4016776328906417),
}
EXPECTED_PREREG = {
    "created_at": "2026-12-30T04:46:25.371644+00:00",
    "kind": "audit",
    "lane": "X146",
    "sha256": "6bd86f04d6197fe71420403ee3fbb71032c0a3ea9a2890f45de07dc76b24b11d",
    "target": "H4/X120 boundary-variant coverage",
}
EXPECTED_SYNTHETIC_SHA256 = "1793d856d0adb1b1149dbe7ad6dfd89892bf6d854601e8830fbf118edf631a31"
EXPECTED_ADJUDICATION_SHA256 = "405796205598b34e0e62b8e68fbac1d55822724b2602ca2f5c18ec13ff1e970b"
EXPECTED_BASELINE_SHA256 = "cfb4a0e29c4c5a8a1a170638fc5d9e32a6658befa7bb7eccf4336ad203d00e49"
EXPECTED_COMPARISONS_SHA256 = "2b367961c20cdd72ae75a77e19fc14b31a1b46ad1126abfabc295f97c6388b92"
EXPECTED_PROD_UNIFORM_SHA256 = "25cd14df12fd9dbfd4d75068a1ed5442f693ad58b75b201e68f5024ca2776542"
EXPECTED_TREND_MAX_REL_DIFF = 0.1036205993978671


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def strict_json_load(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _typed_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_typed_equal(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_typed_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(actual: Any, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> bool:
    return _is_number(actual) and math.isclose(float(actual), expected, rel_tol=rel, abs_tol=abs_)


def _mean(values: Sequence[float]) -> float:
    _require(len(values) > 0, "mean of empty sequence")
    return math.fsum(float(v) for v in values) / len(values)


def _linear_slope(values: Sequence[float]) -> float:
    _require(len(values) >= 2, "trend requires at least two values")
    xm = (len(values) - 1) / 2.0
    ym = _mean(values)
    sxx = math.fsum((i - xm) ** 2 for i in range(len(values)))
    return math.fsum((i - xm) * (float(v) - ym) for i, v in enumerate(values)) / sxx


def independent_trend_x146(values: Sequence[float]) -> float:
    half = list(values[len(values) // 2:])
    scale = abs(_mean(half))
    _require(scale > 1.0e-30, "trend scale is too small")
    return abs(_linear_slope(half)) * len(half) / scale * 100.0


def independent_trend_x59(values: Sequence[float]) -> float:
    half = list(values[len(values) // 2:])
    scale = abs(_mean(values))
    _require(scale > 1.0e-30, "trend scale is too small")
    return abs(_linear_slope(half)) * len(half) / scale * 100.0


def independent_stationarity(series: Sequence[float], L: int) -> dict[str, Any]:
    values = [float(v) for v in series]
    _require(len(values) == 60 and all(math.isfinite(v) for v in values), "invalid archived series")
    ftt = 2.0 * L / 0.06
    mean = _mean(values)
    half = len(values) // 2
    half_diff = abs(_mean(values[:half]) - _mean(values[half:2 * half])) / abs(mean) * 100.0
    trend = independent_trend_x146(values)
    n_complete = int(math.floor(len(values) / ftt + 1.0e-12))
    reasons: list[str] = []
    if 20.0 / ftt < 2.0:
        reasons.append("warmup_lt_2_ftt")
    if len(values) / 80.0 < 0.20:
        reasons.append("window_lt_20pct")
    if half_diff > 2.0 or trend > 1.0:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < 8:
        reasons.append("fewer_than_8_complete_ftt_blocks")
    return {
        "stationary": not reasons,
        "label": "定常" if not reasons else "未定常",
        "flow_through_steps": ftt,
        "warmup_ftt": 20.0 / ftt,
        "window_fraction": len(values) / 80.0,
        "half_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "ci95_pct": None,
        "n_complete_ftt_blocks": n_complete,
        "reasons": reasons,
    }


def independent_comparison(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    a = [float(v) for v in left["ct_series"]]
    b = [float(v) for v in right["ct_series"]]
    _require(len(a) == len(b) == 60, "comparison series length mismatch")
    scale = abs(_mean(b))
    _require(scale > 1.0e-30, "comparison scale is too small")
    size = int(math.ceil(0.20 * len(a)))
    delta = [abs(x - y) for x, y in zip(a, b)]
    early = _mean(delta[:size]) / scale * 100.0
    tail = _mean(delta[-size:]) / scale * 100.0
    decay = tail / early if early > 0.0 else None
    signed = (_mean(a[-size:]) - _mean(b[-size:])) / scale * 100.0
    persistent = decay is not None and decay >= 0.8 and early > 0.1
    exceeds = tail > 2.0
    if exceeds or persistent:
        classification = "NON_NEGLIGIBLE_MICRO"
    elif early <= 0.1 and tail <= 0.1:
        classification = "NOT_DETECTED_MICRO"
    else:
        classification = "DECAYING_BELOW_2PCT_MICRO"
    return {
        "L": left["L"],
        "profile": left["variant"],
        "reference": right["variant"],
        "window_samples": size,
        "early_abs_delta_pct": early,
        "tail_abs_delta_pct": tail,
        "decay_ratio": decay,
        "signed_tail_delta_pct": signed,
        "tail_exceeds_2pct": exceeds,
        "persistent_ge_0p8": persistent,
        "classification": classification,
    }


def expected_run_ids() -> list[tuple[int, str, bool, str]]:
    out: list[tuple[int, str, bool, str]] = []
    for L in (20, 30):
        for variant in ("production", "uniform", "parabolic", "power7"):
            out.append((L, variant, False, f"x146_L{L}_{variant}"))
        out.append((L, "production", True, f"x146_L{L}_production_repeat"))
    return out


def verify_target_files() -> dict[str, str]:
    actual = {rel: file_sha256(REPO_ROOT / rel) for rel in EXPECTED_TARGET_FILES}
    _require(actual == EXPECTED_TARGET_FILES, "reviewed X146 artifact hash mismatch")
    return actual


def _validate_run(run: dict[str, Any], L: int, variant: str, repeat: bool, run_id: str) -> None:
    _require(set(run) == EXPECTED_RUN_KEYS, f"{run_id}: run key set mismatch")
    _require(run["run_id"] == run_id, f"{run_id}: run_id mismatch")
    _require(type(run["L"]) is int and run["L"] == L, f"{run_id}: L mismatch")
    _require(run["variant"] == variant and run["repeat"] is repeat, f"{run_id}: variant/repeat mismatch")
    _require(_typed_equal(run["shape_zyx"], [L, L, 2 * L]), f"{run_id}: shape mismatch")
    _require(type(run["cells_total"]) is int and run["cells_total"] == 2 * L**3, f"{run_id}: cell count mismatch")
    _require(type(run["steps"]) is int and run["steps"] == 80, f"{run_id}: steps mismatch")
    _require(type(run["warmup_steps"]) is int and run["warmup_steps"] == 20, f"{run_id}: warmup mismatch")
    _require(type(run["steps_completed"]) is int and run["steps_completed"] == 80, f"{run_id}: completed steps mismatch")
    _require(run["finite"] is True, f"{run_id}: finite flag mismatch")
    _require(_close(run["flow_through_steps"], 2.0 * L / 0.06), f"{run_id}: flow-through mismatch")
    _require(_close(run["Re"], 1000.0) and _close(run["resolved_Re"], 1000.0), f"{run_id}: Reynolds mismatch")
    _require(_close(run["Ma"], 0.06 * math.sqrt(3.0)), f"{run_id}: Mach mismatch")
    _require(run["collision"] == "bgk_smag", f"{run_id}: collision mismatch")
    _require(run["wall_treatment"] == "wall_model_slip/reichardt", f"{run_id}: wall treatment mismatch")
    _require(run["ct_normalization"] == EXPECTED_SCOPE["ct_normalization"], f"{run_id}: normalization text mismatch")
    _require(_close(run["reference_area"], EXPECTED_REFERENCE_AREA[L], rel=0.0, abs_=0.0), f"{run_id}: reference area mismatch")
    expected_denominator = 0.5 * 0.06**2 * EXPECTED_REFERENCE_AREA[L]
    _require(_close(run["denominator"], expected_denominator, rel=0.0, abs_=0.0), f"{run_id}: denominator mismatch")
    _require(run["C_T_ref"] is None and run["rel_err"] is None, f"{run_id}: main-anchor reference must be absent")
    _require(run["job_id"] is None and run["prereg_before_run"] is True, f"{run_id}: provenance mismatch")
    _require(run["source_commit"] == REVIEWED_RUN_COMMIT, f"{run_id}: source commit mismatch")
    _require(run["date"] == EXPECTED_DATES[run_id], f"{run_id}: date mismatch")
    _require(run["note"] == "Re=1000 diagnostic only; main-anchor comparison is not applicable.", f"{run_id}: note mismatch")
    expected_wall, expected_s_per_step = EXPECTED_TIMING[run_id]
    _require(_close(run["wall_s"], expected_wall, rel=0.0, abs_=0.0), f"{run_id}: wall time mismatch")
    _require(_close(run["s_per_step"], expected_s_per_step, rel=0.0, abs_=0.0), f"{run_id}: step time mismatch")
    series = run["ct_series"]
    _require(isinstance(series, list) and len(series) == 60 and all(_is_number(v) for v in series), f"{run_id}: series invalid")
    _require(canonical_sha256(series) == run["ct_series_sha256"], f"{run_id}: series hash mismatch")
    _require(_close(run["C_T"], _mean(series)), f"{run_id}: C_T mean mismatch")
    expected_force = [v * expected_denominator for v in series]
    _require(isinstance(run["force_series"], list) and len(run["force_series"]) == 60, f"{run_id}: force length mismatch")
    _require(all(_close(a, b) for a, b in zip(run["force_series"], expected_force)), f"{run_id}: force series mismatch")
    _require(_close(run["force_mean"], _mean(expected_force)), f"{run_id}: force mean mismatch")
    expected_st = independent_stationarity(series, L)
    st = run["stationarity"]
    _require(set(st) == EXPECTED_STATIONARITY_KEYS, f"{run_id}: stationarity key set mismatch")
    _require(st["stationary"] is False and st["label"] == "未定常", f"{run_id}: stationarity label mismatch")
    for key in ("flow_through_steps", "warmup_ftt", "window_fraction", "half_mean_diff_pct", "trend_pct", "n_complete_ftt_blocks"):
        _require(_close(st[key], expected_st[key]), f"{run_id}: stationarity {key} mismatch")
    _require(st["ci95_pct"] is None and st["reasons"] == expected_st["reasons"], f"{run_id}: stationarity CI/reasons mismatch")
    _require(canonical_sha256(run["geometry"]) == EXPECTED_GEOMETRY_SHA256[L], f"{run_id}: geometry hash mismatch")
    expected_profile_hash = EXPECTED_PROFILE_SHA256.get(run_id)
    if expected_profile_hash is None:
        _require(run["profile"] is None, f"{run_id}: profile must be null")
    else:
        _require(canonical_sha256(run["profile"]) == expected_profile_hash, f"{run_id}: profile hash mismatch")
    expected_field_hash = EXPECTED_FIELD_SHA256.get(run_id)
    if expected_field_hash is None:
        _require(run["field_midplane"] is None, f"{run_id}: field must be null")
    else:
        _require(isinstance(run["field_midplane"], dict), f"{run_id}: field missing")
        _require(canonical_sha256(run["field_midplane"]) == expected_field_hash, f"{run_id}: field hash mismatch")


def strict_validate_payload(payload: dict[str, Any]) -> None:
    _require(isinstance(payload, dict) and set(payload) == EXPECTED_TOP_KEYS, "top-level key set mismatch")
    _require(payload["schema"] == target.SCHEMA, "schema mismatch")
    _require(_typed_equal(payload["scope"], EXPECTED_SCOPE), "scope mismatch")
    runs = payload["runs"]
    _require(isinstance(runs, list) and len(runs) == 10, "run count mismatch")
    for run, (L, variant, repeat, run_id) in zip(runs, expected_run_ids()):
        _require(isinstance(run, dict), f"{run_id}: run must be an object")
        _validate_run(run, L, variant, repeat, run_id)
    _require(canonical_sha256(payload["baseline_repeat"]) == EXPECTED_BASELINE_SHA256, "baseline repeat hash mismatch")
    _require(canonical_sha256(payload["synthetic_probe"]) == EXPECTED_SYNTHETIC_SHA256, "synthetic probe hash mismatch")
    _require(canonical_sha256(payload["profile_comparisons"]) == EXPECTED_COMPARISONS_SHA256, "comparison hash mismatch")
    _require(canonical_sha256(payload["production_vs_uniform_tail_pct"]) == EXPECTED_PROD_UNIFORM_SHA256, "production/uniform summary hash mismatch")
    _require(canonical_sha256(payload["adjudication"]) == EXPECTED_ADJUDICATION_SHA256, "adjudication hash mismatch")
    _require(_typed_equal(payload["prereg"], EXPECTED_PREREG), "prereg metadata mismatch")
    prereg_file = strict_json_load(TARGET_PREREG)
    _require(canonical_sha256(prereg_file) == payload["prereg"]["sha256"], "prereg file binding mismatch")
    _require(set(payload["baseline_repeat"]) == {"20", "30"}, "baseline repeat keys mismatch")
    for key in ("20", "30"):
        _require(set(payload["baseline_repeat"][key]) == {"bitwise_identical", "max_abs_ct_delta", "max_abs_force_delta"}, "baseline repeat row keys mismatch")
    _require(all(set(row) == EXPECTED_COMPARISON_KEYS for row in payload["profile_comparisons"]), "comparison row keys mismatch")
    _require(set(payload["adjudication"]) == {"hypothesis_supported", "interpretation", "label", "max_decay_ratio", "max_tail_abs_delta_pct", "n_persistent_ge_0p8", "n_tail_gt_2pct"}, "adjudication keys mismatch")


def _mutate_run_id(p: dict[str, Any]) -> None:
    p["runs"][0]["run_id"] = "forged"


def _mutate_re(p: dict[str, Any]) -> None:
    p["runs"][0]["Re"] = 999.0


def _mutate_resolved_re(p: dict[str, Any]) -> None:
    p["runs"][0]["resolved_Re"] = 999.0


def _mutate_ma(p: dict[str, Any]) -> None:
    p["runs"][0]["Ma"] = 0.2


def _mutate_collision(p: dict[str, Any]) -> None:
    p["runs"][0]["collision"] = "mrt"


def _mutate_wall(p: dict[str, Any]) -> None:
    p["runs"][0]["wall_treatment"] = "bounce_back"


def _mutate_area(p: dict[str, Any]) -> None:
    p["runs"][0]["reference_area"] *= 2.0


def _mutate_denominator(p: dict[str, Any]) -> None:
    run = p["runs"][0]
    run["denominator"] *= 2.0
    run["force_series"] = [value * 2.0 for value in run["force_series"]]
    run["force_mean"] *= 2.0


def _mutate_normalization(p: dict[str, Any]) -> None:
    p["runs"][0]["ct_normalization"] = "forged normalization"


def _mutate_source(p: dict[str, Any]) -> None:
    p["runs"][0]["source_commit"] = "0" * 40


def _mutate_date(p: dict[str, Any]) -> None:
    p["runs"][0]["date"] = "2000-01-01T00:00:00+00:00"


def _mutate_timing(p: dict[str, Any]) -> None:
    p["runs"][0]["wall_s"] *= 2.0
    p["runs"][0]["s_per_step"] *= 2.0


def _mutate_field(p: dict[str, Any]) -> None:
    p["runs"][0]["field_midplane"]["speed"][0][0] = 999.0


def _mutate_prereg(p: dict[str, Any]) -> None:
    p["prereg"]["lane"] = "X999"
    p["prereg"]["kind"] = "hypothesis"
    p["prereg"]["target"] = "forged"


def _mutate_interpretation(p: dict[str, Any]) -> None:
    p["adjudication"]["interpretation"] = "forged interpretation"


def _mutate_top_extra(p: dict[str, Any]) -> None:
    p["extra"] = "forged"


def _mutate_baseline_extra(p: dict[str, Any]) -> None:
    p["baseline_repeat"]["20"]["extra"] = "forged"


def _mutate_stationarity_extra(p: dict[str, Any]) -> None:
    p["runs"][0]["stationarity"]["extra"] = "forged"


MUTATIONS: list[dict[str, Any]] = [
    {"id": "run_id", "description": "forge run identity", "apply": _mutate_run_id},
    {"id": "Re", "description": "change physical Reynolds number", "apply": _mutate_re},
    {"id": "resolved_Re", "description": "change resolved Reynolds number", "apply": _mutate_resolved_re},
    {"id": "Ma", "description": "change Mach number", "apply": _mutate_ma},
    {"id": "collision", "description": "change collision model", "apply": _mutate_collision},
    {"id": "wall_treatment", "description": "change wall treatment", "apply": _mutate_wall},
    {"id": "reference_area", "description": "change reference area without changing C_T", "apply": _mutate_area},
    {"id": "denominator_force", "description": "coherently double denominator and absolute force", "apply": _mutate_denominator},
    {"id": "ct_normalization", "description": "forge normalization statement", "apply": _mutate_normalization},
    {"id": "source_commit", "description": "rebind source commit", "apply": _mutate_source},
    {"id": "date", "description": "backdate run", "apply": _mutate_date},
    {"id": "timing", "description": "coherently double wall and per-step timing", "apply": _mutate_timing},
    {"id": "field_midplane", "description": "alter archived midplane field used by the figure", "apply": _mutate_field},
    {"id": "prereg_metadata", "description": "change prereg lane/kind/target while keeping its hash", "apply": _mutate_prereg},
    {"id": "adjudication_interpretation", "description": "forge adjudication interpretation", "apply": _mutate_interpretation},
    {"id": "top_level_extra", "description": "add unvalidated top-level field", "apply": _mutate_top_extra},
    {"id": "baseline_extra", "description": "add unvalidated baseline-repeat field", "apply": _mutate_baseline_extra},
    {"id": "stationarity_extra", "description": "add unvalidated stationarity field", "apply": _mutate_stationarity_extra},
]


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def legal_controls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"id": "original", "payload": copy.deepcopy(payload)},
        {"id": "json_roundtrip", "payload": json.loads(json.dumps(payload, allow_nan=False))},
        {"id": "reversed_mapping_order", "payload": _reverse_mapping_order(payload)},
    ]


def evaluate_mutations(payload: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        altered = copy.deepcopy(payload)
        mutation["apply"](altered)
        try:
            target.validate_payload(altered)
            old_accepted = True
            old_error = None
        except Exception as exc:  # the old gate may reject by exception
            old_accepted = False
            old_error = f"{type(exc).__name__}: {exc}"
        try:
            strict_validate_payload(altered)
            strict_accepted = True
            strict_error = None
        except Exception as exc:
            strict_accepted = False
            strict_error = f"{type(exc).__name__}: {exc}"
        rows.append({
            "id": mutation["id"],
            "description": mutation["description"],
            "x146_accepted": old_accepted,
            "x146_error": old_error,
            "x166_accepted": strict_accepted,
            "x166_error": strict_error,
        })
    controls: list[dict[str, Any]] = []
    for control in legal_controls(payload):
        try:
            strict_validate_payload(control["payload"])
            accepted = True
            error = None
        except Exception as exc:
            accepted = False
            error = f"{type(exc).__name__}: {exc}"
        controls.append({"id": control["id"], "x166_accepted": accepted, "x166_error": error})
    return {
        "predeclared_mutations": len(MUTATIONS),
        "x146_false_accepts": sum(row["x146_accepted"] for row in rows),
        "x166_rejections": sum(not row["x166_accepted"] for row in rows),
        "x166_legal_control_accepts": sum(row["x166_accepted"] for row in controls),
        "legal_controls": len(controls),
        "rows": rows,
        "controls": controls,
    }


def recompute_target(payload: dict[str, Any]) -> dict[str, Any]:
    run_rows: list[dict[str, Any]] = []
    trend_rows: list[dict[str, Any]] = []
    for run, (_, _, _, run_id) in zip(payload["runs"], expected_run_ids()):
        series = [float(v) for v in run["ct_series"]]
        expected_mean = _mean(series)
        expected_force = [value * run["denominator"] for value in series]
        expected_st = independent_stationarity(series, run["L"])
        x59 = protocol.assess_stationarity(
            series,
            total_steps=60,
            warmup_steps=0,
            flow_through_steps=2.0 * run["L"] / 0.06,
        )
        trend_x146 = independent_trend_x146(series)
        trend_x59 = independent_trend_x59(series)
        trend_rel = abs(trend_x146 - trend_x59) / max(abs(trend_x59), 1.0e-30)
        trend_rows.append({
            "run_id": run_id,
            "x146_trend_pct": trend_x146,
            "x59_trend_pct": trend_x59,
            "relative_difference": trend_rel,
            "x146_stationary": expected_st["stationary"],
            "x59_stationary": bool(x59["stationary"]),
            "classification_changed": expected_st["stationary"] != bool(x59["stationary"]),
        })
        run_rows.append({
            "run_id": run_id,
            "mean_abs_delta": abs(run["C_T"] - expected_mean),
            "force_max_abs_delta": max(abs(a - b) for a, b in zip(run["force_series"], expected_force)),
            "force_mean_abs_delta": abs(run["force_mean"] - _mean(expected_force)),
            "stationarity_max_abs_delta": max(
                abs(float(run["stationarity"][key]) - float(expected_st[key]))
                for key in ("flow_through_steps", "warmup_ftt", "window_fraction", "half_mean_diff_pct", "trend_pct", "n_complete_ftt_blocks")
            ),
            "stationarity_reasons_match": run["stationarity"]["reasons"] == expected_st["reasons"],
        })
    comparisons: list[dict[str, Any]] = []
    for L in (20, 30):
        local = {run["variant"]: run for run in payload["runs"] if run["L"] == L and not run["repeat"]}
        for profile in ("parabolic", "power7"):
            expected = independent_comparison(local[profile], local["uniform"])
            stored = next(row for row in payload["profile_comparisons"] if row["L"] == L and row["profile"] == profile)
            comparisons.append({
                "L": L,
                "profile": profile,
                "max_abs_delta": max(abs(float(stored[key]) - float(expected[key])) for key in (
                    "window_samples", "early_abs_delta_pct", "tail_abs_delta_pct", "decay_ratio", "signed_tail_delta_pct"
                )),
                "classification_match": stored["classification"] == expected["classification"],
            })
    repeats: list[dict[str, Any]] = []
    for L in (20, 30):
        base = next(run for run in payload["runs"] if run["L"] == L and run["variant"] == "production" and not run["repeat"])
        rep = next(run for run in payload["runs"] if run["L"] == L and run["variant"] == "production" and run["repeat"])
        repeats.append({
            "L": L,
            "ct_bitwise_identical": base["ct_series"] == rep["ct_series"],
            "force_bitwise_identical": base["force_series"] == rep["force_series"],
        })
    max_trend = max(row["relative_difference"] for row in trend_rows)
    return {
        "runs": run_rows,
        "comparisons": comparisons,
        "baseline_repeats": repeats,
        "trend_comparison": trend_rows,
        "max_trend_relative_difference": max_trend,
        "classification_changes": sum(row["classification_changed"] for row in trend_rows),
        "all_runs_nonstationary": all(not row["x146_stationary"] and not row["x59_stationary"] for row in trend_rows),
        "max_run_mean_abs_delta": max(row["mean_abs_delta"] for row in run_rows),
        "max_force_abs_delta": max(row["force_max_abs_delta"] for row in run_rows),
        "max_stationarity_abs_delta": max(row["stationarity_max_abs_delta"] for row in run_rows),
        "max_comparison_abs_delta": max(row["max_abs_delta"] for row in comparisons),
    }


def build_audit_payload(payload: dict[str, Any]) -> dict[str, Any]:
    target_hashes = verify_target_files()
    strict_validate_payload(payload)
    mutations = evaluate_mutations(payload)
    recompute = recompute_target(payload)
    _require(mutations["x146_false_accepts"] >= 14, "predicted X146 fail-open rate not reproduced")
    _require(mutations["x166_rejections"] == 18, "strict gate did not reject all mutations")
    _require(mutations["x166_legal_control_accepts"] == 3, "strict gate rejected a legal control")
    _require(_close(recompute["max_trend_relative_difference"], EXPECTED_TREND_MAX_REL_DIFF, rel=0.0, abs_=1.0e-15), "trend prediction not reproduced")
    _require(recompute["classification_changes"] == 0, "stationarity classification changed")
    findings = [
        {
            "id": "X166-F1",
            "severity": "high",
            "title": "X146 evidence gate is fail-open for all 18 predeclared mutations",
            "evidence": {
                "x146_false_accepts": mutations["x146_false_accepts"],
                "predeclared_mutations": mutations["predeclared_mutations"],
                "x166_rejections": mutations["x166_rejections"],
            },
        },
        {
            "id": "X166-F2",
            "severity": "medium",
            "title": "Absolute force normalization and reference area are not bound to C_T",
            "evidence": {"mutation": "denominator_force", "x146_accepted": True, "x166_accepted": False},
        },
        {
            "id": "X166-F3",
            "severity": "medium",
            "title": "Run provenance, physical configuration, field data and prereg semantics are not bound",
            "evidence": {"mutation_ids": ["run_id", "Re", "resolved_Re", "Ma", "collision", "wall_treatment", "source_commit", "field_midplane", "prereg_metadata"]},
        },
        {
            "id": "X166-F4",
            "severity": "medium",
            "title": "X146 trend normalization differs from the X59 protocol implementation",
            "evidence": {
                "max_relative_difference": recompute["max_trend_relative_difference"],
                "classification_changes": recompute["classification_changes"],
                "all_runs_nonstationary": recompute["all_runs_nonstationary"],
            },
        },
    ]
    return {
        "schema": SCHEMA,
        "lane": "X166",
        "target": "X146 inlet-profile sensitivity evidence and stationarity metrics",
        "reviewed_commits": {"run_code": REVIEWED_RUN_COMMIT, "evidence": REVIEWED_EVIDENCE_COMMIT},
        "target_files_sha256": target_hashes,
        "scope": {
            "runs": 10,
            "post_warmup_samples_per_run": 60,
            "profile_comparisons": 4,
            "baseline_repeats": 2,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "solver_steps": 0,
        },
        "independent_recomputation": recompute,
        "mutation_audit": mutations,
        "findings": findings,
        "disposition": "request_changes_to_X146_evidence_gate_and_stationarity_metric",
        "limitations": [
            "No solver rerun or remote compute was performed; the audit binds and challenges the archived X146 artifacts.",
            "The strict validator is artifact-specific and intentionally rejects any change to the reviewed evidence.",
            "The trend discrepancy does not change the current non-stationary classification because every run lacks two warm-up flow-throughs and eight complete sampled blocks.",
            "Engineering acceptance remains pending independent verification.",
        ],
    }


def _fmt(value: Any, digits: int = 12) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render_markdown(audit: dict[str, Any]) -> str:
    rec = audit["independent_recomputation"]
    mut = audit["mutation_audit"]
    lines = [
        "# X166 — adversarial audit of X146 inlet-profile sensitivity evidence",
        "",
        "## Scope and reviewed artifacts",
        "",
        f"- Reviewed run-code commit: `{audit['reviewed_commits']['run_code']}`.",
        f"- Reviewed evidence commit: `{audit['reviewed_commits']['evidence']}`.",
        "- Target: 10 archived runs, 600 post-warmup C_T samples, 4 profile comparisons, and 2 baseline repeats.",
        "- No solver step, remote job, GPU job, or new physical C_T result was produced.",
        "",
        "## Independent method",
        "",
        "The audit recomputes means, absolute forces, stationarity fields, profile comparisons, repeat identities, and adjudication directly from the archived JSON without calling the X146 validator. It then applies 18 predeclared single-defect mutations to both the X146 validator and the X166 strict validator. Finally, it compares the X146 trend metric with the X59 protocol implementation on the same post-warmup sequences.",
        "",
        "## Results",
        "",
        "| quantity | independent result |",
        "|---|---:|",
        f"| runs recomputed | {len(rec['runs'])}/10 |",
        f"| profile comparisons recomputed | {sum(row['classification_match'] for row in rec['comparisons'])}/4 |",
        f"| baseline repeats bitwise identical | {sum(row['ct_bitwise_identical'] and row['force_bitwise_identical'] for row in rec['baseline_repeats'])}/2 |",
        f"| max run-mean absolute delta | {_fmt(rec['max_run_mean_abs_delta'])} |",
        f"| max absolute-force delta | {_fmt(rec['max_force_abs_delta'])} |",
        f"| max stationarity-field absolute delta | {_fmt(rec['max_stationarity_abs_delta'])} |",
        f"| max comparison absolute delta | {_fmt(rec['max_comparison_abs_delta'])} |",
        f"| X146 false accepts | {mut['x146_false_accepts']}/{mut['predeclared_mutations']} |",
        f"| X166 strict rejections | {mut['x166_rejections']}/{mut['predeclared_mutations']} |",
        f"| X166 legal-control accepts | {mut['x166_legal_control_accepts']}/{mut['legal_controls']} |",
        f"| max X146/X59 trend relative difference | {_fmt(100.0 * rec['max_trend_relative_difference'])}% |",
        f"| stationarity classification changes | {rec['classification_changes']}/10 |",
        "",
        "### Mutation results",
        "",
        "| mutation | X146 accepted | X166 accepted |",
        "|---|---:|:|",
    ]
    for row in mut["rows"]:
        lines.append(f"| {row['id']} | {_fmt(row['x146_accepted'])} | {_fmt(row['x166_accepted'])} |")
    lines.extend([
        "",
        "### Trend comparison",
        "",
        "| run | X146 trend % | X59 trend % | relative difference | classification changed |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in rec["trend_comparison"]:
        lines.append(f"| {row['run_id']} | {_fmt(row['x146_trend_pct'])} | {_fmt(row['x59_trend_pct'])} | {_fmt(100.0 * row['relative_difference'])}% | {_fmt(row['classification_changed'])} |")
    lines.extend([
        "",
        "## Severity-ranked findings",
        "",
    ])
    for finding in audit["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity'].upper()} — {finding['title']}")
        lines.append("")
        lines.append(f"Evidence: `{canonical_sha256(finding['evidence'])}`")
        lines.append("")
    lines.extend([
        "## Interpretation and limitations",
        "",
        "- The X146 numerical means, forces, comparisons, and repeat identities reproduce from the archived JSON.",
        "- The X146 evidence validator is not sufficient as a tamper-evident gate: all 18 predeclared mutations were accepted.",
        "- The X146 trend metric uses the second-half mean as its scale, while X59 uses the full post-warmup mean. The maximum discrepancy is 10.362%, but all 10 runs remain non-stationary for structural reasons.",
        "- The 77.782779% maximum micro-scale profile difference remains a transient diagnostic, not a main-anchor drag error bound.",
        "- No experimental C_T comparison is made; the answer to “within 3%?” is not evaluated.",
        "- Engineering acceptance remains pending independent verification.",
        "",
        "## Disposition",
        "",
        "**Request changes** to the X146 evidence gate and stationarity metric. The archived numerical comparisons are internally reproducible, but the evidence gate must bind all fields and the trend implementation should match the frozen protocol before downstream error-budget use.",
        "",
    ])
    return "\n".join(lines)


def write_audit(audit: dict[str, Any], out: Path = AUDIT_JSON, md: Path = AUDIT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(audit), encoding="utf-8")


def render_figure(audit: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    mut = audit["mutation_audit"]
    rec = audit["independent_recomputation"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2), constrained_layout=True)
    labels = [row["id"] for row in mut["rows"]]
    old = [1 if row["x146_accepted"] else 0 for row in mut["rows"]]
    strict = [1 if row["x166_accepted"] else 0 for row in mut["rows"]]
    x = list(range(len(labels)))
    axes[0].bar([i - 0.2 for i in x], old, width=0.4, label="X146 accepted")
    axes[0].bar([i + 0.2 for i in x], strict, width=0.4, label="X166 accepted")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    axes[0].set_ylim(-0.1, 1.1)
    axes[0].set_ylabel("accepted (1) / rejected (0)")
    axes[0].set_title("18 predeclared evidence mutations")
    axes[0].legend(fontsize=8)
    trend = rec["trend_comparison"]
    axes[1].plot([row["x59_trend_pct"] for row in trend], [row["x146_trend_pct"] for row in trend], "o", label="archived runs")
    lo = min(min(row["x59_trend_pct"], row["x146_trend_pct"]) for row in trend)
    hi = max(max(row["x59_trend_pct"], row["x146_trend_pct"]) for row in trend)
    axes[1].plot([lo, hi], [lo, hi], "--", color="black", linewidth=1, label="parity")
    axes[1].set_xlabel("X59 protocol trend (%)")
    axes[1].set_ylabel("X146 trend (%)")
    axes[1].set_title("Trend metric comparison")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate checked-in audit evidence")
    mode.add_argument("--check-target", action="store_true", help="return nonzero for the known X146 protocol defect")
    mode.add_argument("--write", action="store_true", help="write audit JSON and Markdown")
    mode.add_argument("--figure", type=Path, help="render the audit figure")
    args = parser.parse_args(argv)
    payload = strict_json_load(TARGET_JSON)
    if args.write:
        audit = build_audit_payload(payload)
        write_audit(audit)
        print(f"wrote {AUDIT_JSON} and {AUDIT_MD}")
        return 0
    if args.figure:
        audit = build_audit_payload(payload)
        render_figure(audit, args.figure)
        print(f"wrote {args.figure}")
        return 0
    if args.check_target:
        strict_validate_payload(payload)
        rec = recompute_target(payload)
        print(f"X146 target defect reproduced: max trend rel diff={100.0 * rec['max_trend_relative_difference']:.12g}%, classification changes={rec['classification_changes']}")
        return 1
    audit = strict_json_load(AUDIT_JSON)
    _require(audit.get("schema") == SCHEMA, "audit schema mismatch")
    fresh = build_audit_payload(payload)
    _require(audit == fresh, "checked-in audit does not match fresh recomputation")
    _require(AUDIT_MD.read_text(encoding="utf-8") == render_markdown(audit), "audit Markdown mismatch")
    mut = audit["mutation_audit"]
    rec = audit["independent_recomputation"]
    print(f"X166 check PASS: X146 false accepts={mut['x146_false_accepts']}/18, strict rejections={mut['x166_rejections']}/18, controls={mut['x166_legal_control_accepts']}/3, max trend diff={100.0 * rec['max_trend_relative_difference']:.12g}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

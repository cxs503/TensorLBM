"""X169 — independent adversarial audit of X155 epsilon C_T normalization.

The audit reruns the five X155 micro-arms through the production solver, retains
raw force histories, and recomputes the frozen analytic-area coefficient as
``C_T = fx / (0.5 * rho0 * u_in**2 * (S/L**2) * L**2)``.  It also executes a
predeclared mutation campaign against the X155 check and a strict canonical
evidence gate.

Modes:
  --run       rerun the five micro-arms and write JSON/Markdown evidence
  --check     validate the committed audit evidence without solver execution
  --gate      validate the original X155 bundle (expected exit code 1)
  --selftest  execute the mutation campaign and print its summary
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import numbers
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402
from tools.suboff_accuracy.x01_geometry_fidelity import analytic_quantities  # noqa: E402

SCHEMA = "suboff-accuracy-x169-x155-normalization-audit/v1"
TARGET_SCHEMA = "suboff-acc/x155-epsilon-ct-sensitivity/v1"
AREA_RATIO = 0.315764851302
L = 20.0
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0
STEPS = 100
WARM = 20
LOG_EVERY = 10
EPS_VALUES = [0.3, 0.5, 0.7, 1.0]
EXPECTED_TAGS = [f"x155-eps{eps}" for eps in EPS_VALUES] + ["x155-eps0.5-repeat"]
TARGET_COMMIT = "fc767a850"
TARGET_TOOL = _REPO / "tools/suboff_accuracy/x155_epsilon_ct_sensitivity.py"
TARGET_JSON = _REPO / "docs/suboff_accuracy/X155_epsilon_ct_sensitivity.json"
PRODUCTION = _REPO / "src/tensorlbm/suboff_fast_cpu.py"
PREREG = _REPO / "docs/suboff_accuracy/X169_prereg.json"
OUT = _REPO / "docs/suboff_accuracy/X169_x155_normalization_audit.json"
MARKDOWN = _REPO / "docs/suboff_accuracy/X169_x155_normalization_audit.md"
REL_TOL = 1.0e-12
FORCE_REL_TOL = 1.0e-6

MUTATION_NAMES = [
    "M01_schema_changed",
    "M02_config_speed_changed",
    "M03_geometry_gate_failed",
    "M04_stationary_label_flipped",
    "M05_payload_hash_changed",
    "M06_fx_without_ct_update",
    "M07_ct_scaled_one_percent",
    "M08_duplicate_schema_key",
    "M09_nonfinite_unchecked_field",
    "M10_analysis_reason_changed",
    "M11_falsified_flag_flipped",
    "M12_source_hash_changed",
]


def _load_target() -> Any:
    spec = importlib.util.spec_from_file_location("_x169_x155_target", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load X155 target tool")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )


def loads_json_strict(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_finite(value: Any, name: str) -> float:
    result = _finite_real(value, name, positive=True)
    return result


def _close(actual: Any, expected: float, *, rel: float = REL_TOL, abs_: float = 1.0e-15) -> bool:
    try:
        value = _finite_real(actual, "value")
    except (TypeError, ValueError):
        return False
    return math.isclose(value, expected, rel_tol=rel, abs_tol=abs_)


def dynamic_pressure(u_in: Any = U_IN, rho0: Any = RHO0, length: Any = L) -> float:
    speed = _positive_finite(u_in, "u_in")
    density = _positive_finite(rho0, "rho0")
    size = _positive_finite(length, "L")
    return _positive_finite(0.5 * density * speed * speed * size * size, "qL2")


def canonical_ct(fx: Any, *, u_in: Any = U_IN, rho0: Any = RHO0, length: Any = L) -> float:
    force = _finite_real(fx, "fx")
    denominator = dynamic_pressure(u_in, rho0, length) * AREA_RATIO
    return _finite_real(force / denominator, "C_T")


def target_ratio(*, u_in: Any = U_IN, rho0: Any = RHO0, length: Any = L) -> float:
    return dynamic_pressure(u_in, rho0, length)


def reference_analyze(arms: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [arm for arm in arms if not arm.get("error") and arm.get("finite") is True]
    by_eps = {float(arm["eps"]): float(arm["C_T"]) for arm in valid}
    eps_sorted = sorted(by_eps)
    ct_sorted = [by_eps[eps] for eps in eps_sorted]
    monotonic = all(ct_sorted[i] <= ct_sorted[i + 1] for i in range(len(ct_sorted) - 1))
    rel_1p0_vs_0p3 = (by_eps[1.0] - by_eps[0.3]) / by_eps[0.3] * 100.0
    rel_0p7_vs_0p5 = (by_eps[0.7] - by_eps[0.5]) / by_eps[0.5] * 100.0
    xs = np.log(eps_sorted)
    ys = np.log(ct_sorted)
    p_fit = float(np.polyfit(xs, ys, 1)[0])
    supported = bool(monotonic and rel_1p0_vs_0p3 > 5.0)
    falsified = bool(rel_1p0_vs_0p3 < 1.0)
    reason = (
        "C_T(eps) monotonic non-decreasing and |C_T(1.0)-C_T(0.3)|/C_T(0.3) > 5% "
        "-> widening eps fattens the effective hull and raises the total force (X137 supported)"
        if supported
        else "C_T(eps) sensitivity < 1% at micro scale -> X137 not supported at this resolution"
        if falsified
        else "inconclusive"
    )
    return {
        "eps_ladder": eps_sorted,
        "ct_ladder": ct_sorted,
        "monotonic_non_decreasing": monotonic,
        "rel_change_1p0_vs_0p3_pct": rel_1p0_vs_0p3,
        "rel_change_0p7_vs_0p5_pct": rel_0p7_vs_0p5,
        "scaling_exponent_p": p_fit,
        "verdict": {"x137_supported": supported, "x137_falsified": falsified, "reason": reason},
    }


def source_hashes() -> dict[str, str]:
    return {
        "target_tool": _sha256_file(TARGET_TOOL),
        "target_json": _sha256_file(TARGET_JSON),
        "production": _sha256_file(PRODUCTION),
        "audit_prereg": _sha256_file(PREREG),
    }


def geometry_audit() -> dict[str, Any]:
    r_over_l = 1.0 / (2.0 * 8.57)
    quantities = analytic_quantities(L, r_over_l)
    diameter = 2.0 * r_over_l * L
    volume = float(quantities["volume_gauss"])
    radius = diameter / 2.0
    prismatic = volume / (math.pi * radius * radius * L)
    block_bt = volume / (L * diameter * diameter)
    area_ratio = float(quantities["area_gauss"]) / (L * L)
    return {
        "L": L,
        "B": diameter,
        "T": diameter,
        "D": diameter,
        "L_over_D": L / diameter,
        "B_over_L": diameter / L,
        "T_over_L": diameter / L,
        "prismatic_coefficient": prismatic,
        "prismatic_nominal": 0.8,
        "prismatic_rel_error_vs_nominal": abs(prismatic / 0.8 - 1.0),
        "block_coefficient_BT": block_bt,
        "analytic_area_ratio": area_ratio,
        "area_ratio_used": AREA_RATIO,
        "area_ratio_rel_error": abs(area_ratio / AREA_RATIO - 1.0),
        "reference_quantity_note": (
            "X01 compares the nominal 0.8 to the axisymmetric prismatic coefficient; "
            "the rectangular B*T block coefficient is reported separately."
        ),
        "gate": (
            "pass"
            if abs(prismatic / 0.8 - 1.0) <= 0.02 and abs(area_ratio / AREA_RATIO - 1.0) <= 1.0e-9
            else "fail"
        ),
    }


def _parse_force_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError("force row must contain step fx fy fz")
        rows.append({
            "step": int(parts[0]),
            "fx": float(parts[1]),
            "fy": float(parts[2]),
            "fz": float(parts[3]),
        })
    return rows


def _tail_mean(history: list[dict[str, Any]]) -> tuple[float, int]:
    if not history:
        raise ValueError("empty force history")
    count = max(1, len(history) // 10)
    return float(np.mean([row["fx"] for row in history[-count:]])), count


def _array_sha256(array: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run_micro_arm(eps: float, *, repeat: bool = False) -> dict[str, Any]:
    tag = "x155-eps0.5-repeat" if repeat else f"x155-eps{eps}"
    with tempfile.TemporaryDirectory(prefix="x169_force_") as tmp:
        force_path = Path(tmp) / "force.txt"
        cfg = SuboffFastConfig(
            L=L,
            P=1,
            steps=STEPS,
            warm=WARM,
            log_every=LOG_EVERY,
            u_in=U_IN,
            eps=eps,
            re=RE,
            rho0=RHO0,
            tag=tag,
            fx_file=str(force_path),
            dump_final=str(Path(tmp) / "final"),
            dump_w=str(Path(tmp) / "weight"),
            max_wall=120.0,
        )
        started = time.perf_counter()
        result = run_suboff_fast(cfg)
        wall_s = time.perf_counter() - started
        if result.get("error"):
            return {"tag": tag, "eps": eps, "error": result["error"], "finite": False}
        history = _parse_force_file(force_path)
        fx_tail, n_tail = _tail_mean(history)
        final = result["final"]
        weight = result["w"]
        midplane_speed = None
        if not repeat:
            import torch
            from tensorlbm.d3q19 import macroscopic3d

            _rho, ux, uy, uz = macroscopic3d(torch.from_numpy(final))
            speed = torch.sqrt(ux * ux + uy * uy + uz * uz).numpy()
            midplane_speed = speed[speed.shape[0] // 2].tolist()
        ftt = L / U_IN
        return {
            "tag": tag,
            "eps": eps,
            "L": L,
            "Re": RE,
            "u_in": U_IN,
            "rho0": RHO0,
            "steps": STEPS,
            "warm": WARM,
            "log_every": LOG_EVERY,
            "grid": result["grid"],
            "n_cells": result["n_cells"],
            "bbox_cells": result["bbox_cells"],
            "r_over_l": result["r_over_l"],
            "tau": result["tau"],
            "finite": bool(result["finite"]),
            "fx_mean_tail": fx_tail,
            "fx_last": history[-1]["fx"],
            "n_tail_samples": n_tail,
            "force_history": history,
            "force_history_precision": "7 significant decimal digits",
            "canonical_C_T": canonical_ct(fx_tail),
            "target_formula_C_T": fx_tail / AREA_RATIO,
            "target_over_canonical": (fx_tail / AREA_RATIO) / canonical_ct(fx_tail),
            "ftt_steps": ftt,
            "warmup_ftt": WARM / ftt,
            "sampling_ftt": (STEPS - WARM) / ftt,
            "stationary": "not_stationary",
            "stationarity_reasons": [
                "warmup_lt_2_ftt",
                "sampling_lt_5_ftt",
                "fewer_than_8_complete_ftt_blocks",
            ],
            "final_field_sha256": _array_sha256(final),
            "weight_field_sha256": _array_sha256(weight),
            "midplane_speed": midplane_speed,
            "ms_per_step": result["ms_per_step"],
            "wall_s": round(wall_s, 3),
        }


def _target_check(path: Path, target: Any) -> tuple[bool, str]:
    old = target.OUT
    target.OUT = path
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            rc = target.check()
    except Exception as exc:  # a crash is a rejection, never a pass
        return False, f"{type(exc).__name__}:{exc}"
    finally:
        target.OUT = old
    return rc == 0, buffer.getvalue().strip()


def _canonical_control(target_bundle: dict[str, Any], reruns: list[dict[str, Any]]) -> dict[str, Any]:
    control = copy.deepcopy(target_bundle)
    control["ct_normalization"] = (
        "C_T = fx / (0.5 * rho0 * u_in^2 * (S/L^2) * L^2); analytic wetted-area ratio"
    )
    control["source_hashes"] = source_hashes()
    by_tag = {run["tag"]: run for run in reruns}
    for arm in control["arms"]:
        arm["C_T"] = canonical_ct(arm["fx_mean_tail"])
        run = by_tag[arm["tag"]]
        arm["raw_force_history"] = run["force_history"]
        arm["n_tail_samples"] = run["n_tail_samples"]
        arm["force_history_sha256"] = _canonical_sha256(run["force_history"])
    analysis = reference_analyze(control["arms"])
    base = next(arm for arm in control["arms"] if arm["tag"] == "x155-eps0.5")
    repeat = next(arm for arm in control["arms"] if arm["tag"] == "x155-eps0.5-repeat")
    analysis["repeat_bitwise_identical"] = (
        base["fx_mean_tail"] == repeat["fx_mean_tail"] and base["C_T"] == repeat["C_T"]
    )
    control["analysis"] = analysis
    control["payload_sha256"] = _canonical_sha256(
        {key: value for key, value in control.items() if key != "payload_sha256"}
    )
    return control


def _mutation_payload(name: str, control: dict[str, Any]) -> tuple[str, bool]:
    payload = copy.deepcopy(control)
    if name == "M01_schema_changed":
        payload["schema"] = "wrong-schema"
    elif name == "M02_config_speed_changed":
        payload["config"]["u_in"] = 0.07
    elif name == "M03_geometry_gate_failed":
        payload["geometry_gate"]["gate"] = "fail"
    elif name == "M04_stationary_label_flipped":
        payload["arms"][0]["stationary"] = "stationary"
    elif name == "M05_payload_hash_changed":
        payload["payload_sha256"] = "0" * 64
    elif name == "M06_fx_without_ct_update":
        payload["arms"][0]["fx_mean_tail"] *= 1.01
    elif name == "M07_ct_scaled_one_percent":
        for arm in payload["arms"]:
            arm["C_T"] *= 1.01
    elif name == "M08_duplicate_schema_key":
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        needle = f'\"schema\": "{TARGET_SCHEMA}"'
        replacement = f'\"schema\": \"wrong-schema\",\n  \"schema\": "{TARGET_SCHEMA}"'
        if needle not in text:
            raise ValueError("schema token not found for duplicate-key mutation")
        return text.replace(needle, replacement, 1), True
    elif name == "M09_nonfinite_unchecked_field":
        payload["arms"][0]["wall_s"] = float("nan")
        return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), False
    elif name == "M10_analysis_reason_changed":
        payload["analysis"]["verdict"]["reason"] = "tampered reason"
    elif name == "M11_falsified_flag_flipped":
        payload["analysis"]["verdict"]["x137_falsified"] = True
    elif name == "M12_source_hash_changed":
        payload["source_hashes"]["target_tool"] = "0" * 64
    else:
        raise ValueError(f"unknown mutation: {name}")
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), False


def strict_validate_bundle(bundle: Any, expected_sources: dict[str, str]) -> list[str]:
    errors: list[str] = []
    try:
        loads_json_strict(json.dumps(bundle, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        errors.append(f"strict_json:{type(exc).__name__}:{exc}")
        return errors
    if not isinstance(bundle, dict):
        return ["bundle_not_object"]
    if bundle.get("schema") != TARGET_SCHEMA:
        errors.append("schema_mismatch")
    config = bundle.get("config")
    if not isinstance(config, dict):
        errors.append("config_not_object")
    else:
        expected_config = {"L": L, "Re": RE, "u_in": U_IN, "steps": STEPS, "warm": WARM, "eps_values": EPS_VALUES}
        for key, expected in expected_config.items():
            if config.get(key) != expected:
                errors.append(f"config_mismatch:{key}")
    geometry = bundle.get("geometry_gate")
    if not isinstance(geometry, dict) or geometry.get("gate") != "pass":
        errors.append("geometry_gate_not_pass")
    sources = bundle.get("source_hashes")
    if not isinstance(sources, dict):
        errors.append("source_hashes_missing")
    else:
        for key, expected in expected_sources.items():
            if sources.get(key) != expected:
                errors.append(f"source_hash_mismatch:{key}")
    arms = bundle.get("arms")
    if not isinstance(arms, list) or len(arms) != 5:
        errors.append("arm_count_mismatch")
        return errors
    if [arm.get("tag") for arm in arms if isinstance(arm, dict)] != EXPECTED_TAGS:
        errors.append("arm_tags_mismatch")
    for index, arm in enumerate(arms):
        if not isinstance(arm, dict):
            errors.append(f"arm_{index}_not_object")
            continue
        tag = arm.get("tag", index)
        if arm.get("finite") is not True:
            errors.append(f"arm_{tag}_not_finite")
        if arm.get("stationary") != "not_stationary":
            errors.append(f"arm_{tag}_stationarity_label")
        try:
            fx = _finite_real(arm.get("fx_mean_tail"), f"arm_{tag}_fx")
            ct = _finite_real(arm.get("C_T"), f"arm_{tag}_C_T")
            expected_ct = canonical_ct(fx)
            if not math.isclose(ct, expected_ct, rel_tol=REL_TOL, abs_tol=1.0e-15):
                errors.append(f"arm_{tag}_C_T_normalization_mismatch")
        except (TypeError, ValueError) as exc:
            errors.append(f"arm_{tag}_numeric:{type(exc).__name__}:{exc}")
        history = arm.get("raw_force_history")
        if not isinstance(history, list) or len(history) != 11:
            errors.append(f"arm_{tag}_raw_history_missing_or_wrong_length")
        else:
            try:
                parsed = [
                    {
                        "step": int(row["step"]),
                        "fx": _finite_real(row["fx"], "history_fx"),
                        "fy": _finite_real(row["fy"], "history_fy"),
                        "fz": _finite_real(row["fz"], "history_fz"),
                    }
                    for row in history
                ]
                if [row["step"] for row in parsed] != [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
                    errors.append(f"arm_{tag}_history_steps")
                tail, count = _tail_mean(parsed)
                if count != 1 or arm.get("n_tail_samples") != 1:
                    errors.append(f"arm_{tag}_tail_sample_count")
                if not _close(arm.get("fx_mean_tail"), tail, rel=FORCE_REL_TOL):
                    errors.append(f"arm_{tag}_fx_history_mismatch")
                digest = arm.get("force_history_sha256")
                if digest != _canonical_sha256(history):
                    errors.append(f"arm_{tag}_history_hash_mismatch")
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"arm_{tag}_history_invalid:{type(exc).__name__}:{exc}")
    analysis = bundle.get("analysis")
    if not isinstance(analysis, dict):
        errors.append("analysis_not_object")
    else:
        try:
            reference = reference_analyze(arms)
            for key in (
                "monotonic_non_decreasing",
                "rel_change_1p0_vs_0p3_pct",
                "rel_change_0p7_vs_0p5_pct",
                "scaling_exponent_p",
            ):
                if analysis.get(key) != reference[key]:
                    errors.append(f"analysis_mismatch:{key}")
            if analysis.get("verdict") != reference["verdict"]:
                errors.append("analysis_verdict_mismatch")
            base = next(arm for arm in arms if arm.get("tag") == "x155-eps0.5")
            repeat = next(arm for arm in arms if arm.get("tag") == "x155-eps0.5-repeat")
            expected_repeat = base.get("fx_mean_tail") == repeat.get("fx_mean_tail") and base.get("C_T") == repeat.get("C_T")
            if analysis.get("repeat_bitwise_identical") is not expected_repeat:
                errors.append("analysis_repeat_mismatch")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"analysis_invalid:{type(exc).__name__}:{exc}")
    expected_hash = _canonical_sha256({key: value for key, value in bundle.items() if key != "payload_sha256"})
    if bundle.get("payload_sha256") != expected_hash:
        errors.append("payload_hash_mismatch")
    return errors


def run_mutation_campaign(target_bundle: dict[str, Any], reruns: list[dict[str, Any]]) -> dict[str, Any]:
    target = _load_target()
    control = _canonical_control(target_bundle, reruns)
    expected_sources = source_hashes()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x169_mutations_") as tmp:
        for name in MUTATION_NAMES:
            text, raw = _mutation_payload(name, control)
            path = Path(tmp) / f"{name}.json"
            path.write_text(text, encoding="utf-8")
            accepted, output = _target_check(path, target)
            try:
                parsed = loads_json_strict(text)
                strict_errors = strict_validate_bundle(parsed, expected_sources)
            except (TypeError, ValueError) as exc:
                strict_errors = [f"strict_json:{type(exc).__name__}:{exc}"]
            rows.append({
                "name": name,
                "target_accepted": accepted,
                "target_output": output,
                "strict_rejected": bool(strict_errors),
                "strict_errors": strict_errors,
                "raw_text_mutation": raw,
            })
    control_errors = strict_validate_bundle(control, expected_sources)
    return {
        "mutations": rows,
        "canonical_control": control,
        "canonical_control_errors": control_errors,
        "canonical_control_accepted": not control_errors,
        "summary": {
            "n_mutations": len(rows),
            "n_target_false_accepts": sum(row["target_accepted"] for row in rows),
            "n_strict_rejections": sum(row["strict_rejected"] for row in rows),
            "n_canonical_controls_accepted": int(not control_errors),
        },
    }


def build_audit() -> dict[str, Any]:
    target_bundle = load_json_strict(TARGET_JSON)
    reruns = [run_micro_arm(eps) for eps in EPS_VALUES]
    reruns.append(run_micro_arm(0.5, repeat=True))
    campaign = run_mutation_campaign(target_bundle, reruns)
    target_arms = {arm["tag"]: arm for arm in target_bundle["arms"]}
    comparisons = []
    for run in reruns:
        target_arm = target_arms[run["tag"]]
        fx_rel = abs(run["fx_mean_tail"] / target_arm["fx_mean_tail"] - 1.0)
        canonical = canonical_ct(target_arm["fx_mean_tail"])
        comparisons.append({
            "tag": run["tag"],
            "eps": run["eps"],
            "archived_fx": target_arm["fx_mean_tail"],
            "rerun_fx": run["fx_mean_tail"],
            "fx_relative_difference": fx_rel,
            "archived_X155_C_T": target_arm["C_T"],
            "canonical_C_T": canonical,
            "X155_over_canonical": target_arm["C_T"] / canonical,
            "canonical_relative_bias_pct": (target_arm["C_T"] / canonical - 1.0) * 100.0,
            "stationary": "not_stationary",
        })
    target_analysis = target_bundle["analysis"]
    canonical_arms = copy.deepcopy(target_bundle["arms"])
    for arm in canonical_arms:
        arm["C_T"] = canonical_ct(arm["fx_mean_tail"])
    canonical_analysis = reference_analyze(canonical_arms)
    metric_deltas = {
        "rel_change_1p0_vs_0p3_pct": abs(
            target_analysis["rel_change_1p0_vs_0p3_pct"] - canonical_analysis["rel_change_1p0_vs_0p3_pct"]
        ),
        "rel_change_0p7_vs_0p5_pct": abs(
            target_analysis["rel_change_0p7_vs_0p5_pct"] - canonical_analysis["rel_change_0p7_vs_0p5_pct"]
        ),
        "scaling_exponent_p": abs(target_analysis["scaling_exponent_p"] - canonical_analysis["scaling_exponent_p"]),
    }
    original_errors = strict_validate_bundle(target_bundle, source_hashes())
    max_fx_rel = max(row["fx_relative_difference"] for row in comparisons)
    ratios = [row["X155_over_canonical"] for row in comparisons]
    payload = {
        "schema": SCHEMA,
        "target": {
            "lane": "X155",
            "commit": TARGET_COMMIT,
            "tool": "tools/suboff_accuracy/x155_epsilon_ct_sensitivity.py",
            "evidence": "docs/suboff_accuracy/X155_epsilon_ct_sensitivity.json",
            "source_hashes": source_hashes(),
        },
        "scope": {
            "solver_steps": len(reruns) * STEPS,
            "local_micro_runs": len(reruns),
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
        },
        "geometry": geometry_audit(),
        "normalization": {
            "formula": "C_T = fx / (0.5 * rho0 * u_in^2 * (S/L^2) * L^2)",
            "area_ratio": AREA_RATIO,
            "dynamic_pressure": 0.5 * RHO0 * U_IN * U_IN,
            "qL2": dynamic_pressure(),
            "expected_X155_over_canonical": target_ratio(),
            "observed_min": min(ratios),
            "observed_max": max(ratios),
            "canonical_relative_bias_pct": (target_ratio() - 1.0) * 100.0,
        },
        "reruns": reruns,
        "comparisons": comparisons,
        "scale_invariance": {
            "target_analysis": target_analysis,
            "canonical_analysis": canonical_analysis,
            "absolute_metric_differences": metric_deltas,
            "relative_conclusion_unchanged": all(value <= FORCE_REL_TOL for value in metric_deltas.values()),
        },
        "mutation_campaign": {
            "summary": campaign["summary"],
            "mutations": campaign["mutations"],
            "canonical_control_accepted": campaign["canonical_control_accepted"],
            "canonical_control_errors": campaign["canonical_control_errors"],
        },
        "target_gate": {
            "original_bundle_strict_errors": original_errors,
            "original_bundle_accepted": not original_errors,
        },
        "summary": {
            "n_arms": len(reruns),
            "n_finite": sum(run["finite"] for run in reruns),
            "n_not_stationary": sum(run["stationary"] == "not_stationary" for run in reruns),
            "max_fx_relative_difference": max_fx_rel,
            "X155_over_canonical_min": min(ratios),
            "X155_over_canonical_max": max(ratios),
            "canonical_relative_bias_pct": (target_ratio() - 1.0) * 100.0,
            "n_tail_samples_per_arm": sorted({run["n_tail_samples"] for run in reruns}),
            "n_mutations": campaign["summary"]["n_mutations"],
            "n_target_false_accepts": campaign["summary"]["n_target_false_accepts"],
            "n_strict_rejections": campaign["summary"]["n_strict_rejections"],
            "n_canonical_controls_accepted": campaign["summary"]["n_canonical_controls_accepted"],
            "relative_conclusion_unchanged": all(value <= FORCE_REL_TOL for value in metric_deltas.values()),
        },
        "findings": [
            {
                "id": "X169-F1",
                "severity": "high",
                "title": "Absolute C_T omits dynamic pressure and lattice length squared",
                "evidence": "X155 C_T / canonical C_T = 0.72 for all five arms; absolute bias is -28%.",
            },
            {
                "id": "X169-F2",
                "severity": "medium",
                "title": "X155 check is fail-open for configuration, stationarity, hashing, and formula mutations",
                "evidence": f"{campaign['summary']['n_target_false_accepts']}/{campaign['summary']['n_mutations']} predeclared mutations accepted by X155; strict gate rejects {campaign['summary']['n_strict_rejections']}/{campaign['summary']['n_mutations']}.",
            },
            {
                "id": "X169-F3",
                "severity": "medium",
                "title": "The reported tail mean is one sample and every arm is transient",
                "evidence": "Each 11-point logged history contributes one tail sample; warmup=0.06 FTT and sampling=0.24 FTT.",
            },
            {
                "id": "X169-F4",
                "severity": "low",
                "title": "The target evidence does not bind raw histories or source identities",
                "evidence": "The original X155 JSON has summary forces only and no source hashes; X169 retains raw histories and SHA256 bindings.",
            },
        ],
        "overstated_claims": [
            "X155 absolute C_T values are not reference-qualified because the normalization is incomplete.",
            "The epsilon ladder supports only a scale-invariant transient force sensitivity; it does not establish a steady effective-hull displacement law.",
        ],
        "checks_not_run": [
            "remote computation",
            "main-anchor experimental comparison",
            "grid refinement",
            "long-run stationarity",
            "different-model verification",
        ],
        "independence_limitations": [
            "Same executor and same production solver; independence is in execution, raw-force retention, and arithmetic.",
            "Force files retain seven significant decimal digits, so reproduction tolerance is 1e-6 relative.",
            "No independent solver or experimental reference at Re=1000 is used.",
        ],
        "disposition": "request_changes_to_X155_absolute_CT_and_evidence_gate",
    }
    payload["audit_sha256"] = _canonical_sha256(payload)
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    norm = payload["normalization"]
    lines = [
        "# X169 — Independent adversarial audit of X155 epsilon C_T normalization",
        "",
        f"- Disposition: **REQUEST_CHANGES** to X155 absolute C_T and evidence gate. Status **待独立复核**.",
        f"- Target: X155 commit `{TARGET_COMMIT}`; five production micro-arms independently rerun.",
        "- Scenario: SUBOFF bare-hull soft-geometry epsilon sensitivity; no main-anchor accuracy claim.",
        "",
        "## 1. Case and acceptance contract",
        "",
        "The frozen X155 case is L=20, Re=1000, u_in=0.06, rho0=1, 100 steps, 20 warmup steps, and eps=0.3/0.5/0.7/1.0 plus one eps=0.5 repeat. The analytic wetted-area ratio is S/L^2=0.315764851302. The canonical coefficient is `C_T = fx / (0.5*rho0*u_in^2*(S/L^2)*L^2)`.",
        "",
        "Acceptance requires raw-force reproduction within 1e-6 relative, exact normalization-scale identification, scale-invariant epsilon metrics, rejection of all 12 predeclared mutations by the strict gate, and explicit non-stationary status for every arm.",
        "",
        "## 2. Method",
        "",
        "The audit calls the production solver directly, writes per-step force files, hashes final/weight fields, independently recomputes C_T, and runs the X155 check against 12 single-defect evidence mutations. The strict gate binds schema, configuration, source hashes, raw histories, stationarity labels, analysis, and payload hash.",
        "",
        "## 3. Results",
        "",
        "| eps | archived fx | rerun fx | fx rel diff | X155 C_T | canonical C_T | X155/canonical | stationary |",
        "|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for row in payload["comparisons"]:
        lines.append(
            f"| {row['eps']} | {row['archived_fx']:.12g} | {row['rerun_fx']:.12g} | {row['fx_relative_difference']:.3e} | {row['archived_X155_C_T']:.12g} | {row['canonical_C_T']:.12g} | {row['X155_over_canonical']:.12g} | 未定常 |"
        )
    lines.extend([
        "",
        f"- Maximum force reproduction difference: **{summary['max_fx_relative_difference']:.3e}**.",
        f"- X155/canonical ratio range: **{summary['X155_over_canonical_min']:.12g} … {summary['X155_over_canonical_max']:.12g}**; expected qL^2=**{norm['qL2']:.12g}**.",
        f"- Absolute normalization bias: **{summary['canonical_relative_bias_pct']:.12g}%**.",
        f"- Relative epsilon metrics unchanged: **{summary['relative_conclusion_unchanged']}**; p={payload['scale_invariance']['canonical_analysis']['scaling_exponent_p']:.12g}.",
        f"- Tail samples per arm: **{summary['n_tail_samples_per_arm']}**; all **{summary['n_not_stationary']}/{summary['n_arms']}** arms are未定常.",
        f"- Mutation campaign: X155 false accepts **{summary['n_target_false_accepts']}/{summary['n_mutations']}**; strict rejections **{summary['n_strict_rejections']}/{summary['n_mutations']}**; canonical positive controls accepted **{summary['n_canonical_controls_accepted']}/1**.",
        "",
        "## 4. Severity-ranked findings",
        "",
    ])
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity'].upper()} — {finding['title']}")
        lines.append("")
        lines.append(finding["evidence"])
        lines.append("")
    lines.extend([
        "## 5. Claim boundary and checks not run",
        "",
        "The common erroneous positive scale cancels from relative epsilon comparisons, so the +994.10% ladder and p≈1.9768 remain arithmetically unchanged. The absolute C_T values must not be reused. Because every arm is transient and the tail statistic has one sample, the result does not establish a steady effective-hull displacement law.",
        "",
        "Physical error against the frozen AFF-1 anchor is **not evaluated**; the answer to “within 3%?” is **not evaluated**, not passed. Remote computation, grid refinement, long-run stationarity, and different-model verification were not run.",
        "",
        "## 6. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --run",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --check",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x169_x155_normalization_audit.py --gate",
        "PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x169_test_x155_normalization_audit.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    MARKDOWN.write_text(render_markdown(payload), encoding="utf-8")


def check_committed() -> int:
    payload = load_json_strict(OUT)
    expected_hash = _canonical_sha256({key: value for key, value in payload.items() if key != "audit_sha256"})
    ok = payload.get("audit_sha256") == expected_hash
    summary = payload["summary"]
    ok = ok and summary["n_arms"] == 5 and summary["n_finite"] == 5
    ok = ok and summary["max_fx_relative_difference"] <= FORCE_REL_TOL
    ok = ok and summary["n_strict_rejections"] == 12 and summary["n_canonical_controls_accepted"] == 1
    print(json.dumps({"ok": ok, "summary": summary, "target_gate_pass": payload["target_gate"]["original_bundle_accepted"]}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--gate", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.run:
        payload = build_audit()
        write_outputs(payload)
        print(json.dumps({"ok": True, "summary": payload["summary"]}, ensure_ascii=False, indent=2))
        return 0
    if args.check:
        return check_committed()
    if args.gate:
        bundle = load_json_strict(TARGET_JSON)
        errors = strict_validate_bundle(bundle, source_hashes())
        print(json.dumps({"ok": True, "gate_pass": not errors, "errors": errors}, ensure_ascii=False, indent=2))
        return 1 if errors else 0
    payload = load_json_strict(OUT)
    target = load_json_strict(TARGET_JSON)
    campaign = run_mutation_campaign(target, payload["reruns"])
    print(json.dumps({"ok": True, "summary": campaign["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

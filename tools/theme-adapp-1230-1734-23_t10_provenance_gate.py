"""Cumulative provenance gate for the archived 20/40-step T10 AD evidence.

The arithmetic-only strict gate recomputes relative-L2 metrics but does not bind
the archived payload to its file, canonical object, or numerical source tree.
It also cannot reconstruct the finite-difference check because the 16 raw
perturbed losses were not archived.  This module adds those bindings and keeps
engineering eligibility closed when the missing evidence is declared.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-1734-23"
HISTORICAL_SOURCE_COMMIT = "4a9a2ef3d01c84afcc87972508a74fc4fa58a4b7"
AUDITED_TASK_KEY = "theme-adapp-1230-0019-40"
OLD_STRICT_TOOL = ROOT / "tools" / "theme-adapp-1230-0732-17_t10_evidence_audit.py"
PAYLOAD_FILE = ROOT / "docs" / AUDITED_TASK_KEY / "results.json"
ENV_PATH = ROOT / "docs" / TASK_KEY / "environment.json"
BUNDLE_PATH = ROOT / "docs" / TASK_KEY / "bundle.json"

PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
STEPS = (20, 40)
GATE_FP32 = 1.0e-4
GATE_BF16 = 5.0e-2
GATE_FD = 1.0e-5
STABILITY_FACTOR = 2.0
STABILITY_FLOOR = 1.0e-6
METRIC_TOLERANCE = 1.0e-12

PINNED_PAYLOAD_FILE_SHA256 = "1fd17add19c8dba7c273dbf358ddc90a3a7880d6f3d267978a8b583f2650f71d"
PINNED_PAYLOAD_OBJECT_SHA256 = "6fefd5fa139ad9ea774ddb59da691cad7b7c7fdd4d4538b2d705b49341874842"
PINNED_ENVIRONMENT_SHA256 = "db90dcf67fb6a23d89a1825ee9da211193fdb4410085b6f31f603b4d724f2a2e"

PINNED_SOURCE_SHA256 = {
    "tools/theme-adapp-1230-0019-40_bf16_bound.py": "c0b82d30a0cc5cab661a98c5cc8ca389007b9087db2749cb6f3805f4c67101f8",
    "tools/theme-adapp-1230-0732-17_t10_evidence_audit.py": "f42ce9356216cdbc35440fbe31ddbaac907ba900c2bc916cf04afefbe549a13e",
    "tests/test_theme-adapp-1230-0019-40_bf16_bound.py": "fed85e8ef9426857ce79d58fa0465971a3c8dd78f2acff7169619b16f7a093cd",
    "src/tensorlbm/suboff_ad.py": "0d5c562a204c177f09b56ddae8254f0981740c8f02be1778ae8c12464a697e33",
    "src/tensorlbm/gemm_step.py": "84eef93a79191ba08e826ef917f256844a6631581a5dfa3d90d1ec43bcd08895",
    "src/tensorlbm/autograd_path.py": "fb7bf82c2306c61d5add6f59b6c75dca303f491b7476a898f53f4995bdeecafb",
    "src/tensorlbm/solver3d.py": "01e2220e6f4f3279b0a72fce890fc8b441e56946ca26c54701189669843d1c92",
    "src/tensorlbm/_collision_primitives.py": "defea1dda88935137406274cc63e298096a4201ccef4af22c04b5a6f44bb57a4",
    "src/tensorlbm/d3q19.py": "c662d399ee6015af8939cdafeed1542559ffe69204828c8991692da9054ba970",
    "src/tensorlbm/_lattice3d_primitives.py": "8670980e36261e48e87d6887aa49e2f6a37742d1fc0e6899c42e84041bee8a08",
    "src/tensorlbm/soft_geometry.py": "857735695a3d8ed59d9f5696fb3409b9bec0ccb81fcce9aeef8ceea6a7bcfefe",
    "src/tensorlbm/voxelize.py": "dce97e5b9aaa80f67efbba4d464a6915e93000eda4b28c34a933fc353b1af7b3",
    "src/tensorlbm/diff_voxelize.py": "f29c788972a81d7acd6e8e8db0685d43ee034c1a9e66da6840276575a0ce65fc",
    "src/tensorlbm/suboff_cad.py": "9e97470f291fa62f1ba1eefc68d6385283f473480ae4f469f5150be8152b832b",
    "src/tensorlbm/suboff_fast_cpu.py": "6703134a13051280712cb0fb6dc0e69fd7adb96dc5e8502fdddfd4ea816014bc",
    "src/tensorlbm/mixed_ad.py": "7b3e0f599ad6e3eb7b09ee943bd2df4dea9fee6c7fa6d259d234c90244fad04a",
    "src/tensorlbm/kernels/small_k_gemm.py": "c031fae73dd93a6abef90ac7953e39a207dfc13ada037fe912f9e85e9da76c53",
}

EXPECTED_FD_RAW_LOSSES = {
    "status": "withheld",
    "expected_records": 16,
    "archived_records": 0,
    "reason": "The archived T10 payload stores final FD gradients but not the 16 perturbed losses.",
}
EXPECTED_REFERENCE_QUALIFICATION = {
    "gradient_reference": "archived FP64 AD gradient",
    "fd_check": "final central-difference gradients only; raw perturbed losses withheld",
    "experimental_reference": "none",
}

SEMANTIC_MUTATIONS = (
    "all_gradient_scale",
    "all_loss_offset",
    "fd_gradient_scale",
    "gradient_translation",
    "bf16_gradient_rounding",
    "fp32_gradient_rounding",
    "fd_gradient_rounding",
    "loss_tolerance_drift",
)
METADATA_MUTATIONS = (
    "source_hash_drift",
    "payload_object_hash_drift",
    "fd_raw_losses_overclaim",
    "engineering_acceptance_overclaim",
)
MUTATIONS = SEMANTIC_MUTATIONS + METADATA_MUTATIONS
CONTROLS = ("canonical", "compact", "sorted_keys", "reordered_maps")


class EvidenceError(ValueError):
    """Raised when a bundle violates the cumulative evidence contract."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_constant,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_object_sha256(value: Any) -> str:
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise EvidenceError(f"{label} keys mismatch")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"{label} must be finite")
    return result


def _relative_l2(values: list[float], reference: list[float]) -> float:
    numerator = math.hypot(*(left - right for left, right in zip(values, reference, strict=True)))
    denominator = math.hypot(*reference)
    return numerator / denominator if denominator > 0.0 else float("inf")


def _load_old_gate():
    spec = importlib.util.spec_from_file_location(
        "theme_adapp_1230_1734_23_old_gate", OLD_STRICT_TOOL
    )
    if spec is None or spec.loader is None:
        raise EvidenceError("cannot import the arithmetic-only strict gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _gradient(row: dict[str, Any], key: str) -> list[float]:
    values = _exact_keys(row[key], set(PARAMS), key)
    return [_number(values[name], f"{key}.{name}") for name in PARAMS]


def recompute_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute all T10 relative-L2 values and gates from archived gradients."""
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 2:
        raise EvidenceError("payload must contain exactly two rows")
    if tuple(row.get("steps") for row in rows) != STEPS:
        raise EvidenceError("payload rows must be 20 then 40")
    recomputed: list[dict[str, Any]] = []
    differences: list[float] = []
    for row in rows:
        if type(row.get("steps")) is not int:
            raise EvidenceError("row steps must be integers")
        reference = _gradient(row, "grad_fp64")
        metrics = {
            "rel_fp32": _relative_l2(_gradient(row, "grad_fp32"), reference),
            "rel_bf16": _relative_l2(_gradient(row, "grad_bf16"), reference),
            "rel_fd": _relative_l2(reference, _gradient(row, "grad_fd")),
        }
        for name, value in metrics.items():
            stored = _number(row[name], f"row[{row['steps']}].{name}")
            difference = abs(stored - value)
            differences.append(difference)
            if difference > METRIC_TOLERANCE:
                raise EvidenceError(f"row[{row['steps']}].{name} does not match raw gradients")
        recomputed.append({"steps": row["steps"], **metrics})
    by_steps = {row["steps"]: row for row in recomputed}
    gates = {
        "fp32_20": by_steps[20]["rel_fp32"] <= GATE_FP32,
        "fp32_40": by_steps[40]["rel_fp32"] <= GATE_FP32,
        "bf16_20": by_steps[20]["rel_bf16"] <= GATE_BF16,
        "bf16_40": by_steps[40]["rel_bf16"] <= GATE_BF16,
        "stability_fp32": (
            by_steps[40]["rel_fp32"]
            <= STABILITY_FACTOR * by_steps[20]["rel_fp32"] + STABILITY_FLOOR
        ),
        "stability_bf16": (
            by_steps[40]["rel_bf16"]
            <= STABILITY_FACTOR * by_steps[20]["rel_bf16"] + STABILITY_FLOOR
        ),
        "fd_20": by_steps[20]["rel_fd"] <= GATE_FD,
        "fd_40": by_steps[40]["rel_fd"] <= GATE_FD,
    }
    if payload.get("gates_passed") != gates:
        raise EvidenceError("stored gates_passed does not match recomputed gates")
    if payload.get("pass") is not all(gates.values()):
        raise EvidenceError("stored pass does not match recomputed gates")
    return {
        "rows": recomputed,
        "gates": gates,
        "max_abs_difference": max(differences, default=0.0),
        "comparisons": len(differences),
    }


def _historical_source_sha256(relative: str) -> str:
    try:
        data = subprocess.check_output(
            ["git", "show", f"{HISTORICAL_SOURCE_COMMIT}:{relative}"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise EvidenceError(f"missing source {relative} at {HISTORICAL_SOURCE_COMMIT}") from exc
    return hashlib.sha256(data).hexdigest()


def _verify_pinned_files(
    mapping: dict[str, str], label: str, *, historical_source: bool = False
) -> None:
    for relative, expected in mapping.items():
        path = ROOT / relative
        if historical_source:
            actual = _historical_source_sha256(relative)
        else:
            if not path.is_file():
                raise EvidenceError(f"missing {label} file: {relative}")
            actual = _sha256_file(path)
        if actual != expected:
            raise EvidenceError(f"{label} hash mismatch: {relative}")


def validate_bundle(bundle: Any, *, historical_source: bool = False) -> dict[str, Any]:
    """Validate arithmetic, exact payload identity, source identity, and eligibility."""
    root = _exact_keys(
        bundle,
        {"schema", "task_key", "payload", "provenance", "audit_environment"},
        "bundle",
    )
    if root["schema"] != f"{TASK_KEY}/t10-provenance-bundle/v1":
        raise EvidenceError("bundle schema mismatch")
    if root["task_key"] != TASK_KEY:
        raise EvidenceError("bundle task_key mismatch")

    provenance = _exact_keys(
        root["provenance"],
        {
            "payload_file",
            "payload_file_sha256",
            "payload_object_sha256",
            "source_sha256",
            "audit_environment_file",
            "audit_environment_file_sha256",
            "fd_raw_losses",
            "reference_qualification",
            "engineering_acceptance",
        },
        "provenance",
    )
    expected_payload_file = f"docs/{AUDITED_TASK_KEY}/results.json"
    if provenance["payload_file"] != expected_payload_file:
        raise EvidenceError("payload file identity mismatch")
    if provenance["payload_file_sha256"] != PINNED_PAYLOAD_FILE_SHA256:
        raise EvidenceError("payload file hash is not pinned")
    if _sha256_file(PAYLOAD_FILE) != PINNED_PAYLOAD_FILE_SHA256:
        raise EvidenceError("archived payload file changed on disk")
    if provenance["payload_object_sha256"] != PINNED_PAYLOAD_OBJECT_SHA256:
        raise EvidenceError("payload object hash is not pinned")
    if _canonical_object_sha256(root["payload"]) != PINNED_PAYLOAD_OBJECT_SHA256:
        raise EvidenceError("payload object hash mismatch")

    if provenance["source_sha256"] != PINNED_SOURCE_SHA256:
        raise EvidenceError("source provenance map mismatch")
    _verify_pinned_files(PINNED_SOURCE_SHA256, "source", historical_source=historical_source)

    expected_env_file = f"docs/{TASK_KEY}/environment.json"
    if provenance["audit_environment_file"] != expected_env_file:
        raise EvidenceError("audit environment file identity mismatch")
    if provenance["audit_environment_file_sha256"] != PINNED_ENVIRONMENT_SHA256:
        raise EvidenceError("audit environment hash is not pinned")
    if _sha256_file(ENV_PATH) != PINNED_ENVIRONMENT_SHA256:
        raise EvidenceError("audit environment file changed on disk")
    environment = strict_json_loads(ENV_PATH.read_text(encoding="utf-8"))
    if _canonical_object_sha256(root["audit_environment"]) != _canonical_object_sha256(environment):
        raise EvidenceError("embedded audit environment does not match its pinned sidecar")

    if provenance["fd_raw_losses"] != EXPECTED_FD_RAW_LOSSES:
        raise EvidenceError("FD raw-loss completeness declaration mismatch")
    if provenance["reference_qualification"] != EXPECTED_REFERENCE_QUALIFICATION:
        raise EvidenceError("reference qualification mismatch")
    if provenance["engineering_acceptance"] is not False:
        raise EvidenceError("engineering acceptance must remain false")

    arithmetic = _load_old_gate().verify_payload(copy.deepcopy(root["payload"]))
    independent = recompute_metrics(root["payload"])
    if independent["max_abs_difference"] > METRIC_TOLERANCE:
        raise EvidenceError("independent metric recomputation exceeds tolerance")
    if arithmetic["max_metric_difference"] > METRIC_TOLERANCE:
        raise EvidenceError("arithmetic-only gate metric difference exceeds tolerance")

    eligibility_reasons = [
        "FD raw perturbed losses are not archived",
        "no independent-model engineering verification is recorded",
    ]
    return {
        "integrity_pass": True,
        "engineering_eligible": False,
        "eligibility_reasons": eligibility_reasons,
        "fd_raw_losses_status": "withheld",
        "independent_recompute_max_abs_diff": independent["max_abs_difference"],
        "independent_recompute_comparisons": independent["comparisons"],
        "recomputed_rows": independent["rows"],
        "recomputed_gates": independent["gates"],
        "source_file_count": len(PINNED_SOURCE_SHA256),
        **({"source_revision": HISTORICAL_SOURCE_COMMIT} if historical_source else {}),
        "review_status": "pending_independent_review",
    }


def build_bundle(*, historical_source: bool = False) -> dict[str, Any]:
    payload = strict_json_loads(PAYLOAD_FILE.read_text(encoding="utf-8"))
    environment = strict_json_loads(ENV_PATH.read_text(encoding="utf-8"))
    bundle = {
        "schema": f"{TASK_KEY}/t10-provenance-bundle/v1",
        "task_key": TASK_KEY,
        "payload": payload,
        "provenance": {
            "payload_file": f"docs/{AUDITED_TASK_KEY}/results.json",
            "payload_file_sha256": PINNED_PAYLOAD_FILE_SHA256,
            "payload_object_sha256": PINNED_PAYLOAD_OBJECT_SHA256,
            "source_sha256": dict(PINNED_SOURCE_SHA256),
            "audit_environment_file": f"docs/{TASK_KEY}/environment.json",
            "audit_environment_file_sha256": PINNED_ENVIRONMENT_SHA256,
            "fd_raw_losses": dict(EXPECTED_FD_RAW_LOSSES),
            "reference_qualification": dict(EXPECTED_REFERENCE_QUALIFICATION),
            "engineering_acceptance": False,
        },
        "audit_environment": environment,
    }
    validate_bundle(bundle, historical_source=historical_source)
    return bundle


def _refresh_derived(payload: dict[str, Any]) -> None:
    for row in payload["rows"]:
        reference = [row["grad_fp64"][name] for name in PARAMS]
        row["rel_fp32"] = _relative_l2([row["grad_fp32"][name] for name in PARAMS], reference)
        row["rel_bf16"] = _relative_l2([row["grad_bf16"][name] for name in PARAMS], reference)
        row["rel_fd"] = _relative_l2(reference, [row["grad_fd"][name] for name in PARAMS])
    by_steps = {row["steps"]: row for row in payload["rows"]}
    gates = {
        "fp32_20": by_steps[20]["rel_fp32"] <= GATE_FP32,
        "fp32_40": by_steps[40]["rel_fp32"] <= GATE_FP32,
        "bf16_20": by_steps[20]["rel_bf16"] <= GATE_BF16,
        "bf16_40": by_steps[40]["rel_bf16"] <= GATE_BF16,
        "stability_fp32": (
            by_steps[40]["rel_fp32"]
            <= STABILITY_FACTOR * by_steps[20]["rel_fp32"] + STABILITY_FLOOR
        ),
        "stability_bf16": (
            by_steps[40]["rel_bf16"]
            <= STABILITY_FACTOR * by_steps[20]["rel_bf16"] + STABILITY_FLOOR
        ),
        "fd_20": by_steps[20]["rel_fd"] <= GATE_FD,
        "fd_40": by_steps[40]["rel_fd"] <= GATE_FD,
    }
    payload["gates_passed"] = gates
    payload["pass"] = all(gates.values())


def apply_mutation(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    payload = mutated["payload"]
    if name == "all_gradient_scale":
        for row in payload["rows"]:
            for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
                for param in PARAMS:
                    row[key][param] *= 1.000001
    elif name == "all_loss_offset":
        for row in payload["rows"]:
            for key in ("loss_fp64", "loss_fp32", "loss_bf16"):
                row[key] += 1.0e-6
    elif name == "fd_gradient_scale":
        for row in payload["rows"]:
            for param in PARAMS:
                row["grad_fd"][param] *= 1.000001
    elif name == "gradient_translation":
        for row in payload["rows"]:
            for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
                for param in PARAMS:
                    row[key][param] += 1.0e-9
    elif name == "bf16_gradient_rounding":
        for row in payload["rows"]:
            for param in PARAMS:
                row["grad_bf16"][param] += 1.0e-10 * max(1.0, abs(row["grad_bf16"][param]))
    elif name == "fp32_gradient_rounding":
        for row in payload["rows"]:
            for param in PARAMS:
                row["grad_fp32"][param] += 1.0e-11 * max(1.0, abs(row["grad_fp32"][param]))
    elif name == "fd_gradient_rounding":
        for row in payload["rows"]:
            for param in PARAMS:
                row["grad_fd"][param] += 1.0e-11 * max(1.0, abs(row["grad_fd"][param]))
    elif name == "loss_tolerance_drift":
        row = payload["rows"][0]
        row["loss_fp32"] += 1.0e-13
        row["loss_bf16"] += 1.0e-13
    elif name == "source_hash_drift":
        first = next(iter(mutated["provenance"]["source_sha256"]))
        mutated["provenance"]["source_sha256"][first] = "0" * 64
    elif name == "payload_object_hash_drift":
        mutated["provenance"]["payload_object_sha256"] = "0" * 64
    elif name == "fd_raw_losses_overclaim":
        mutated["provenance"]["fd_raw_losses"]["status"] = "recorded"
        mutated["provenance"]["fd_raw_losses"]["archived_records"] = 16
    elif name == "engineering_acceptance_overclaim":
        mutated["provenance"]["engineering_acceptance"] = True
    else:  # pragma: no cover - test contract guard
        raise AssertionError(name)
    if name in SEMANTIC_MUTATIONS:
        _refresh_derived(payload)
    return mutated


def control_text(bundle: dict[str, Any], name: str) -> str:
    if name == "canonical":
        return json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False)
    if name == "compact":
        return json.dumps(bundle, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if name == "sorted_keys":
        return json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if name == "reordered_maps":
        reordered = copy.deepcopy(bundle)
        for row in reordered["payload"]["rows"]:
            for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
                row[key] = dict(reversed(list(row[key].items())))
        reordered["payload"]["gates_passed"] = dict(
            reversed(list(reordered["payload"]["gates_passed"].items()))
        )
        reordered["provenance"]["source_sha256"] = dict(
            reversed(list(reordered["provenance"]["source_sha256"].items()))
        )
        return json.dumps(reordered, indent=2, ensure_ascii=False, allow_nan=False)
    raise AssertionError(name)


def _old_accepts_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    try:
        _load_old_gate().verify_payload(copy.deepcopy(payload))
        return True, "accepted"
    except Exception as exc:
        return False, type(exc).__name__


def _new_accepts_bundle(
    bundle: dict[str, Any], *, historical_source: bool = False
) -> tuple[bool, str]:
    try:
        validate_bundle(bundle, historical_source=historical_source)
        return True, "accepted"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_audit(*, historical_source: bool = False) -> dict[str, Any]:
    bundle = build_bundle(historical_source=historical_source)
    canonical = validate_bundle(bundle, historical_source=historical_source)
    old_canonical = _old_accepts_payload(bundle["payload"])
    mutation_rows: list[dict[str, Any]] = []
    for name in MUTATIONS:
        candidate = apply_mutation(bundle, name)
        old_accept, old_detail = _old_accepts_payload(candidate["payload"])
        new_accept, new_detail = _new_accepts_bundle(candidate, historical_source=historical_source)
        mutation_rows.append(
            {
                "name": name,
                "class": "semantic" if name in SEMANTIC_MUTATIONS else "metadata",
                "old_accept": old_accept,
                "old_detail": old_detail,
                "new_accept": new_accept,
                "new_detail": new_detail,
            }
        )
    control_rows: list[dict[str, Any]] = []
    for name in CONTROLS:
        candidate = strict_json_loads(control_text(bundle, name))
        accepted, detail = _new_accepts_bundle(candidate, historical_source=historical_source)
        control_rows.append({"name": name, "accepted": accepted, "detail": detail})

    semantic_rows = [row for row in mutation_rows if row["class"] == "semantic"]
    summary = {
        "mutation_total": len(mutation_rows),
        "semantic_mutation_total": len(semantic_rows),
        "old_semantic_false_accepts": sum(row["old_accept"] for row in semantic_rows),
        "old_total_false_accepts": sum(row["old_accept"] for row in mutation_rows),
        "new_mutation_rejections": sum(not row["new_accept"] for row in mutation_rows),
        "new_false_accepts": sum(row["new_accept"] for row in mutation_rows),
        "legal_control_acceptances": sum(row["accepted"] for row in control_rows),
        "legal_control_total": len(control_rows),
        "independent_recompute_max_abs_diff": canonical["independent_recompute_max_abs_diff"],
        "independent_recompute_comparisons": canonical["independent_recompute_comparisons"],
        "source_file_count": canonical["source_file_count"],
        "engineering_eligible": canonical["engineering_eligible"],
    }
    criteria = {
        "old_accepts_all_semantic_mutations": summary["old_semantic_false_accepts"] == 8,
        "new_rejects_all_mutations": summary["new_mutation_rejections"] == 12,
        "new_accepts_all_legal_controls": summary["legal_control_acceptances"] == 4,
        "independent_metrics_within_tolerance": summary["independent_recompute_max_abs_diff"]
        <= METRIC_TOLERANCE,
        "engineering_eligibility_remains_closed": summary["engineering_eligible"] is False,
        "old_gate_accepts_canonical": old_canonical[0],
    }
    return {
        "schema": f"{TASK_KEY}/audit-results/v1",
        "task_key": TASK_KEY,
        "pass": all(criteria.values()),
        "summary": summary,
        "criteria": criteria,
        "canonical": canonical,
        "mutations": mutation_rows,
        "controls": control_rows,
        "identity": {
            "gate_source_sha256": _sha256_file(Path(__file__)),
            "old_gate_source_sha256": _sha256_file(OLD_STRICT_TOOL),
            "payload_file_sha256": PINNED_PAYLOAD_FILE_SHA256,
            "payload_object_sha256": PINNED_PAYLOAD_OBJECT_SHA256,
            "environment_file_sha256": PINNED_ENVIRONMENT_SHA256,
        },
        "reference_qualification": dict(EXPECTED_REFERENCE_QUALIFICATION),
        "independence_limitation": (
            "This audit was executed by the same executor and is not independent-model "
            "engineering verification. Source hashes bind code identity, not the original "
            "unrecorded software environment."
        ),
        "checks_not_run": [
            "new solver rollout",
            "FD raw perturbed-loss reproduction",
            "experimental SUBOFF C_T comparison",
            "mesh-convergence or turbulence-model sensitivity",
            "independent-model engineering verification",
        ],
        "overstated_claims": [
            "Arithmetic consistency does not establish artifact authenticity.",
            "Final FD gradients do not replace the missing raw perturbed losses.",
            "The audit environment is not the original T10 rollout environment.",
            "Integrity acceptance is not engineering acceptance.",
        ],
        "remote_jobs": [],
        "disposition": (
            "request_changes_for_provenance_use; cumulative_gate_accepts_the_pinned_"
            "arithmetic_bundle_but_keeps_engineering_eligibility_closed"
        ),
    }


def render_markdown(result: dict[str, Any], bundle: dict[str, Any]) -> str:
    summary = result["summary"]
    payload = bundle["payload"]
    rows = payload["rows"]
    lines = [
        "# T10 residual provenance audit: 20/40-step BF16 gradient evidence",
        "",
        "## 1. Case introduction and reference qualification",
        "",
        "The audited artifact is the archived FP64-forward SUBOFF bare-hull AD chain at L=12 (25x25x72 cells), Re=1000, u_in=0.06, with FP64, FP32, and BF16 backward arms at 20 and 40 steps. The FP64 AD gradient is the numerical reference. The central finite-difference gradients are a discrete derivative check, but the 16 plus/minus perturbed losses were not archived. No towing-tank C_T reference is part of this audit.",
        "",
        "## 2. Method",
        "",
        f"The cumulative gate first runs the arithmetic-only strict verifier, then independently recomputes all six relative-L2 values and eight gates with a separate `math.hypot` implementation. It binds the exact payload file, canonical payload object, {summary['source_file_count']} numerical/checker/test source files, and the audit-environment sidecar. Twelve predeclared mutations compare the old payload-only acceptance path with the cumulative gate; four serialization/map-order controls test semantic invariance.",
        "",
        "## 3. Results",
        "",
        f"- Old strict-gate semantic false accepts: {summary['old_semantic_false_accepts']}/{summary['semantic_mutation_total']}.",
        f"- Old strict-gate total false accepts including metadata blind spots: {summary['old_total_false_accepts']}/{summary['mutation_total']}.",
        f"- Cumulative-gate mutation rejections: {summary['new_mutation_rejections']}/{summary['mutation_total']}.",
        f"- Legal controls accepted: {summary['legal_control_acceptances']}/{summary['legal_control_total']}.",
        f"- Independent recomputation maximum absolute difference: {summary['independent_recompute_max_abs_diff']:.3e} across {summary['independent_recompute_comparisons']} comparisons.",
        f"- Canonical engineering eligibility: `{str(summary['engineering_eligible']).lower()}`.",
        "",
        "| mutation | class | old accept | cumulative accept | cumulative rejection reason |",
        "|---|---|:---:|:---:|---|",
    ]
    for row in result["mutations"]:
        reason = row["new_detail"].replace("|", "\\|")
        lines.append(
            f"| {row['name']} | {row['class']} | {str(row['old_accept']).lower()} | "
            f"{str(row['new_accept']).lower()} | {reason} |"
        )
    lines += [
        "",
        "### Archived numerical deviations",
        "",
        "| quantity | value | reference qualification | <3%? |",
        "|---|---:|---|:---:|",
        f"| max FP32 gradient rel L2 | {max(row['rel_fp32'] for row in rows):.6e} | archived FP64 AD | yes |",
        f"| max BF16 gradient rel L2 | {max(row['rel_bf16'] for row in rows):.6e} | archived FP64 AD | yes |",
        f"| max FP64 AD vs final FD rel L2 | {max(row['rel_fd'] for row in rows):.6e} | final FD gradients only; raw losses withheld | arithmetic yes; provenance incomplete |",
        "| SUBOFF C_T vs experiment | not run | no experimental reference in this audit | not assessable |",
        "",
        "## 4. Figure",
        "",
        "![Archived T10 error curves and mutation acceptance](audit.png)",
        "",
        "The left panel replots the archived real FP32/BF16 relative-L2 errors against the FP64 AD reference. The right panel shows old and cumulative mutation acceptance counts. No new flow field was computed, so a field cloud map is not applicable to this evidence-integrity audit.",
        "",
        "## 5. Notes and limitations",
        "",
        f"- {result['independence_limitation']}",
        "- The original T10 rollout did not record language or library versions; the bundled environment is the audit environment only.",
        "- The 16 FD perturbed losses are withheld, so FD derivative provenance cannot be independently reconstructed from the archived artifact.",
        "- No solver rerun, experimental comparison, mesh-convergence study, or independent-model engineering verification was performed.",
        "- This audit does not replace professional review or sign-off for safety-related marine engineering.",
        "",
        "## 6. Disposition",
        "",
        f"All predeclared audit criteria met: `{str(result['pass']).lower()}`. Disposition: `{result['disposition']}`. The pinned arithmetic bundle is accepted for evidence integrity only; engineering eligibility remains closed pending raw FD losses and independent verification.",
        "",
    ]
    return "\n".join(lines)


def write_figure(result: dict[str, Any], bundle: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = bundle["payload"]["rows"]
    steps = [row["steps"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot(steps, [row["rel_fp32"] for row in rows], "o-", label="FP32 VJP")
    ax.plot(steps, [row["rel_bf16"] for row in rows], "o-", label="BF16 VJP")
    ax.plot(steps, [row["rel_fd"] for row in rows], "s--", label="FP64 AD vs final FD")
    ax.axhline(GATE_FP32, color="C0", linestyle=":", label="FP32 gate")
    ax.axhline(GATE_BF16, color="C1", linestyle=":", label="BF16 gate")
    ax.axhline(GATE_FD, color="C2", linestyle=":", label="FD gate")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(steps, [str(value) for value in steps])
    ax.set_xlabel("rollout steps")
    ax.set_ylabel("relative L2 gradient error")
    ax.set_title("archived numerical deviation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7)

    ax = axes[1]
    names = [row["name"] for row in result["mutations"]]
    old = [int(row["old_accept"]) for row in result["mutations"]]
    new = [int(row["new_accept"]) for row in result["mutations"]]
    x = list(range(len(names)))
    ax.bar([value - 0.2 for value in x], old, width=0.4, label="old strict accept")
    ax.bar([value + 0.2 for value in x], new, width=0.4, label="cumulative accept")
    ax.set_xticks(x, [str(index + 1) for index in range(len(names))])
    ax.set_xlabel("predeclared mutation index (see report table)")
    ax.set_ylabel("accepted (1) / rejected (0)")
    ax.set_ylim(-0.15, 1.15)
    ax.set_title("mutation acceptance")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="validate a cumulative bundle JSON")
    parser.add_argument("--write-bundle", action="store_true", help="write the canonical bundle")
    parser.add_argument("--audit", action="store_true", help="run the 12-mutation audit")
    parser.add_argument(
        "--historical-source",
        action="store_true",
        help="read original sources from the pinned Git commit",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.historical_source and (args.write_bundle or args.audit) and args.output_dir is None:
        parser.error("--historical-source requires an explicit --output-dir when writing artifacts")
    if args.output_dir is None:
        args.output_dir = ROOT / "docs" / TASK_KEY

    if args.check is not None:
        try:
            summary = validate_bundle(
                strict_json_loads(args.check.read_text(encoding="utf-8")),
                historical_source=args.historical_source,
            )
        except (EvidenceError, json.JSONDecodeError) as exc:
            print(json.dumps({"check": str(args.check), "pass": False, "error": str(exc)}))
            return 1
        print(json.dumps({"check": str(args.check), "pass": True, **summary}, sort_keys=True))
        return 0

    if args.write_bundle:
        bundle = build_bundle(historical_source=args.historical_source)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "bundle.json"
        path.write_text(
            json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({"bundle": str(path), "pass": True}))
        return 0

    if args.audit:
        result = run_audit(historical_source=args.historical_source)
        bundle = build_bundle(historical_source=args.historical_source)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "bundle.json").write_text(
            json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        (args.output_dir / "REPORT.md").write_text(
            render_markdown(result, bundle), encoding="utf-8"
        )
        write_figure(result, bundle, args.output_dir / "audit.png")
        print(json.dumps(result["summary"], sort_keys=True))
        return 0 if result["pass"] else 1

    parser.error("one of --check, --write-bundle, or --audit is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

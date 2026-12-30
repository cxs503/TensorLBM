"""X148 adversarial audit of the X144 checkpoint evidence gate.

The audit replays the committed X144 artifact, applies predeclared evidence
mutations, and independently recomputes the restart and resource-accounting
invariants.  It makes no physical resistance-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
X144_PATH = REPO_ROOT / "tools/suboff_accuracy/x144_suboff_checkpoint_audit.py"
BASELINE_PATH = REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json"
BASELINE_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.md"
REPRODUCTION_PATH = REPO_ROOT / "docs/suboff_accuracy/X148_x144_reproduction.json"
REPRODUCTION_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X148_x144_reproduction.md"
STEP_PROBE_PATH = REPO_ROOT / "docs/suboff_accuracy/X148_step_accounting_probe.json"
PREREG_PATH = REPO_ROOT / "docs/suboff_accuracy/X148_prereg.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs/suboff_accuracy/X148_x144_adversarial_audit.json"
DEFAULT_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X148_x144_adversarial_audit.md"

TRUSTED_SOURCE_SHA256 = {
    "examples/suboff_experimental_resistance.py": "a949bbb8ddbbb782e2828c32e24da397959ffdf5747fe6318b2150cf1eaeaae5",
    "src/tensorlbm/boundary/sponge_layer.py": "30d9df76eeb5db3402d993cd462869f2ba60d745ba361d9a24a319ec41b22b3f",
    "tools/suboff_accuracy/x144_suboff_checkpoint_audit.py": "b71abbfc02c715b499ce9528fd53bc02edc81932fbdf9e0e685e32fb6926daca",
    "docs/suboff_accuracy/X144_prereg.json": "ef9d2eac459d13c8d65d24aaf2c99ad089c805695792c9dce7f5fd3159bb62ac",
}

EXPECTED_SCOPE = {
    "purpose": "restart continuity and checkpoint configuration compatibility",
    "physical_C_T_claim": False,
    "boundary_tested": "projected_wall",
    "grid_shape_zyx": [12, 12, 32],
    "hull_length_lu": 12,
    "steps": 40,
    "split_steps": [7, 13, 20],
    "remote_jobs": 0,
}

EXPECTED_CONTINUITY = [
    {
        "name": "continuous_40_vs_7_plus_33",
        "checkpoint_bitwise_equal": True,
        "checkpoint_max_abs_diff": 0.0,
        "checkpoint_first_mismatch": None,
        "output_bitwise_equal": True,
        "output_max_abs_diff": 0.0,
        "output_first_mismatch": None,
        "bitwise_equal": True,
    },
    {
        "name": "continuous_40_vs_13_plus_27",
        "checkpoint_bitwise_equal": True,
        "checkpoint_max_abs_diff": 0.0,
        "checkpoint_first_mismatch": None,
        "output_bitwise_equal": True,
        "output_max_abs_diff": 0.0,
        "output_first_mismatch": None,
        "bitwise_equal": True,
    },
    {
        "name": "continuous_40_vs_20_plus_20",
        "checkpoint_bitwise_equal": True,
        "checkpoint_max_abs_diff": 0.0,
        "checkpoint_first_mismatch": None,
        "output_bitwise_equal": True,
        "output_max_abs_diff": 0.0,
        "output_first_mismatch": None,
        "bitwise_equal": True,
    },
]

# target is the absolute --steps value; start is the checkpoint step.
EXPECTED_RUNS = {
    "continuous_40": {"rc": 0, "target": 40, "start": 0},
    "split_7_first": {"rc": 0, "target": 7, "start": 0},
    "split_7_resume": {"rc": 0, "target": 40, "start": 7},
    "split_13_first": {"rc": 0, "target": 13, "start": 0},
    "split_13_resume": {"rc": 0, "target": 40, "start": 13},
    "split_20_first": {"rc": 0, "target": 20, "start": 0},
    "split_20_resume": {"rc": 0, "target": 40, "start": 20},
    "equivalent_first_20": {"rc": 0, "target": 20, "start": 0},
    "equivalent_0_to_2_resume_attempt": {"rc": 1, "target": 40, "start": 20},
    "mismatch_0_to_4_resume_attempt": {"rc": 1, "target": 40, "start": 20},
}

MUTATION_IDS = [
    "M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08",
    "M09", "M10", "M11", "M12", "M13", "M14", "M15", "M16",
    "M17", "M18", "M19", "M20", "M21", "M22", "M23", "M24",
]

MUTATION_DESCRIPTIONS = {
    "M01": "delete continuity list",
    "M02": "set continuity bitwise_equal false",
    "M03": "set checkpoint_bitwise_equal false",
    "M04": "set output_bitwise_equal false",
    "M05": "float n_continuity_cases",
    "M06": "float n_bitwise_equal",
    "M07": "boolean max_checkpoint_abs_diff",
    "M08": "boolean max_output_abs_diff",
    "M09": "boolean equivalent false-rejection count",
    "M10": "integer strict-guard flags",
    "M11": "physical C_T claim true",
    "M12": "remote_jobs one",
    "M13": "forged git commit",
    "M14": "run rc one with self-report true",
    "M15": "delete runs",
    "M16": "timed_out true",
    "M17": "empty source manifest",
    "M18": "missing source entry",
    "M19": "absolute source path",
    "M20": "parent-traversal source path",
    "M21": "empty markdown",
    "M22": "delete configuration probe",
    "M23": "wrong schema",
    "M24": "invalid generated_at",
}

LEGAL_CONTROL_IDS = ["C01", "C02", "C03", "C04", "C05"]
LEGAL_CONTROL_DESCRIPTIONS = {
    "C01": "corrected resource-accounting baseline",
    "C02": "reordered continuity",
    "C03": "reordered runs",
    "C04": "reordered source manifest",
    "C05": "nonempty markdown with same semantic sections",
}


def _load_x144() -> Any:
    spec = importlib.util.spec_from_file_location("x144_for_x148", X144_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X144 audit module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _typed_equal(left: Any, right: Any) -> bool:
    """Type-exact equality; float equality includes the sign bit."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return set(left) == set(right) and all(
            _typed_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _typed_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float):
        return struct.pack("!d", left) == struct.pack("!d", right)
    return bool(left == right)


def _is_finite_float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value)


def _is_utc_iso(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == dt.timedelta(0)


@functools.lru_cache(maxsize=64)
def _commit_is_known_ancestor(commit: str) -> bool:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        return False
    exists = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if exists.returncode != 0:
        return False
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return ancestor.returncode == 0


def _safe_source_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts and "." not in path.parts


def _command_option(command: Any, option: str) -> Any:
    if not isinstance(command, list) or option not in command:
        return None
    index = command.index(option)
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def bitwise_tensor_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare dense tensor payload bits plus dtype/device/layout metadata."""

    if not (torch.is_tensor(left) and torch.is_tensor(right)):
        return False
    if left.layout != right.layout or left.dtype != right.dtype:
        return False
    if left.shape != right.shape or left.device != right.device:
        return False
    if left.stride() != right.stride() or left.storage_offset() != right.storage_offset():
        return False
    if left.numel() == 0:
        return True
    left_bytes = left.detach().cpu().contiguous().view(torch.uint8)
    right_bytes = right.detach().cpu().contiguous().view(torch.uint8)
    return bool(torch.equal(left_bytes, right_bytes))


def _validate_configuration_probe(probe: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(probe, dict):
        return ["configuration_probe_not_mapping"]
    scalar_expectations = {
        "stored_outlet_sponge_width": 0,
        "stored_sponge_width": 2,
        "equivalent_requested_outlet_sponge_width": 2,
        "mismatch_requested_outlet_sponge_width": 4,
        "existing_guard_equivalent_allowed": False,
        "existing_guard_mismatch_allowed": False,
    }
    for key, expected in scalar_expectations.items():
        if not _typed_equal(probe.get(key), expected):
            errors.append(f"configuration_probe_{key}")
    equivalent = probe.get("strict_guard_equivalent")
    mismatch = probe.get("strict_guard_mismatch")
    if not isinstance(equivalent, dict) or equivalent.get("allowed") is not True:
        errors.append("strict_guard_equivalent_not_allowed")
    if not isinstance(mismatch, dict) or mismatch.get("allowed") is not False:
        errors.append("strict_guard_mismatch_not_rejected")
    equivalent_mask = probe.get("equivalent_sponge_mask_comparison")
    mismatch_mask = probe.get("mismatch_sponge_mask_comparison")
    if not isinstance(equivalent_mask, dict) or equivalent_mask.get("equal") is not True:
        errors.append("equivalent_mask_not_equal")
    if not isinstance(mismatch_mask, dict) or mismatch_mask.get("equal") is not False:
        errors.append("mismatch_mask_not_different")
    return errors


def strict_check_evidence(
    payload: Any,
    markdown_text: str,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Independently validate X144 raw evidence and recompute its summary."""

    checks: dict[str, bool] = {}
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {"passed": False, "checks": {"mapping": False}, "errors": ["not_mapping"]}

    checks["schema"] = payload.get("schema") == "suboff-accuracy/x144/direct-checkpoint-audit/v1"
    checks["utc_timestamp"] = _is_utc_iso(payload.get("generated_at"))
    commit = payload.get("git_commit")
    checks["known_git_commit"] = isinstance(commit, str) and _commit_is_known_ancestor(commit)
    checks["scope"] = _typed_equal(payload.get("scope"), EXPECTED_SCOPE)
    checks["disposition"] = payload.get("disposition") == "request_changes_to_checkpoint_signature_canonicalization"

    source_files = payload.get("source_files")
    source_shape_ok = isinstance(source_files, dict) and set(source_files) == set(TRUSTED_SOURCE_SHA256)
    checks["source_manifest_shape"] = source_shape_ok
    source_hash_ok = source_shape_ok
    if source_shape_ok:
        for relative, expected in TRUSTED_SOURCE_SHA256.items():
            if not _safe_source_path(relative) or source_files[relative] != expected:
                source_hash_ok = False
                break
            path = repo_root / relative
            if not path.is_file() or path.is_symlink() or _sha256_file(path) != expected:
                source_hash_ok = False
                break
    checks["trusted_source_hashes"] = source_hash_ok

    continuity = payload.get("continuity")
    continuity_ok = isinstance(continuity, list) and len(continuity) == len(EXPECTED_CONTINUITY)
    if continuity_ok:
        by_name = {item.get("name"): item for item in continuity if isinstance(item, dict)}
        continuity_ok = set(by_name) == {item["name"] for item in EXPECTED_CONTINUITY}
        if continuity_ok:
            for expected in EXPECTED_CONTINUITY:
                if not _typed_equal(by_name[expected["name"]], expected):
                    continuity_ok = False
                    break
    checks["continuity_records"] = continuity_ok

    runs = payload.get("runs")
    runs_ok = isinstance(runs, list) and len(runs) == len(EXPECTED_RUNS)
    recomputed_run_steps: dict[str, int] = {}
    if runs_ok:
        by_name = {item.get("name"): item for item in runs if isinstance(item, dict)}
        runs_ok = set(by_name) == set(EXPECTED_RUNS)
        if runs_ok:
            for name, expected in EXPECTED_RUNS.items():
                item = by_name[name]
                target = _command_option(item.get("command"), "--steps")
                try:
                    target_int = int(target)
                except (TypeError, ValueError):
                    target_int = None
                resume_flag = isinstance(item.get("command"), list) and "--resume" in item["command"]
                expected_resume = expected["start"] > 0 or expected["rc"] == 1
                item_ok = (
                    item.get("rc") == expected["rc"]
                    and type(item.get("rc")) is int
                    and item.get("expected_rc") == expected["rc"]
                    and type(item.get("expected_rc")) is int
                    and item.get("expected_rc_observed") is True
                    and item.get("timed_out") is False
                    and _is_finite_float(item.get("wall_s"))
                    and item["wall_s"] > 0.0
                    and isinstance(item.get("command"), list)
                    and target_int == expected["target"]
                    and resume_flag == expected_resume
                    and isinstance(item.get("error_line"), str)
                )
                if expected["rc"] == 1:
                    item_ok = item_ok and "checkpoint configuration does not match" in item["error_line"]
                if not item_ok:
                    runs_ok = False
                    break
                recomputed_run_steps[name] = (
                    0 if expected["rc"] == 1 else expected["target"] - expected["start"]
                )
    checks["run_records"] = runs_ok

    probe_errors = _validate_configuration_probe(payload.get("configuration_probe"))
    checks["configuration_probe"] = not probe_errors
    errors.extend(probe_errors)

    recomputed_summary: dict[str, Any] = {}
    summary_ok = False
    if continuity_ok and runs_ok and not probe_errors:
        probe = payload["configuration_probe"]
        recomputed_summary = {
            "n_continuity_cases": len(continuity),
            "n_bitwise_equal": sum(item["bitwise_equal"] is True for item in continuity),
            "max_checkpoint_abs_diff": max(item["checkpoint_max_abs_diff"] for item in continuity),
            "max_output_abs_diff": max(item["output_max_abs_diff"] for item in continuity),
            "n_equivalent_false_rejections": int(not probe["existing_guard_equivalent_allowed"]),
            "n_true_mismatch_false_accepts": int(probe["existing_guard_mismatch_allowed"]),
            "strict_guard_equivalent_accept": probe["strict_guard_equivalent"]["allowed"],
            "strict_guard_mismatch_reject": not probe["strict_guard_mismatch"]["allowed"],
            "equivalent_sponge_masks_bitwise_equal": probe["equivalent_sponge_mask_comparison"]["equal"],
            "mismatch_sponge_masks_bitwise_equal": probe["mismatch_sponge_mask_comparison"]["equal"],
            "local_processes": len(runs),
            "local_solver_steps": sum(recomputed_run_steps.values()),
            "remote_jobs": payload["scope"]["remote_jobs"],
            "node_hours": 0.0,
            "sum_process_wall_s": sum(item["wall_s"] for item in runs),
        }
        summary = payload.get("summary")
        summary_ok = isinstance(summary, dict) and set(summary) == set(recomputed_summary)
        if summary_ok:
            for key, expected in recomputed_summary.items():
                if key == "sum_process_wall_s":
                    if not _is_finite_float(summary[key]) or not math.isclose(
                        summary[key], expected, rel_tol=1e-12, abs_tol=1e-12
                    ):
                        summary_ok = False
                        break
                elif not _typed_equal(summary[key], expected):
                    summary_ok = False
                    break
    checks["recomputed_summary"] = summary_ok
    checks["resource_accounting_180_steps"] = (
        recomputed_summary.get("local_solver_steps") == 180
        and isinstance(payload.get("summary"), dict)
        and _typed_equal(payload["summary"].get("local_solver_steps"), 180)
    )

    required_sections = [
        "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.",
        "3/3 continuity cases bitwise equal",
    ]
    checks["markdown_semantics"] = isinstance(markdown_text, str) and all(
        token in markdown_text for token in required_sections
    )
    checks["no_physical_claim"] = payload.get("scope", {}).get("physical_C_T_claim") is False

    for name, passed in checks.items():
        if not passed:
            errors.append(name)
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "recomputed_summary": recomputed_summary,
        "recomputed_run_steps": recomputed_run_steps,
    }


def corrected_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    corrected = copy.deepcopy(payload)
    corrected["summary"]["local_solver_steps"] = 180
    return corrected


def apply_mutation(payload: dict[str, Any], markdown_text: str, mutation_id: str) -> tuple[dict[str, Any], str]:
    mutated = copy.deepcopy(payload)
    markdown = markdown_text
    if mutation_id == "M01":
        mutated.pop("continuity", None)
    elif mutation_id == "M02":
        mutated["continuity"][0]["bitwise_equal"] = False
    elif mutation_id == "M03":
        mutated["continuity"][0]["checkpoint_bitwise_equal"] = False
    elif mutation_id == "M04":
        mutated["continuity"][0]["output_bitwise_equal"] = False
    elif mutation_id == "M05":
        mutated["summary"]["n_continuity_cases"] = 3.0
    elif mutation_id == "M06":
        mutated["summary"]["n_bitwise_equal"] = 3.0
    elif mutation_id == "M07":
        mutated["summary"]["max_checkpoint_abs_diff"] = False
    elif mutation_id == "M08":
        mutated["summary"]["max_output_abs_diff"] = False
    elif mutation_id == "M09":
        mutated["summary"]["n_equivalent_false_rejections"] = True
    elif mutation_id == "M10":
        mutated["summary"]["strict_guard_equivalent_accept"] = 1
        mutated["summary"]["strict_guard_mismatch_reject"] = 1
    elif mutation_id == "M11":
        mutated["scope"]["physical_C_T_claim"] = True
    elif mutation_id == "M12":
        mutated["scope"]["remote_jobs"] = 1
    elif mutation_id == "M13":
        mutated["git_commit"] = "0" * 40
    elif mutation_id == "M14":
        mutated["runs"][0]["rc"] = 1
    elif mutation_id == "M15":
        mutated.pop("runs", None)
    elif mutation_id == "M16":
        mutated["runs"][0]["timed_out"] = True
    elif mutation_id == "M17":
        mutated["source_files"] = {}
    elif mutation_id == "M18":
        mutated["source_files"].pop("examples/suboff_experimental_resistance.py", None)
    elif mutation_id == "M19":
        key = "examples/suboff_experimental_resistance.py"
        mutated["source_files"][str(REPO_ROOT / key)] = mutated["source_files"].pop(key)
    elif mutation_id == "M20":
        key = "tools/suboff_accuracy/x144_suboff_checkpoint_audit.py"
        mutated["source_files"]["tools/suboff_accuracy/../suboff_accuracy/x144_suboff_checkpoint_audit.py"] = mutated["source_files"].pop(key)
    elif mutation_id == "M21":
        markdown = ""
    elif mutation_id == "M22":
        mutated.pop("configuration_probe", None)
    elif mutation_id == "M23":
        mutated["schema"] = "suboff-accuracy/x144/wrong/v1"
    elif mutation_id == "M24":
        mutated["generated_at"] = "not-a-timestamp"
    else:
        raise ValueError(f"unknown mutation {mutation_id}")
    return mutated, markdown


def apply_legal_control(payload: dict[str, Any], markdown_text: str, control_id: str) -> tuple[dict[str, Any], str]:
    controlled = copy.deepcopy(payload)
    markdown = markdown_text
    if control_id == "C01":
        pass
    elif control_id == "C02":
        controlled["continuity"].reverse()
    elif control_id == "C03":
        controlled["runs"].reverse()
    elif control_id == "C04":
        controlled["source_files"] = dict(reversed(list(controlled["source_files"].items())))
    elif control_id == "C05":
        markdown = markdown + "\nAdditional audit note: record ordering is not semantic.\n"
    else:
        raise ValueError(f"unknown legal control {control_id}")
    return controlled, markdown


def _write_pair(temp_dir: Path, stem: str, payload: dict[str, Any], markdown: str) -> tuple[Path, Path]:
    json_path = temp_dir / f"{stem}.json"
    markdown_path = temp_dir / f"{stem}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown, encoding="utf-8")
    return json_path, markdown_path


def _safe_x144_check(x144: Any, json_path: Path, markdown_path: Path) -> dict[str, Any]:
    try:
        return x144.check_evidence(json_path, markdown_path)
    except Exception as exc:  # The target gate's crash is itself audit evidence.
        return {
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _semantic_reproduction_match(baseline: dict[str, Any], reproduction: dict[str, Any]) -> bool:
    for key in ("schema", "scope", "continuity", "configuration_probe", "source_files"):
        if not _typed_equal(baseline[key], reproduction[key]):
            return False
    baseline_runs = [{k: v for k, v in item.items() if k != "wall_s"} for item in baseline["runs"]]
    reproduction_runs = [{k: v for k, v in item.items() if k != "wall_s"} for item in reproduction["runs"]]
    if not _typed_equal(baseline_runs, reproduction_runs):
        return False
    baseline_summary = {k: v for k, v in baseline["summary"].items() if k != "sum_process_wall_s"}
    reproduction_summary = {k: v for k, v in reproduction["summary"].items() if k != "sum_process_wall_s"}
    return _typed_equal(baseline_summary, reproduction_summary)


def _comparator_probes(x144: Any) -> list[dict[str, Any]]:
    positive_zero = torch.tensor([0.0], dtype=torch.float32)
    negative_zero = torch.tensor([-0.0], dtype=torch.float32)
    contiguous = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    strided = torch.empty_strided((2, 3), (1, 2), dtype=torch.float32).copy_(contiguous)
    nan_left = torch.tensor([float("nan")], dtype=torch.float32)
    nan_right = torch.tensor([float("nan")], dtype=torch.float32)
    probes = [
        ("P01", "float32 +0 versus -0", positive_zero, negative_zero),
        ("P02", "same values/dtype/shape with different stride", contiguous, strided),
        ("P03", "identical float32 NaN payload", nan_left, nan_right),
    ]
    records: list[dict[str, Any]] = []
    for probe_id, description, left, right in probes:
        target = x144._strict_compare(left, right)
        strict = bitwise_tensor_equal(left, right)
        records.append(
            {
                "id": probe_id,
                "description": description,
                "x144_equal": bool(target["equal"]),
                "strict_bitwise_equal": strict,
                "false_accept": bool(target["equal"] and not strict),
                "false_reject": bool(not target["equal"] and strict),
            }
        )
    target_scalar = x144._strict_compare(0.0, -0.0)
    strict_scalar = struct.pack("!d", 0.0) == struct.pack("!d", -0.0)
    records.append(
        {
            "id": "P04",
            "description": "float scalar +0 versus -0 positive control",
            "x144_equal": bool(target_scalar["equal"]),
            "strict_bitwise_equal": strict_scalar,
            "false_accept": bool(target_scalar["equal"] and not strict_scalar),
            "false_reject": bool(not target_scalar["equal"] and strict_scalar),
        }
    )
    return records


def run_audit(output_path: Path, markdown_path: Path) -> dict[str, Any]:
    x144 = _load_x144()
    baseline = _load_json(BASELINE_PATH)
    reproduction = _load_json(REPRODUCTION_PATH)
    baseline_markdown = BASELINE_MARKDOWN.read_text(encoding="utf-8")
    reproduction_markdown = REPRODUCTION_MARKDOWN.read_text(encoding="utf-8")
    corrected = corrected_baseline(baseline)

    baseline_target = x144.check_evidence(BASELINE_PATH, BASELINE_MARKDOWN)
    reproduction_target = x144.check_evidence(REPRODUCTION_PATH, REPRODUCTION_MARKDOWN)
    baseline_strict = strict_check_evidence(baseline, baseline_markdown)
    reproduction_strict = strict_check_evidence(reproduction, reproduction_markdown)
    corrected_strict = strict_check_evidence(corrected, baseline_markdown)
    reproduction_semantics_match = _semantic_reproduction_match(baseline, reproduction)

    mutations: list[dict[str, Any]] = []
    legal_controls: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x148_audit_") as temp_name:
        temp_dir = Path(temp_name)
        for mutation_id in MUTATION_IDS:
            mutated, markdown = apply_mutation(corrected, baseline_markdown, mutation_id)
            mutation_json_path, mutation_markdown_path = _write_pair(temp_dir, mutation_id, mutated, markdown)
            target = _safe_x144_check(x144, mutation_json_path, mutation_markdown_path)
            strict = strict_check_evidence(mutated, markdown)
            mutations.append(
                {
                    "id": mutation_id,
                    "description": MUTATION_DESCRIPTIONS[mutation_id],
                    "x144_check_passed": bool(target["passed"]),
                    "x144_check_error": target.get("error"),
                    "x144_check_error_type": target.get("error_type"),
                    "strict_check_passed": bool(strict["passed"]),
                    "strict_errors": strict["errors"],
                    "false_accept": bool(target["passed"] and not strict["passed"]),
                    "crash": "error_type" in target,
                }
            )
        for control_id in LEGAL_CONTROL_IDS:
            controlled, markdown = apply_legal_control(corrected, baseline_markdown, control_id)
            control_json_path, control_markdown_path = _write_pair(temp_dir, control_id, controlled, markdown)
            target = x144.check_evidence(control_json_path, control_markdown_path)
            strict = strict_check_evidence(controlled, markdown)
            legal_controls.append(
                {
                    "id": control_id,
                    "description": LEGAL_CONTROL_DESCRIPTIONS[control_id],
                    "x144_check_passed": bool(target["passed"]),
                    "strict_check_passed": bool(strict["passed"]),
                    "accepted_by_both": bool(target["passed"] and strict["passed"]),
                }
            )

    comparator_probes = _comparator_probes(x144)
    summary = {
        "baseline_x144_check_passed": bool(baseline_target["passed"]),
        "reproduction_x144_check_passed": bool(reproduction_target["passed"]),
        "reproduction_semantics_match": reproduction_semantics_match,
        "strict_baseline_passed": bool(baseline_strict["passed"]),
        "strict_baseline_errors": baseline_strict["errors"],
        "strict_reproduction_passed": bool(reproduction_strict["passed"]),
        "corrected_baseline_strict_passed": bool(corrected_strict["passed"]),
        "n_mutations": len(mutations),
        "n_x144_false_accepts": sum(item["false_accept"] for item in mutations),
        "n_x144_crashes": sum(item["crash"] for item in mutations),
        "n_strict_rejections": sum(not item["strict_check_passed"] for item in mutations),
        "n_legal_controls": len(legal_controls),
        "n_legal_controls_accepted_by_both": sum(item["accepted_by_both"] for item in legal_controls),
        "n_comparator_false_accepts": sum(item["false_accept"] for item in comparator_probes),
        "n_comparator_false_rejections": sum(item["false_reject"] for item in comparator_probes),
        "recorded_local_solver_steps": baseline["summary"]["local_solver_steps"],
        "recomputed_local_solver_steps": baseline_strict["recomputed_summary"]["local_solver_steps"],
        "solver_step_overcount": baseline["summary"]["local_solver_steps"] - baseline_strict["recomputed_summary"]["local_solver_steps"],
        "solver_step_overcount_pct": 100.0 * (baseline["summary"]["local_solver_steps"] / baseline_strict["recomputed_summary"]["local_solver_steps"] - 1.0),
        "remote_jobs": 0,
        "node_hours": 0.0,
        "audit_solver_steps": 0,
        "reproduction_processes": len(reproduction["runs"]),
        "reproduction_actual_solver_steps": reproduction_strict["recomputed_summary"]["local_solver_steps"],
        "step_accounting_probe_total": _load_json(STEP_PROBE_PATH)["total_executed_steps"],
    }

    findings = [
        {
            "id": "X148-F1",
            "severity": "high",
            "blocking": True,
            "finding": "X144 check_evidence is summary-driven: it falsely accepts 23/24 predeclared evidence mutations and crashes on the missing-runs mutation.",
            "evidence": [f"{summary['n_x144_false_accepts']}/{summary['n_mutations']} false accepts", f"{summary['n_x144_crashes']}/{summary['n_mutations']} unhandled crashes", "tools/suboff_accuracy/x144_suboff_checkpoint_audit.py:752-776"],
            "remediation": "Recompute continuity, process, configuration, and summary invariants from raw records; do not trust self-reported summary booleans.",
        },
        {
            "id": "X148-F2",
            "severity": "high",
            "blocking": True,
            "finding": "Empty, incomplete, absolute-path, and parent-traversal source manifests are accepted.",
            "evidence": ["M17-M20 accepted by X144", "X144 uses all(source_files.items()) without a nonempty or safe-path contract"],
            "remediation": "Pin the trusted source set and hashes; reject empty manifests, absolute paths, traversal, symlinks, and hash drift.",
        },
        {
            "id": "X148-F3",
            "severity": "high",
            "blocking": True,
            "finding": "Process return-code and timeout mutations are accepted when expected_rc_observed remains true.",
            "evidence": ["M14 and M16 accepted by X144", "M15 raises KeyError", "X144 checks only expected_rc_observed, not rc/timed_out consistency"],
            "remediation": "Recompute rc == expected_rc, require timed_out is false, and bind expected failures to their diagnostic.",
        },
        {
            "id": "X148-F4",
            "severity": "medium",
            "blocking": True,
            "finding": "Boolean, integer, and float type confusion is accepted in summary counts and guard flags.",
            "evidence": ["M05-M10 accepted by X144"],
            "remediation": "Use type-exact schema validation before comparing numeric or boolean fields.",
        },
        {
            "id": "X148-F5",
            "severity": "medium",
            "blocking": True,
            "finding": "X144 overcounts local solver steps because resume targets are absolute steps, not additional steps.",
            "evidence": [f"recorded={summary['recorded_local_solver_steps']}", f"recomputed={summary['recomputed_local_solver_steps']}", f"overcount={summary['solver_step_overcount']} ({summary['solver_step_overcount_pct']:.6f}%)", "docs/suboff_accuracy/X148_step_accounting_probe.json: 7+3=10 executed steps", "examples/suboff_experimental_resistance.py:519-521,590"],
            "remediation": "Account each successful process as target minus checkpoint start step; failed configuration guards execute zero steps.",
        },
        {
            "id": "X148-F6",
            "severity": "medium",
            "blocking": True,
            "finding": "The X144 tensor comparator is value-based rather than bitwise for signed zero and tensor layout.",
            "evidence": [f"comparator false accepts={summary['n_comparator_false_accepts']}", f"comparator false rejections={summary['n_comparator_false_rejections']}"],
            "remediation": "Compare dtype, shape, device, stride, storage offset, and contiguous raw bytes; handle non-finite state separately.",
        },
        {
            "id": "X148-F7",
            "severity": "low",
            "blocking": False,
            "finding": "Schema, timestamp, commit identity, physical-claim scope, and Markdown content are not validated.",
            "evidence": ["M11-M13 and M21-M24 accepted by X144"],
            "remediation": "Validate schema, UTC timestamp, known commit identity, scope, and required report sections.",
        },
    ]

    payload = {
        "schema": "suboff-accuracy/x148/x144-adversarial-audit/v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reviewed_artifacts": {
            "baseline": str(BASELINE_PATH.relative_to(REPO_ROOT)),
            "baseline_commit": baseline["git_commit"],
            "reproduction": str(REPRODUCTION_PATH.relative_to(REPO_ROOT)),
            "reproduction_commit": reproduction["git_commit"],
            "target_tool": str(X144_PATH.relative_to(REPO_ROOT)),
        },
        "scope": {
            "purpose": "adversarial evidence-gate and bitwise-comparator audit",
            "physical_C_T_claim": False,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "mutation_count": 24,
            "legal_control_count": 5,
        },
        "source_files": {
            str(path.relative_to(REPO_ROOT)): _sha256_file(path)
            for path in (X144_PATH, BASELINE_PATH, REPRODUCTION_PATH, STEP_PROBE_PATH, PREREG_PATH, Path(__file__).resolve())
        },
        "baseline_checks": {
            "x144": baseline_target,
            "strict": baseline_strict,
            "reproduction_x144": reproduction_target,
            "reproduction_strict": reproduction_strict,
            "corrected_baseline_strict": corrected_strict,
            "reproduction_semantics_match": reproduction_semantics_match,
        },
        "mutations": mutations,
        "legal_controls": legal_controls,
        "comparator_probes": comparator_probes,
        "findings": findings,
        "summary": summary,
        "independence_limitations": [
            "The audit was authored and executed in the same model session; no different-model or human review has been performed.",
            "The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.",
            "The strict gate is pinned to the reviewed X144 v1 source hashes and must be updated deliberately for legitimate source changes.",
        ],
        "checks_not_run": [
            "BFL wall-model, GPU, or remote-node checkpoint continuity",
            "physical C_T accuracy, stationarity, or engineering acceptance",
            "full repository test suite",
            "concurrency, permissions, rollback, and large-allocation exhaustion",
            "independent different-model verification",
        ],
        "overstated_claims": [
            "No physical resistance or engineering-acceptance claim is made.",
            "Reproduction of the projected-wall micro-case does not establish production restart correctness for untested boundaries or hardware.",
        ],
        "disposition": "request_changes_to_x144_evidence_gate_comparator_and_resource_accounting",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X148 — adversarial audit of the X144 checkpoint evidence gate",
        "",
        "## 1. Case and contract",
        "",
        "X144 claims bitwise continuous-versus-resume continuity for a projected-wall SUBOFF micro-case and provides a `--check` evidence gate. The reviewed contract is that a strict gate must reject corrupted raw records, process results, source provenance, types, and report metadata while accepting semantically equivalent record ordering.",
        "",
        f"- Reviewed baseline commit: `{payload['reviewed_artifacts']['baseline_commit']}`.",
        f"- Independent reproduction commit: `{payload['reviewed_artifacts']['reproduction_commit']}`.",
        "- No physical C_T reference is applicable; this is a software-evidence audit.",
        "",
        "## 2. Method",
        "",
        "The audit reloads the X144 module, reproduces its committed evidence in fresh subprocesses, applies 24 predeclared single-variable mutations to a corrected-accounting control, and compares the X144 gate with an independent strict gate. The strict gate recomputes continuity, process, configuration, source, and summary invariants. Four real tensor probes distinguish value equality from bit/layout equality.",
        "",
        "## 3. Results",
        "",
        f"- X144 baseline `--check`: {summary['baseline_x144_check_passed']}.",
        f"- Independent reproduction semantics match: {summary['reproduction_semantics_match']}.",
        f"- X144 false accepts: **{summary['n_x144_false_accepts']}/{summary['n_mutations']}**.",
        f"- Strict rejections: **{summary['n_strict_rejections']}/{summary['n_mutations']}**.",
        f"- Legal controls accepted by both: **{summary['n_legal_controls_accepted_by_both']}/{summary['n_legal_controls']}**.",
        f"- Comparator false accepts / false rejections: **{summary['n_comparator_false_accepts']} / {summary['n_comparator_false_rejections']}**.",
        f"- Solver-step accounting: recorded **{summary['recorded_local_solver_steps']}**, recomputed **{summary['recomputed_local_solver_steps']}**, overcount **{summary['solver_step_overcount']} ({summary['solver_step_overcount_pct']:.6f}%)**; direct 7+10 probe executed **{summary['step_accounting_probe_total']}** steps (7+3).",
        "",
        "| Mutation | Description | X144 accepts | Strict accepts |",
        "|---|---|---:|---:|",
    ]
    for item in payload["mutations"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['x144_check_passed']} | {item['strict_check_passed']} |")
    lines.extend(["", "| Legal control | Description | Both accept |", "|---|---|---:|"])
    for item in payload["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['accepted_by_both']} |")
    lines.extend(["", "| Comparator probe | X144 equal | Bitwise equal | False accept | False reject |", "|---|---:|---:|---:|---:|"])
    for item in payload["comparator_probes"]:
        lines.append(f"| {item['id']} | {item['x144_equal']} | {item['strict_bitwise_equal']} | {item['false_accept']} | {item['false_reject']} |")
    lines.extend(["", "## 4. Findings and disposition", ""])
    for finding in payload["findings"]:
        lines.append(f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})** — {finding['finding']} Evidence: {', '.join(finding['evidence'])}. Remediation: {finding['remediation']}")
    lines.extend(["", f"Disposition: **{payload['disposition']}**.", "", "## 5. Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "Independence limitations:", ""])
    lines.extend(f"- {item}" for item in payload["independence_limitations"])
    lines.extend(["", "Overstated claims explicitly avoided:", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend([
        "",
        "## 6. Error judgment",
        "",
        f"No experimental C_T error or `<3%` physical-accuracy judgment applies. The relevant errors are exact software invariants: {summary['n_x144_false_accepts']}/24 corrupted evidence variants are falsely accepted by the target gate, {summary['n_x144_crashes']}/24 causes an unhandled crash, and the resource ledger overcounts executed solver steps by 40/180 = 22.222222%. The strict reference rejects 24/24 mutations and accepts 5/5 corrected legal controls. These results require independent review and do not establish engineering availability.",
        "",
    ])
    return "\n".join(lines)


def check_committed_evidence(output_path: Path = DEFAULT_OUTPUT, markdown_path: Path = DEFAULT_MARKDOWN) -> dict[str, Any]:
    payload = _load_json(output_path)
    summary = payload.get("summary", {})
    mutations = payload.get("mutations", [])
    controls = payload.get("legal_controls", [])
    probes = payload.get("comparator_probes", [])
    source_ok = all(
        _sha256_file(REPO_ROOT / relative) == expected
        for relative, expected in payload.get("source_files", {}).items()
    )
    checks = {
        "schema": payload.get("schema") == "suboff-accuracy/x148/x144-adversarial-audit/v1",
        "source_hashes_match": source_ok,
        "baseline_target_pass": summary.get("baseline_x144_check_passed") is True,
        "reproduction_semantics_match": summary.get("reproduction_semantics_match") is True,
        "false_accepts_23": summary.get("n_x144_false_accepts") == 23,
        "crashes_1": summary.get("n_x144_crashes") == 1,
        "strict_rejections_24": summary.get("n_strict_rejections") == 24,
        "legal_controls_5": summary.get("n_legal_controls_accepted_by_both") == 5,
        "comparator_false_accepts_2": summary.get("n_comparator_false_accepts") == 2,
        "comparator_false_rejections_1": summary.get("n_comparator_false_rejections") == 1,
        "accounting_180": summary.get("recomputed_local_solver_steps") == 180,
        "accounting_overcount_40": summary.get("solver_step_overcount") == 40,
        "step_probe_10": summary.get("step_accounting_probe_total") == 10,
        "mutation_records_24": len(mutations) == 24 and all(item["false_accept"] or item["crash"] for item in mutations),
        "control_records_5": len(controls) == 5 and all(item["accepted_by_both"] for item in controls),
        "comparator_records_4": len(probes) == 4,
        "markdown_present": markdown_path.is_file() and "23/24" in markdown_path.read_text(encoding="utf-8"),
        "no_physical_claim": payload.get("scope", {}).get("physical_C_T_claim") is False,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "target_defect_reproduced": summary.get("n_x144_false_accepts") == 23 and summary.get("n_x144_crashes") == 1,
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_committed_evidence(args.output, args.markdown)
        print(json.dumps(result, ensure_ascii=False))
        if not result["passed"]:
            return 2
        return 1 if result["target_defect_reproduced"] else 0
    if args.verify:
        result = check_committed_evidence(args.output, args.markdown)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["passed"] else 2
    payload = run_audit(args.output, args.markdown)
    print(json.dumps({"summary": payload["summary"], "disposition": payload["disposition"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

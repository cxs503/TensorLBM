#!/usr/bin/env python3
"""X144: direct SUBOFF checkpoint continuity and configuration audit.

The experiment runs only a tiny CPU case.  It compares a continuous run with
three checkpoint/resume splits, then probes whether the checkpoint signature
canonicalizes the physically equivalent ``outlet_sponge_width=0`` (inherit
``sponge_width``) and explicit ``outlet_sponge_width=sponge_width`` forms.

No physical resistance claim is made.  The audit is about restart correctness
and configuration compatibility for long confirmation runs.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "suboff_experimental_resistance.py"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X144_prereg.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X144_suboff_checkpoint_audit.json"
DEFAULT_MARKDOWN = REPO_ROOT / "docs" / "suboff_accuracy" / "X144_suboff_checkpoint_audit.md"

BASE_ARGS = [
    "--hull-type",
    "bare_hull",
    "--device",
    "cpu",
    "--nx",
    "32",
    "--ny",
    "12",
    "--nz",
    "12",
    "--hull-length",
    "12",
    "--center-x-fraction",
    "0.35",
    "--average-window",
    "40",
    "--report-interval",
    "10",
    "--wall-diagnostic-interval",
    "5",
    "--mass-interval",
    "5",
    "--cv-margin",
    "2",
    "--aux-cv-margins",
    "1,3",
    "--ramp-steps",
    "5",
    "--lattice-speed",
    "0.06",
    "--les-model",
    "smagorinsky",
    "--collision-model",
    "mrt_les",
    "--resolved-reynolds",
    "1000",
    "--boundary",
    "projected_wall",
    "--sponge-width",
    "2",
    "--sponge-strength",
    "0.2",
    "--sponge-mode",
    "equilibrium_difference",
    "--far-field-mode",
    "non_equilibrium_extrapolation",
    "--surface-force-interval",
    "5",
    "--checkpoint-interval",
    "1000",
]

VOLATILE_KEYS = {"elapsed_s", "checkpoint_path", "resumed_from_step", "steps_requested"}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _float_bits(value: float) -> str:
    return struct.pack("!d", value).hex()


def _strict_compare(left: Any, right: Any, path: str = "$") -> dict[str, Any]:
    """Type-strict, bitwise comparison with a compact mismatch record."""

    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (torch.is_tensor(left) and torch.is_tensor(right)):
            return {
                "equal": False,
                "max_abs_diff": None,
                "n_mismatches": 1,
                "first_mismatch": f"{path}: tensor/non-tensor",
            }
        same_layout = left.dtype == right.dtype and left.shape == right.shape
        equal = bool(same_layout and torch.equal(left, right))
        max_diff = None
        if same_layout and left.numel():
            delta = (left.to(torch.float64) - right.to(torch.float64)).abs()
            if bool(torch.isfinite(delta).all()):
                max_diff = float(delta.max().item())
        return {
            "equal": equal,
            "max_abs_diff": max_diff,
            "n_mismatches": 0 if equal else 1,
            "first_mismatch": None if equal else f"{path}: tensor mismatch",
        }

    if type(left) is not type(right):
        return {
            "equal": False,
            "max_abs_diff": None,
            "n_mismatches": 1,
            "first_mismatch": f"{path}: type {type(left).__name__}/{type(right).__name__}",
        }

    if isinstance(left, dict):
        mismatches: list[str] = []
        max_diff = 0.0
        if set(left) != set(right):
            mismatches.append(f"{path}: key set")
        for key in sorted(set(left) & set(right), key=str):
            result = _strict_compare(left[key], right[key], f"{path}.{key}")
            mismatches.extend([result["first_mismatch"]] if result["first_mismatch"] else [])
            if result["max_abs_diff"] is not None:
                max_diff = max(max_diff, float(result["max_abs_diff"]))
        return {
            "equal": not mismatches,
            "max_abs_diff": max_diff,
            "n_mismatches": len(mismatches),
            "first_mismatch": mismatches[0] if mismatches else None,
        }

    if isinstance(left, (list, tuple)):
        mismatches = []
        max_diff = 0.0
        if len(left) != len(right):
            mismatches.append(f"{path}: length {len(left)}/{len(right)}")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            result = _strict_compare(left_item, right_item, f"{path}[{index}]")
            mismatches.extend([result["first_mismatch"]] if result["first_mismatch"] else [])
            if result["max_abs_diff"] is not None:
                max_diff = max(max_diff, float(result["max_abs_diff"]))
        return {
            "equal": not mismatches,
            "max_abs_diff": max_diff,
            "n_mismatches": len(mismatches),
            "first_mismatch": mismatches[0] if mismatches else None,
        }

    if isinstance(left, float):
        equal = _float_bits(left) == _float_bits(right)
        max_diff = abs(left - right)
        if not math.isfinite(max_diff):
            max_diff = None
        return {
            "equal": equal,
            "max_abs_diff": max_diff,
            "n_mismatches": 0 if equal else 1,
            "first_mismatch": None if equal else f"{path}: float bits",
        }

    equal = left == right
    return {
        "equal": bool(equal),
        "max_abs_diff": 0.0 if equal else None,
        "n_mismatches": 0 if equal else 1,
        "first_mismatch": None if equal else f"{path}: value",
    }


def _without_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_volatile(item)
            for key, item in value.items()
            if key not in VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_without_volatile(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_without_volatile(item) for item in value)
    return value


def canonical_checkpoint_signature(signature: dict[str, Any]) -> dict[str, Any]:
    """Return the physics signature with the effective outlet sponge width."""

    if not isinstance(signature, dict):
        raise ValueError("checkpoint signature must be a mapping")
    missing = {"sponge_width", "outlet_sponge_width"} - set(signature)
    if missing:
        raise ValueError(f"checkpoint signature missing keys: {sorted(missing)}")
    sponge_width = signature["sponge_width"]
    outlet_width = signature["outlet_sponge_width"]
    for name, value in (("sponge_width", sponge_width), ("outlet_sponge_width", outlet_width)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    canonical = copy.deepcopy(signature)
    canonical["outlet_sponge_width"] = outlet_width or sponge_width
    return canonical


def strict_resume_allowed(stored: dict[str, Any], requested: dict[str, Any]) -> dict[str, Any]:
    """Strict reference gate: canonicalize, then compare types and values."""

    try:
        left = canonical_checkpoint_signature(stored)
        right = canonical_checkpoint_signature(requested)
    except ValueError as exc:
        return {"allowed": False, "reason": str(exc), "comparison": None}
    comparison = _strict_compare(left, right)
    return {
        "allowed": bool(comparison["equal"]),
        "reason": None if comparison["equal"] else comparison["first_mismatch"],
        "comparison": comparison,
    }


def _sanitize_text(text: str, temp_dir: Path) -> str:
    replacements = (
        (str(temp_dir), "<temp>"),
        (str(REPO_ROOT), "<repo>"),
        ("/root/tp-agent", "<agent>"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    text = re.sub(r"\bm\d{5}\b", "<mission>", text)
    text = re.sub(r"\bcj\d+\b", "<job>", text)
    return text


def _display_command(command: Sequence[str], temp_dir: Path) -> list[str]:
    return [
        "python3" if str(item) == sys.executable else _sanitize_text(str(item), temp_dir)
        for item in command
    ]


def _run_process(
    name: str,
    command: Sequence[str],
    temp_dir: Path,
    env: dict[str, str],
    expected_rc: int = 0,
) -> dict[str, Any]:
    started = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(
            list(command),
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=110,
            check=False,
        )
        rc = int(completed.returncode)
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = 124
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    wall_s = time.perf_counter() - started
    log_dir = temp_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / f"{name}.stdout.txt").write_text(stdout, encoding="utf-8")
    (log_dir / f"{name}.stderr.txt").write_text(stderr, encoding="utf-8")
    error_line = ""
    for line in reversed(stderr.splitlines()):
        if line.strip():
            error_line = line.strip()
            break
    return {
        "name": name,
        "command": _display_command(command, temp_dir),
        "rc": rc,
        "expected_rc": expected_rc,
        "expected_rc_observed": rc == expected_rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "error_line": _sanitize_text(error_line, temp_dir)[-500:],
    }


def _command(
    *,
    steps: int,
    checkpoint: Path,
    output: Path,
    outlet_width: int,
    resume: bool,
) -> list[str]:
    command = [
        sys.executable,
        "examples/suboff_experimental_resistance.py",
        *BASE_ARGS,
        "--steps",
        str(steps),
        "--outlet-sponge-width",
        str(outlet_width),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
    ]
    if resume:
        command.append("--resume")
    return command


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def _sponge_mask(outlet_width: int) -> torch.Tensor:
    from tensorlbm.boundary.sponge_layer import build_anisotropic_sponge_sigma_3d

    effective_width = outlet_width or 2
    return build_anisotropic_sponge_sigma_3d(
        (12, 12, 32),
        face_widths={
            "x+": effective_width,
            "y-": 2,
            "y+": 2,
            "z-": 2,
            "z+": 2,
        },
        max_strength=0.2,
        device="cpu",
    )


def _continuity_record(
    name: str,
    continuous_checkpoint: dict[str, Any],
    split_checkpoint: dict[str, Any],
    continuous_output: dict[str, Any],
    split_output: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_comparison = _strict_compare(
        _without_volatile(continuous_checkpoint),
        _without_volatile(split_checkpoint),
    )
    output_comparison = _strict_compare(
        _without_volatile(continuous_output),
        _without_volatile(split_output),
    )
    return {
        "name": name,
        "checkpoint_bitwise_equal": bool(checkpoint_comparison["equal"]),
        "checkpoint_max_abs_diff": checkpoint_comparison["max_abs_diff"],
        "checkpoint_first_mismatch": checkpoint_comparison["first_mismatch"],
        "output_bitwise_equal": bool(output_comparison["equal"]),
        "output_max_abs_diff": output_comparison["max_abs_diff"],
        "output_first_mismatch": output_comparison["first_mismatch"],
        "bitwise_equal": bool(
            checkpoint_comparison["equal"] and output_comparison["equal"]
        ),
    }


def run_audit(output_path: Path, markdown_path: Path) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="x144_suboff_") as temp_name:
        temp_dir = Path(temp_name)
        continuous_dir = temp_dir / "continuous"
        continuous_dir.mkdir()
        continuous_checkpoint_path = continuous_dir / "state.pt"
        continuous_output_path = continuous_dir / "result.json"
        runs.append(
            _run_process(
                "continuous_40",
                _command(
                    steps=40,
                    checkpoint=continuous_checkpoint_path,
                    output=continuous_output_path,
                    outlet_width=0,
                    resume=False,
                ),
                temp_dir,
                env,
            )
        )
        if runs[-1]["rc"] != 0:
            raise RuntimeError("continuous control failed; see run record")

        continuous_checkpoint = _load_checkpoint(continuous_checkpoint_path)
        continuous_output = _load_json(continuous_output_path)
        continuity = []
        for split in (7, 13, 20):
            split_dir = temp_dir / f"split_{split}"
            split_dir.mkdir()
            checkpoint_path = split_dir / "state.pt"
            first_output = split_dir / "first.json"
            final_output = split_dir / "final.json"
            runs.append(
                _run_process(
                    f"split_{split}_first",
                    _command(
                        steps=split,
                        checkpoint=checkpoint_path,
                        output=first_output,
                        outlet_width=0,
                        resume=False,
                    ),
                    temp_dir,
                    env,
                )
            )
            if runs[-1]["rc"] != 0:
                raise RuntimeError(f"split {split} first segment failed")
            runs.append(
                _run_process(
                    f"split_{split}_resume",
                    _command(
                        steps=40,
                        checkpoint=checkpoint_path,
                        output=final_output,
                        outlet_width=0,
                        resume=True,
                    ),
                    temp_dir,
                    env,
                )
            )
            if runs[-1]["rc"] != 0:
                raise RuntimeError(f"split {split} resume failed")
            continuity.append(
                _continuity_record(
                    f"continuous_40_vs_{split}_plus_{40 - split}",
                    continuous_checkpoint,
                    _load_checkpoint(checkpoint_path),
                    continuous_output,
                    _load_json(final_output),
                )
            )

        equivalent_dir = temp_dir / "equivalent"
        equivalent_dir.mkdir()
        equivalent_checkpoint_path = equivalent_dir / "state.pt"
        runs.append(
            _run_process(
                "equivalent_first_20",
                _command(
                    steps=20,
                    checkpoint=equivalent_checkpoint_path,
                    output=equivalent_dir / "first.json",
                    outlet_width=0,
                    resume=False,
                ),
                temp_dir,
                env,
            )
        )
        if runs[-1]["rc"] != 0:
            raise RuntimeError("equivalent-config control segment failed")
        stored_checkpoint = _load_checkpoint(equivalent_checkpoint_path)
        stored_signature = stored_checkpoint["configuration"]

        runs.append(
            _run_process(
                "equivalent_0_to_2_resume_attempt",
                _command(
                    steps=40,
                    checkpoint=equivalent_checkpoint_path,
                    output=equivalent_dir / "equivalent.json",
                    outlet_width=2,
                    resume=True,
                ),
                temp_dir,
                env,
                expected_rc=1,
            )
        )
        runs.append(
            _run_process(
                "mismatch_0_to_4_resume_attempt",
                _command(
                    steps=40,
                    checkpoint=equivalent_checkpoint_path,
                    output=equivalent_dir / "mismatch.json",
                    outlet_width=4,
                    resume=True,
                ),
                temp_dir,
                env,
                expected_rc=1,
            )
        )

        requested_equivalent = copy.deepcopy(stored_signature)
        requested_equivalent["outlet_sponge_width"] = 2
        requested_mismatch = copy.deepcopy(stored_signature)
        requested_mismatch["outlet_sponge_width"] = 4
        existing_equivalent = bool(stored_signature == requested_equivalent)
        existing_mismatch = bool(stored_signature == requested_mismatch)
        strict_equivalent = strict_resume_allowed(stored_signature, requested_equivalent)
        strict_mismatch = strict_resume_allowed(stored_signature, requested_mismatch)
        sponge_equivalent = _strict_compare(_sponge_mask(0), _sponge_mask(2))
        sponge_mismatch = _strict_compare(_sponge_mask(0), _sponge_mask(4))

    n_equal = sum(item["bitwise_equal"] for item in continuity)
    summary = {
        "n_continuity_cases": len(continuity),
        "n_bitwise_equal": n_equal,
        "max_checkpoint_abs_diff": max(
            (item["checkpoint_max_abs_diff"] or 0.0 for item in continuity),
            default=0.0,
        ),
        "max_output_abs_diff": max(
            (item["output_max_abs_diff"] or 0.0 for item in continuity),
            default=0.0,
        ),
        "n_equivalent_false_rejections": int(not existing_equivalent),
        "n_true_mismatch_false_accepts": int(existing_mismatch),
        "strict_guard_equivalent_accept": bool(strict_equivalent["allowed"]),
        "strict_guard_mismatch_reject": bool(not strict_mismatch["allowed"]),
        "equivalent_sponge_masks_bitwise_equal": bool(sponge_equivalent["equal"]),
        "mismatch_sponge_masks_bitwise_equal": bool(sponge_mismatch["equal"]),
        "local_processes": len(runs),
        "local_solver_steps": 40 + (7 + 40) + (13 + 40) + (20 + 40) + 20,
        "remote_jobs": 0,
        "node_hours": 0.0,
        "sum_process_wall_s": sum(item["wall_s"] for item in runs),
    }
    source_paths = [
        EXAMPLE,
        REPO_ROOT / "src" / "tensorlbm" / "boundary" / "sponge_layer.py",
        Path(__file__).resolve(),
        PREREG,
    ]
    payload = {
        "schema": "suboff-accuracy/x144/direct-checkpoint-audit/v1",
        "generated_at": _utc_now(),
        "git_commit": _git_commit(),
        "scope": {
            "purpose": "restart continuity and checkpoint configuration compatibility",
            "physical_C_T_claim": False,
            "boundary_tested": "projected_wall",
            "grid_shape_zyx": [12, 12, 32],
            "hull_length_lu": 12,
            "steps": 40,
            "split_steps": [7, 13, 20],
            "remote_jobs": 0,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "cpu",
            "thread_env": {
                "OMP_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
                "OPENBLAS_NUM_THREADS": 1,
            },
        },
        "source_files": {
            str(path.relative_to(REPO_ROOT)): _sha256_file(path) for path in source_paths
        },
        "runs": runs,
        "continuity": continuity,
        "configuration_probe": {
            "stored_outlet_sponge_width": stored_signature["outlet_sponge_width"],
            "stored_sponge_width": stored_signature["sponge_width"],
            "equivalent_requested_outlet_sponge_width": 2,
            "mismatch_requested_outlet_sponge_width": 4,
            "existing_guard_equivalent_allowed": existing_equivalent,
            "existing_guard_mismatch_allowed": existing_mismatch,
            "strict_guard_equivalent": strict_equivalent,
            "strict_guard_mismatch": strict_mismatch,
            "equivalent_sponge_mask_comparison": sponge_equivalent,
            "mismatch_sponge_mask_comparison": sponge_mismatch,
        },
        "findings": [
            {
                "id": "X144-F1",
                "severity": "medium",
                "likelihood": "high_when_default_and_explicit_forms_are_mixed",
                "scope": "direct SUBOFF checkpoint resume",
                "finding": "The checkpoint signature stores raw outlet_sponge_width although runtime uses outlet_sponge_width or sponge_width; physically equivalent 0 and 2 are rejected.",
                "evidence": [
                    "examples/suboff_experimental_resistance.py:367",
                    "examples/suboff_experimental_resistance.py:489",
                    "examples/suboff_experimental_resistance.py:517-518",
                ],
                "reproduction": "resume a step-20 checkpoint written with --sponge-width 2 --outlet-sponge-width 0 using --outlet-sponge-width 2",
                "remediation": "canonicalize outlet_sponge_width to outlet_sponge_width or sponge_width before signature comparison; retain strict type/key checks",
            },
            {
                "id": "X144-F2",
                "severity": "info",
                "likelihood": "observed",
                "scope": "projected_wall direct solver only",
                "finding": "Same-configuration continuous and split runs are bitwise identical for all saved tensors and non-volatile result fields.",
                "evidence": [f"{n_equal}/{len(continuity)} continuity cases bitwise equal"],
                "remediation": "keep the split-run regression as a release gate",
            },
        ],
        "summary": summary,
        "checks_not_run": [
            "BFL wall-model checkpoint continuity; a separate 40-step pilot failed before final checkpoint serialization with TypeError: Object of type Tensor is not JSON serializable",
            "GPU or remote-node checkpoint continuity",
            "physical C_T accuracy or stationarity; this is a software restart audit",
            "independent human or different-model review",
        ],
        "independence_limitations": [
            "The audit script and tests were authored in the same session as the experiment.",
            "No different-model or human independent reproduction has been performed.",
        ],
        "overstated_claims": [
            "No claim is made that projected_wall micro-case continuity establishes production BFL or physical accuracy.",
        ],
        "disposition": "request_changes_to_checkpoint_signature_canonicalization",
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X144 — direct SUBOFF checkpoint continuity and configuration audit",
        "",
        "## 1. Case and contract",
        "",
        "This is a software-restart audit, not a physical resistance validation. The frozen contract is: a continuous 40-step direct SUBOFF run must match checkpoint/resume splits at steps 7, 13, and 20 bitwise; physically equivalent outlet-sponge settings must not be rejected; a real mismatch must be rejected.",
        "",
        f"- Grid: `{payload['scope']['grid_shape_zyx']}` (z, y, x), hull length 12 lu.",
        f"- Boundary tested: `{payload['scope']['boundary_tested']}`; 40 steps; CPU micro-case.",
        "- Reference claim: none for physical C_T; metrics are state continuity and configuration gating.",
        "",
        "## 2. Method",
        "",
        "The audit runs the checked-in direct example in fresh subprocesses, saves the v4 checkpoint, resumes in a second process, and recursively compares every saved tensor with dtype/layout and bitwise checks. Volatile timing/path fields are removed before comparison. A strict reference guard canonicalizes the effective outlet sponge width and then applies type-strict comparison.",
        "",
        "## 3. Results",
        "",
        "| Continuity case | Checkpoint bitwise | Output bitwise | Max abs diff |",
        "|---|---:|---:|---:|",
    ]
    for item in payload["continuity"]:
        lines.append(
            f"| {item['name']} | {item['checkpoint_bitwise_equal']} | "
            f"{item['output_bitwise_equal']} | {item['checkpoint_max_abs_diff']} |"
        )
    probe = payload["configuration_probe"]
    lines.extend(
        [
            "",
            "| Configuration probe | Existing guard | Strict guard | Physical mask relation |",
            "|---|---|---|---|",
            f"| outlet 0 → 2 (equivalent) | allowed={probe['existing_guard_equivalent_allowed']} | allowed={probe['strict_guard_equivalent']['allowed']} | bitwise_equal={probe['equivalent_sponge_mask_comparison']['equal']} |",
            f"| outlet 0 → 4 (mismatch) | allowed={probe['existing_guard_mismatch_allowed']} | allowed={probe['strict_guard_mismatch']['allowed']} | bitwise_equal={probe['mismatch_sponge_mask_comparison']['equal']} |",
            "",
            f"Summary: {summary['n_bitwise_equal']}/{summary['n_continuity_cases']} continuity cases bitwise equal; "
            f"{summary['n_equivalent_false_rejections']} equivalent false rejection; "
            f"{summary['n_true_mismatch_false_accepts']} true-mismatch false accepts.",
            "",
            "## 4. Findings and disposition",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']})** — {finding['finding']} "
            f"Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            f"Disposition: **{payload['disposition']}**.",
            "",
            "## 5. Limitations and checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(
        [
            "",
            "## 6. Error judgment",
            "",
            "No experimental C_T reference is applicable. The acceptance quantities are exact software invariants: zero state difference for same-configuration restarts, acceptance of the physically equivalent 0/2 configuration, and rejection of the physically different 0/4 configuration. The 0/2 false rejection is a confirmed defect; the continuity result is limited to the tested projected-wall micro-case.",
            "",
        ]
    )
    return "\n".join(lines)


def check_evidence(output_path: Path, markdown_path: Path) -> dict[str, Any]:
    payload = _load_json(output_path)
    summary = payload["summary"]
    source_ok = all(
        _sha256_file(REPO_ROOT / relative) == expected
        for relative, expected in payload["source_files"].items()
    )
    invariants = {
        "source_hashes_match": source_ok,
        "three_continuity_cases": summary["n_continuity_cases"] == 3,
        "three_bitwise_equal": summary["n_bitwise_equal"] == 3,
        "zero_checkpoint_difference": summary["max_checkpoint_abs_diff"] == 0.0,
        "zero_output_difference": summary["max_output_abs_diff"] == 0.0,
        "one_equivalent_false_rejection": summary["n_equivalent_false_rejections"] == 1,
        "zero_mismatch_false_accepts": summary["n_true_mismatch_false_accepts"] == 0,
        "strict_guard_accepts_equivalent": summary["strict_guard_equivalent_accept"],
        "strict_guard_rejects_mismatch": summary["strict_guard_mismatch_reject"],
        "equivalent_masks_equal": summary["equivalent_sponge_masks_bitwise_equal"],
        "mismatch_masks_differ": not summary["mismatch_sponge_masks_bitwise_equal"],
        "all_run_return_codes_expected": all(
            item["expected_rc_observed"] for item in payload["runs"]
        ),
        "markdown_present": markdown_path.is_file(),
    }
    return {"passed": all(invariants.values()), "checks": invariants}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_evidence(args.output, args.markdown)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["passed"] else 1
    payload = run_audit(args.output, args.markdown)
    print(
        json.dumps(
            {
                "summary": payload["summary"],
                "disposition": payload["disposition"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

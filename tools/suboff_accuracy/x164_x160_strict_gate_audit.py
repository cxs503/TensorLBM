"""X164 adversarial audit of the X160 strict gate for the X158 artifact.

The audit is static and deterministic.  It does not run a solver.  It probes
whether X160 binds the preregistration semantics and whether the stationarity
summary is computed on the declared post-warmup sampling window.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x160_x158_strict_gate_audit as x160  # noqa: E402

TARGET_TOOL_REL = Path("tools/suboff_accuracy/x160_x158_strict_gate_audit.py")
TARGET_PREREG_REL = Path("docs/suboff_accuracy/X160_prereg.json")
TARGET_EVIDENCE_REL = x160.EVIDENCE_REL
TARGET_MARKDOWN_REL = x160.MARKDOWN_REL
PREREG_REL = Path("docs/suboff_accuracy/X164_prereg.json")
EVIDENCE_REL = Path("docs/suboff_accuracy/X164_x160_strict_gate_audit.json")
MARKDOWN_REL = Path("docs/suboff_accuracy/X164_x160_strict_gate_audit.md")
SCHEMA = "suboff-accuracy-x164-x160-strict-gate-audit/v1"
EXPECTED_TARGET_COMMIT = "36cef0380f6886be3e9cc5ceec9d889445ac4bd5"

PREREG_MUTATIONS = (
    "prereg_wrong_lane",
    "prereg_wrong_kind_target",
    "prereg_empty_hypothesis",
    "prereg_missing_prediction_fields",
    "prereg_non_utc_created_at",
)
STATIONARITY_MUTATIONS = ("warmup_600_full_series_stationarity",)
MUTATION_NAMES = PREREG_MUTATIONS + STATIONARITY_MUTATIONS
LEGAL_CONTROLS = (
    "repaired_prereg_regenerated_evidence",
    "prereg_key_reorder",
    "prereg_extra_metadata",
    "window_repaired_artifact_metadata",
)


def load_json_strict(path: Path) -> Any:
    return x160.load_json_strict(path)


def sha256_file(path: Path) -> str:
    return x160.sha256_file(path)


def _is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == dt.timedelta(0)


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _expected_manifests() -> tuple[dict[str, Any], list[str], dict[str, int]]:
    mutation_manifest = {
        "artifact": list(x160.ARTIFACT_MUTATIONS),
        "evidence": list(x160.EVIDENCE_MUTATIONS),
    }
    legal_controls = list(x160.LEGAL_CONTROLS)
    thresholds = {
        "x158_false_accept_count": len(x160.ARTIFACT_MUTATIONS) + len(x160.EVIDENCE_MUTATIONS),
        "x160_strict_rejection_count": len(x160.ARTIFACT_MUTATIONS) + len(x160.EVIDENCE_MUTATIONS),
        "x160_legal_control_accept_count": len(x160.LEGAL_CONTROLS),
        "minimum_pytest_passed": 40,
    }
    return mutation_manifest, legal_controls, thresholds


def repaired_prereg() -> dict[str, Any]:
    """Return a semantically repaired X158 preregistration used as a control."""
    prereg = copy.deepcopy(load_json_strict(REPO_ROOT / TARGET_PREREG_REL))
    mutation_manifest, legal_controls, thresholds = _expected_manifests()
    prereg.update(
        {
            "lane": "X160",
            "kind": "audit",
            "target": "X158",
            "target_commit": EXPECTED_TARGET_COMMIT,
            "hypothesis": (
                "X158 strict artifact and evidence gate fails open on warmup-window, "
                "anchor, count-type, and source-commit contracts; 13/13 predeclared "
                "mutations are false-accepted and the independent gate rejects 13/13."
            ),
            "predicted_sign": "X158 accepts all invalid mutations; X160 rejects all of them.",
            "predicted_magnitude": (
                "n_invalid_mutations=13; n_x158_false_accept=13; "
                "n_x160_strict_rejection=13; n_legal_controls=4; "
                "n_x160_legal_controls_accepted=4"
            ),
            "distinguishing_experiment": (
                "Apply one contract mutation at a time to the pinned S0-A5 artifact "
                "and compare X158 validation with the independent X160 gate."
            ),
            "falsification_condition": (
                "Reject the hypothesis if X158 rejects any declared mutation, if X160 "
                "accepts any declared mutation, or if X160 rejects a legal control."
            ),
            "planned_runs": [
                "local static audit of committed X158 artifact and evidence",
                "pytest mutation campaign; no solver or remote run",
            ],
            "mutation_manifest": mutation_manifest,
            "legal_control_manifest": legal_controls,
            "thresholds": thresholds,
            "updates": [],
        }
    )
    return prereg


def validate_prereg(prereg: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(prereg, dict):
        return ["preregistration must be an object"]
    if prereg.get("lane") != "X160":
        errors.append("preregistration lane must be X160")
    if prereg.get("kind") != "audit":
        errors.append("preregistration kind must be audit")
    if prereg.get("target") != "X158":
        errors.append("preregistration target must be X158")
    if prereg.get("target_commit") != EXPECTED_TARGET_COMMIT:
        errors.append("preregistration target commit mismatch")
    if not _nonempty_text(prereg.get("hypothesis")) or "X158" not in prereg["hypothesis"]:
        errors.append("preregistration hypothesis must explicitly concern X158")
    for key in (
        "predicted_sign",
        "predicted_magnitude",
        "distinguishing_experiment",
    ):
        if not _nonempty_text(prereg.get(key)):
            errors.append(f"preregistration {key} must be non-empty text")
    falsification = prereg.get("falsification_condition")
    if not (_nonempty_text(falsification) or (
        isinstance(falsification, list) and falsification and all(_nonempty_text(v) for v in falsification)
    )):
        errors.append("preregistration falsification_condition is required")
    runs = prereg.get("planned_runs")
    if not (isinstance(runs, list) and runs and all(_nonempty_text(v) for v in runs)):
        errors.append("preregistration planned_runs must be a non-empty list")
    if not _is_utc_timestamp(prereg.get("created_at")):
        errors.append("preregistration created_at must be UTC")
    mutation_manifest, legal_controls, thresholds = _expected_manifests()
    if prereg.get("mutation_manifest") != mutation_manifest:
        errors.append("preregistration mutation manifest mismatch")
    if prereg.get("legal_control_manifest") != legal_controls:
        errors.append("preregistration legal-control manifest mismatch")
    if prereg.get("thresholds") != thresholds:
        errors.append("preregistration thresholds mismatch")
    return errors



def validate_x164_prereg(prereg: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(prereg, dict):
        return ["X164 preregistration must be an object"]
    if prereg.get("lane") != "X164":
        errors.append("X164 preregistration lane must be X164")
    if prereg.get("kind") != "audit":
        errors.append("X164 preregistration kind must be audit")
    if prereg.get("target") != "X160 strict artifact and evidence gate for X158":
        errors.append("X164 preregistration target mismatch")
    if not _nonempty_text(prereg.get("hypothesis")):
        errors.append("X164 preregistration hypothesis is required")
    if not _nonempty_text(prereg.get("predicted_sign")):
        errors.append("X164 preregistration predicted_sign is required")
    magnitude = prereg.get("predicted_magnitude")
    if not (isinstance(magnitude, dict) and magnitude):
        errors.append("X164 preregistration predicted_magnitude is required")
    if not _nonempty_text(prereg.get("distinguishing_experiment")):
        errors.append("X164 preregistration distinguishing_experiment is required")
    if not prereg.get("falsification_condition"):
        errors.append("X164 preregistration falsification_condition is required")
    if not (isinstance(prereg.get("planned_runs"), list) and prereg["planned_runs"]):
        errors.append("X164 preregistration planned_runs are required")
    if not _is_utc_timestamp(prereg.get("created_at")):
        errors.append("X164 preregistration created_at must be UTC")
    return errors

def apply_prereg_mutation(prereg: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(prereg)
    if name == "prereg_wrong_lane":
        mutated["lane"] = "X999"
    elif name == "prereg_wrong_kind_target":
        mutated["kind"] = "hypothesis"
        mutated["target"] = "X157"
    elif name == "prereg_empty_hypothesis":
        mutated["hypothesis"] = ""
    elif name == "prereg_missing_prediction_fields":
        for key in (
            "predicted_sign",
            "predicted_magnitude",
            "distinguishing_experiment",
            "falsification_condition",
            "planned_runs",
        ):
            mutated.pop(key, None)
    elif name == "prereg_non_utc_created_at":
        mutated["created_at"] = "yesterday"
    else:
        raise ValueError(f"unknown preregistration mutation: {name}")
    return mutated


def _temporary_repo(prereg: dict[str, Any]) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="x164_audit_"))
    x160._copy_reference_inputs(REPO_ROOT, temporary)
    prereg_path = temporary / TARGET_PREREG_REL
    prereg_path.parent.mkdir(parents=True, exist_ok=True)
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return temporary


def strict_check_evidence(repo_root: Path) -> list[str]:
    root = Path(repo_root)
    errors = validate_prereg(load_json_strict(root / TARGET_PREREG_REL))
    if not x160.check_evidence(root):
        errors.append("X160 committed evidence does not reproduce")
    return errors


def run_prereg_mutation(name: str) -> dict[str, Any]:
    prereg = apply_prereg_mutation(repaired_prereg(), name)
    temporary = _temporary_repo(prereg)
    try:
        x160.write_evidence(temporary)
        x160_accepted = x160.check_evidence(temporary)
        strict_errors = strict_check_evidence(temporary)
        return {
            "mutation": name,
            "x160_accepted": x160_accepted,
            "x164_rejected": bool(strict_errors),
            "x164_errors": strict_errors,
        }
    finally:
        shutil.rmtree(temporary)


def _reorder_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reorder_json(value[key]) for key in sorted(value, reverse=True)}
    if isinstance(value, list):
        return [_reorder_json(item) for item in value]
    return value


def run_prereg_legal_control(name: str) -> dict[str, Any]:
    prereg = repaired_prereg()
    if name == "prereg_key_reorder":
        prereg = _reorder_json(prereg)
    elif name == "prereg_extra_metadata":
        prereg["audit_note"] = "harmless preregistration metadata"
    elif name != "repaired_prereg_regenerated_evidence":
        raise ValueError(f"unknown preregistration legal control: {name}")
    temporary = _temporary_repo(prereg)
    try:
        x160.write_evidence(temporary)
        x160_accepted = x160.check_evidence(temporary)
        strict_errors = strict_check_evidence(temporary)
        return {
            "control": name,
            "x160_accepted": x160_accepted,
            "x164_accepted": not strict_errors,
            "x164_errors": strict_errors,
        }
    finally:
        shutil.rmtree(temporary)


def strict_validate_artifact(artifact: dict[str, Any], repo_root: Path | None = None) -> list[str]:
    """Validate all X160 contracts and bind stationarity to the sampling window."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        rows = x160._validate_series(artifact)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return [str(exc)]

    # X160 remains the authority for every non-stationarity contract.  Supply a
    # full-series stationarity shadow only to reach its independent checks.
    shadow = copy.deepcopy(artifact)
    shadow_stationarity = x160._expected_stationarity(rows)
    shadow_stationarity["block_means"] = list(shadow_stationarity["block_means"])
    shadow["result"]["drag_stationarity"] = shadow_stationarity
    errors = x160.strict_validate_artifact(shadow, root)
    if errors:
        return errors

    meta = artifact["benchmark_meta"]
    window_start = meta.get("window_start_steps")
    warmup = meta.get("warmup_steps")
    if type(window_start) is not int or type(warmup) is not int:
        return errors + ["sampling window metadata must be strict integers"]
    effective_warmup = max(window_start, warmup)
    post = rows[effective_warmup:]
    if not post:
        return errors + ["post-warmup sampling window is empty"]
    if len(post) / len(rows) < 0.2:
        errors.append("post-warmup sampling window is below 20% of the series")
    expected = x160._expected_stationarity(post)
    x160._validate_stationarity(artifact["result"].get("drag_stationarity"), expected, errors)
    return errors


def window_repaired_artifact(base: dict[str, Any]) -> dict[str, Any]:
    control = copy.deepcopy(base)
    rows = x160._validate_series(control)
    meta = control["benchmark_meta"]
    effective_warmup = max(meta["window_start_steps"], meta["warmup_steps"])
    stationarity = x160._expected_stationarity(rows[effective_warmup:])
    stationarity["block_means"] = list(stationarity["block_means"])
    control["result"]["drag_stationarity"] = stationarity
    return control


def run_stationarity_mutation() -> dict[str, Any]:
    original = load_json_strict(REPO_ROOT / x160.ARTIFACT_REL)
    base = x160.normalized_control(original, REPO_ROOT)
    mutated = copy.deepcopy(base)
    rows = x160._validate_series(mutated)
    mutated["benchmark_meta"]["window_start_steps"] = 600
    mutated["benchmark_meta"]["warmup_steps"] = 600
    mutated["configuration"]["warmup_steps"] = 600
    stationarity = x160._expected_stationarity(rows)
    stationarity["block_means"] = list(stationarity["block_means"])
    mutated["result"]["drag_stationarity"] = stationarity
    x160_errors = x160.strict_validate_artifact(mutated, REPO_ROOT)
    x164_errors = strict_validate_artifact(mutated, REPO_ROOT)
    return {
        "mutation": STATIONARITY_MUTATIONS[0],
        "x160_accepted": not x160_errors,
        "x160_errors": x160_errors,
        "x164_rejected": bool(x164_errors),
        "x164_errors": x164_errors,
        "declared_warmup_steps": 600,
        "series_samples": len(rows),
        "stationarity_sample_count": mutated["result"]["drag_stationarity"]["sample_count"],
    }


def run_artifact_legal_control() -> dict[str, Any]:
    original = load_json_strict(REPO_ROOT / x160.ARTIFACT_REL)
    base = x160.normalized_control(original, REPO_ROOT)
    control = window_repaired_artifact(base)
    control["audit_note"] = "harmless top-level metadata"
    errors = strict_validate_artifact(control, REPO_ROOT)
    return {
        "control": LEGAL_CONTROLS[-1],
        "x164_accepted": not errors,
        "x164_errors": errors,
        "stationarity_sample_count": control["result"]["drag_stationarity"]["sample_count"],
    }


def target_reproduction() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(TARGET_TOOL_REL), "--check-evidence"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    saved = load_json_strict(REPO_ROOT / TARGET_EVIDENCE_REL)
    current_hash = sha256_file(REPO_ROOT / TARGET_PREREG_REL)
    recorded_hash = saved.get("prereg", {}).get("sha256")
    return {
        "command": "python3 tools/suboff_accuracy/x160_x158_strict_gate_audit.py --check-evidence",
        "return_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "recorded_prereg_sha256": recorded_hash,
        "current_prereg_sha256": current_hash,
        "prereg_hash_matches": recorded_hash == current_hash,
    }


def build_payload() -> dict[str, Any]:
    prereg_mutations = [run_prereg_mutation(name) for name in PREREG_MUTATIONS]
    stationarity_mutation = run_stationarity_mutation()
    prereg_controls = [run_prereg_legal_control(name) for name in LEGAL_CONTROLS[:-1]]
    artifact_control = run_artifact_legal_control()
    mutations = prereg_mutations + [stationarity_mutation]
    controls = prereg_controls + [artifact_control]
    false_accepts = sum(bool(row["x160_accepted"]) for row in mutations)
    strict_rejections = sum(bool(row["x164_rejected"]) for row in mutations)
    controls_accepted = sum(bool(row["x164_accepted"]) for row in controls)
    reproduction = target_reproduction()
    return {
        "schema": SCHEMA,
        "lane": "X164",
        "prereg": {
            "path": PREREG_REL.as_posix(),
            "sha256": sha256_file(REPO_ROOT / PREREG_REL),
        },
        "target": {
            "path": TARGET_TOOL_REL.as_posix(),
            "commit": EXPECTED_TARGET_COMMIT,
            "sha256": sha256_file(REPO_ROOT / TARGET_TOOL_REL),
            "prereg_path": TARGET_PREREG_REL.as_posix(),
            "prereg_sha256": sha256_file(REPO_ROOT / TARGET_PREREG_REL),
        },
        "scope": {
            "static_audit_only": True,
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "engineering_acceptance_claim": False,
        },
        "target_reproduction": reproduction,
        "mutations": mutations,
        "controls": controls,
        "summary": {
            "n_mutations": len(mutations),
            "n_x160_false_accept": false_accepts,
            "n_x164_strict_rejection": strict_rejections,
            "n_controls": len(controls),
            "n_x164_control_accept": controls_accepted,
            "defect_reproduced": (
                reproduction["return_code"] == 1
                and not reproduction["prereg_hash_matches"]
                and false_accepts == len(mutations)
                and strict_rejections == len(mutations)
                and controls_accepted == len(controls)
            ),
        },
        "findings": [
            {
                "id": "X164-F1",
                "severity": "high",
                "finding": (
                    "X160 committed evidence is stale: --check-evidence returns rc=1 "
                    "because the recorded preregistration hash differs from the current file."
                ),
                "remediation": "Regenerate evidence only after freezing and semantically validating the preregistration.",
            },
            {
                "id": "X164-F2",
                "severity": "high",
                "finding": (
                    "X160 binds only the preregistration file hash. After evidence regeneration, "
                    "wrong lane, wrong audit target, empty hypothesis, missing prediction fields, "
                    "and non-UTC timestamps are all accepted."
                ),
                "remediation": "Validate lane, kind, target, target commit, prediction fields, manifests, thresholds, and UTC time before reproduction.",
            },
            {
                "id": "X164-F3",
                "severity": "high",
                "finding": (
                    "X160 validates stationarity against the full 1200-sample series while accepting "
                    "warmup_steps=600. The declared post-warmup window has 600 samples, so the "
                    "accepted summary is not the summary of the declared sampling window."
                ),
                "remediation": "Recompute and compare stationarity on rows[max(window_start,warmup):] and require at least 20% of the series.",
            },
        ],
        "checks_not_run": [
            "No solver step, new force history, remote job, GPU job, grid study, or experimental-anchor comparison was performed.",
            "No concurrency, permission, rollback, resource-exhaustion, full-repository, different-model, or human review was performed.",
            "The audit proves evidence-gate defects only; it does not establish physical C_T accuracy or engineering acceptance.",
        ],
        "overstated_claims": [
            "The six mutations are a predeclared adversarial sample, not a proof that every possible attack is covered.",
            "A strict evidence gate does not establish physical accuracy or engineering acceptance.",
        ],
        "disposition": "REQUEST_CHANGES to X160 preregistration semantics and stationarity-window binding before reuse in SP1; pending independent review. Status: 待独立复核.",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    reproduction = payload["target_reproduction"]
    lines = [
        "# X164 — adversarial audit of the X160 strict gate for X158",
        "",
        "## 1. Case and contract",
        "",
        "The target is the committed X160 audit gate for the X158 S0-A5 artifact. The frozen contract requires a lane/target-qualified preregistration, reproducible evidence, and stationarity computed on the declared post-warmup window. No solver is run.",
        "",
        "## 2. Method",
        "",
        "The audit reconstructs the X160 execution path, reproduces its committed evidence check, applies five single-field preregistration mutations in temporary archives, regenerates evidence through the real X160 writer, and compares X160 with the X164 semantic gate. A separate artifact probe keeps warmup=600 but supplies full-series stationarity. Legal controls vary only ordering, harmless metadata, or the corrected sampling window.",
        "",
        "## 3. Results",
        "",
        f"- X160 `--check-evidence`: rc **{reproduction['return_code']}**; prereg hash match **{str(reproduction['prereg_hash_matches']).lower()}**.",
        f"- X160 false accepts: **{summary['n_x160_false_accept']}/{summary['n_mutations']}**.",
        f"- X164 strict rejections: **{summary['n_x164_strict_rejection']}/{summary['n_mutations']}**.",
        f"- X164 legal controls accepted: **{summary['n_x164_control_accept']}/{summary['n_controls']}**.",
        "",
        "| mutation | X160 accepted | X164 rejected | X164 first error |",
        "|---|---:|---:|---|",
    ]
    for row in payload["mutations"]:
        errors = row.get("x164_errors") or []
        first = errors[0] if errors else ""
        lines.append(f"| `{row['mutation']}` | {str(row['x160_accepted']).lower()} | {str(row['x164_rejected']).lower()} | {first} |")
    lines.extend(["", "| legal control | X164 accepted |", "|---|---:|"])
    for row in payload["controls"]:
        lines.append(f"| `{row['control']}` | {str(row['x164_accepted']).lower()} |")
    stationarity = next(row for row in payload["mutations"] if row["mutation"] == STATIONARITY_MUTATIONS[0])
    lines.extend(
        [
            "",
            f"The stationarity probe declares warmup `{stationarity['declared_warmup_steps']}` but supplies `{stationarity['stationarity_sample_count']}` samples from a `{stationarity['series_samples']}`-sample series.",
            "",
            "## 4. Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.extend([f"### {finding['id']} — {finding['severity']}", "", finding["finding"], "", f"Remediation: {finding['remediation']}", ""])
    lines.extend(["## 5. Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## 6. Error judgment and disposition", ""])
    lines.append("No experimental C_T baseline is used. The answer to whether physical error is below 3% is not evaluated; this audit tests evidence-contract rejection and legal-control acceptance only.")
    lines.extend(["", f"**{payload['disposition']}**", ""])
    return "\n".join(lines)


def write_evidence() -> dict[str, Any]:
    errors = validate_x164_prereg(load_json_strict(REPO_ROOT / PREREG_REL))
    if errors:
        raise RuntimeError("X164 preregistration is invalid: " + "; ".join(errors))
    payload = build_payload()
    (REPO_ROOT / EVIDENCE_REL).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPO_ROOT / MARKDOWN_REL).write_text(render_markdown(payload), encoding="utf-8")
    return payload


def check_evidence() -> bool:
    try:
        saved = load_json_strict(REPO_ROOT / EVIDENCE_REL)
        fresh = build_payload()
        return (
            x160.strict_equal(saved, fresh)
            and (REPO_ROOT / MARKDOWN_REL).read_text(encoding="utf-8") == render_markdown(fresh)
            and not validate_x164_prereg(load_json_strict(REPO_ROOT / PREREG_REL))
            and saved.get("prereg") == {
                "path": PREREG_REL.as_posix(),
                "sha256": sha256_file(REPO_ROOT / PREREG_REL),
            }
        )
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="write audit evidence")
    mode.add_argument("--check", action="store_true", help="validate committed audit evidence")
    mode.add_argument("--check-target", action="store_true", help="exit 1 when the X160 defect is reproduced")
    args = parser.parse_args(argv)
    if args.run:
        payload = write_evidence()
        print(json.dumps({"written": [EVIDENCE_REL.as_posix(), MARKDOWN_REL.as_posix()], "summary": payload["summary"]}, ensure_ascii=False))
        return 0
    if args.check:
        ok = check_evidence()
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    payload = build_payload()
    print(json.dumps({"summary": payload["summary"], "target_reproduction": payload["target_reproduction"]}, ensure_ascii=False))
    return 1 if payload["summary"]["defect_reproduced"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Historical-source provenance gate for the archived T10 AD evidence.

The cumulative T10 gate pins the correct source hashes but verifies them against
the current working tree.  Normal source evolution therefore makes a valid
archived bundle uncheckable.  This gate binds the same 17 source hashes to one
immutable git commit and reports current-tree drift as diagnostics rather than
as an archival failure.

The gate rechecks the archived payload arithmetic and keeps engineering
eligibility closed: no new solver rollout, experimental comparison, or
independent-model engineering verification is performed here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-2048-58"
AUDITED_TASK_KEY = "theme-adapp-1230-0019-40"
PREVIOUS_GATE_PATH = ROOT / "tools" / "theme-adapp-1230-1734-23_t10_provenance_gate.py"
BUNDLE_PATH = ROOT / "docs" / "theme-adapp-1230-1734-23" / "bundle.json"
PAYLOAD_FILE = ROOT / "docs" / AUDITED_TASK_KEY / "results.json"
ENV_PATH = ROOT / "docs" / "theme-adapp-1230-1734-23" / "environment.json"

PINNED_SOURCE_COMMIT = "4a9a2ef3d01c84afcc87972508a74fc4fa58a4b7"
METRIC_TOLERANCE = 1.0e-12


def _load_previous_gate():
    spec = importlib.util.spec_from_file_location(
        "theme_adapp_1230_2048_58_previous_gate", PREVIOUS_GATE_PATH
    )
    if spec is None or spec.loader is None:
        raise EvidenceError("cannot import the cumulative T10 gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PREVIOUS = _load_previous_gate()
PINNED_SOURCE_SHA256 = dict(PREVIOUS.PINNED_SOURCE_SHA256)
PINNED_PAYLOAD_FILE_SHA256 = PREVIOUS.PINNED_PAYLOAD_FILE_SHA256
PINNED_PAYLOAD_OBJECT_SHA256 = PREVIOUS.PINNED_PAYLOAD_OBJECT_SHA256
PINNED_ENVIRONMENT_SHA256 = PREVIOUS.PINNED_ENVIRONMENT_SHA256
EXPECTED_FD_RAW_LOSSES = dict(PREVIOUS.EXPECTED_FD_RAW_LOSSES)
EXPECTED_REFERENCE_QUALIFICATION = dict(PREVIOUS.EXPECTED_REFERENCE_QUALIFICATION)

MUTATIONS = (
    "source_map_hash_drift",
    "source_map_missing_file",
    "source_map_extra_file",
    "payload_object_hash_drift",
    "payload_file_hash_drift",
    "payload_gradient_drift",
    "loss_drift",
    "fd_raw_loss_overclaim",
    "engineering_acceptance_overclaim",
    "environment_hash_drift",
    "historical_blob_drift",
    "source_commit_substitution",
)
CONTROLS = ("canonical", "compact", "sorted_keys", "reordered_maps")


class EvidenceError(ValueError):
    """Raised when a bundle violates the historical-source evidence contract."""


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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _canonical_object_sha256(value: Any) -> str:
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return _sha256_bytes(text.encode("utf-8"))


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise EvidenceError(f"{label} keys mismatch")
    return value


def _git_run(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=30,
    )


def _git_object_type(object_id: str) -> str:
    proc = _git_run(["cat-file", "-t", object_id])
    if proc.returncode != 0:
        raise EvidenceError(f"git object is unavailable: {object_id}")
    return proc.stdout.decode("ascii", errors="strict").strip()


def _git_blob_bytes(commit: str, relative: str) -> bytes:
    proc = _git_run(["cat-file", "blob", f"{commit}:{relative}"])
    if proc.returncode != 0:
        raise EvidenceError(f"historical source blob is unavailable: {relative}")
    return proc.stdout


def verify_historical_sources(
    source_commit: str = PINNED_SOURCE_COMMIT,
    source_map: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Verify every pinned source hash against bytes stored in one git commit."""
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        raise EvidenceError("source commit must be a full lowercase git SHA")
    if source_commit != PINNED_SOURCE_COMMIT:
        raise EvidenceError("source commit is not pinned")
    if _git_object_type(source_commit) != "commit":
        raise EvidenceError("pinned source identity is not a commit")
    expected = PINNED_SOURCE_SHA256 if source_map is None else source_map
    if expected != PINNED_SOURCE_SHA256:
        raise EvidenceError("source provenance map mismatch")
    records: list[dict[str, str]] = []
    for relative, wanted in expected.items():
        data = _git_blob_bytes(source_commit, relative)
        actual = _sha256_bytes(data)
        if actual != wanted:
            raise EvidenceError(f"historical source hash mismatch: {relative}")
        records.append({"path": relative, "sha256": actual})
    return records


def current_tree_source_status() -> dict[str, Any]:
    """Return current-tree matches without making them an archival requirement."""
    matches: list[str] = []
    drift: list[dict[str, Any]] = []
    for relative, wanted in PINNED_SOURCE_SHA256.items():
        path = ROOT / relative
        actual = _sha256_file(path) if path.is_file() else None
        if actual == wanted:
            matches.append(relative)
        else:
            drift.append({"path": relative, "expected_sha256": wanted, "actual_sha256": actual})
    return {
        "matched": len(matches),
        "total": len(PINNED_SOURCE_SHA256),
        "drift_count": len(drift),
        "drift": drift,
    }


def validate_bundle(
    bundle: Any,
    source_commit: str = PINNED_SOURCE_COMMIT,
) -> dict[str, Any]:
    """Validate archived arithmetic, payload identity, and historical source identity."""
    root = _exact_keys(
        bundle,
        {"schema", "task_key", "payload", "provenance", "audit_environment"},
        "bundle",
    )
    if root["schema"] != "theme-adapp-1230-1734-23/t10-provenance-bundle/v1":
        raise EvidenceError("bundle schema mismatch")
    if root["task_key"] != "theme-adapp-1230-1734-23":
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
    historical = verify_historical_sources(source_commit, provenance["source_sha256"])

    expected_env_file = "docs/theme-adapp-1230-1734-23/environment.json"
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

    arithmetic = PREVIOUS._load_old_gate().verify_payload(copy.deepcopy(root["payload"]))
    independent = PREVIOUS.recompute_metrics(root["payload"])
    if independent["max_abs_difference"] > METRIC_TOLERANCE:
        raise EvidenceError("independent metric recomputation exceeds tolerance")
    if arithmetic["max_metric_difference"] > METRIC_TOLERANCE:
        raise EvidenceError("arithmetic-only gate metric difference exceeds tolerance")

    current = current_tree_source_status()
    return {
        "integrity_pass": True,
        "engineering_eligible": False,
        "eligibility_reasons": [
            "FD raw perturbed losses are not archived",
            "no independent-model engineering verification is recorded",
        ],
        "source_commit": source_commit,
        "historical_source_file_count": len(historical),
        "historical_source_matches": len(historical),
        "current_tree_source_matches": current["matched"],
        "current_tree_source_total": current["total"],
        "current_tree_source_drift_count": current["drift_count"],
        "current_tree_source_drift": current["drift"],
        "independent_recompute_max_abs_diff": independent["max_abs_difference"],
        "independent_recompute_comparisons": independent["comparisons"],
        "recomputed_rows": independent["rows"],
        "recomputed_gates": independent["gates"],
        "review_status": "pending_independent_review",
    }


def build_bundle() -> dict[str, Any]:
    bundle = strict_json_loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    validate_bundle(bundle)
    return bundle


def apply_mutation(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    provenance = mutated["provenance"]
    if name == "source_map_hash_drift":
        first = next(iter(provenance["source_sha256"]))
        provenance["source_sha256"][first] = "0" * 64
    elif name == "source_map_missing_file":
        provenance["source_sha256"].pop(next(iter(provenance["source_sha256"])))
    elif name == "source_map_extra_file":
        provenance["source_sha256"]["src/tensorlbm/not_part_of_the_evidence.py"] = "0" * 64
    elif name == "payload_object_hash_drift":
        provenance["payload_object_sha256"] = "0" * 64
    elif name == "payload_file_hash_drift":
        provenance["payload_file_sha256"] = "0" * 64
    elif name == "payload_gradient_drift":
        mutated["payload"]["rows"][0]["grad_bf16"]["r_over_l"] += 1.0
    elif name == "loss_drift":
        mutated["payload"]["rows"][0]["loss_fp32"] += 1.0e-6
    elif name == "fd_raw_loss_overclaim":
        provenance["fd_raw_losses"]["status"] = "recorded"
        provenance["fd_raw_losses"]["archived_records"] = 16
    elif name == "engineering_acceptance_overclaim":
        provenance["engineering_acceptance"] = True
    elif name == "environment_hash_drift":
        provenance["audit_environment_file_sha256"] = "0" * 64
    elif name in {"historical_blob_drift", "source_commit_substitution"}:
        raise EvidenceError(f"{name} is validated through a controlled runtime probe")
    else:  # pragma: no cover - test contract guard
        raise AssertionError(name)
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


def _new_accepts_bundle(bundle: dict[str, Any], mutation: str | None = None) -> tuple[bool, str]:
    try:
        if mutation == "historical_blob_drift":
            original = _git_blob_bytes
            first = next(iter(PINNED_SOURCE_SHA256))

            def drifted(commit: str, relative: str) -> bytes:
                data = original(commit, relative)
                return data + b"\n# controlled historical drift probe\n" if relative == first else data

            globals()["_git_blob_bytes"] = drifted
            try:
                validate_bundle(bundle)
            finally:
                globals()["_git_blob_bytes"] = original
        elif mutation == "source_commit_substitution":
            validate_bundle(bundle, source_commit="0" * 40)
        else:
            validate_bundle(bundle)
        return True, "accepted"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _old_gate_status(bundle: dict[str, Any]) -> dict[str, Any]:
    try:
        PREVIOUS.validate_bundle(copy.deepcopy(bundle))
        return {"accepted": True, "detail": "accepted"}
    except Exception as exc:
        return {"accepted": False, "detail": f"{type(exc).__name__}: {exc}"}


def run_audit() -> dict[str, Any]:
    bundle = build_bundle()
    canonical = validate_bundle(bundle)
    old_gate = _old_gate_status(bundle)

    mutation_rows: list[dict[str, Any]] = []
    for name in MUTATIONS:
        if name in {"historical_blob_drift", "source_commit_substitution"}:
            candidate = bundle
        else:
            candidate = apply_mutation(bundle, name)
        accepted, detail = _new_accepts_bundle(candidate, name)
        mutation_rows.append({"name": name, "accepted": accepted, "detail": detail})

    control_rows: list[dict[str, Any]] = []
    for name in CONTROLS:
        candidate = strict_json_loads(control_text(bundle, name))
        accepted, detail = _new_accepts_bundle(candidate)
        control_rows.append({"name": name, "accepted": accepted, "detail": detail})

    summary = {
        "mutation_total": len(mutation_rows),
        "mutation_rejections": sum(not row["accepted"] for row in mutation_rows),
        "mutation_false_accepts": sum(row["accepted"] for row in mutation_rows),
        "legal_control_total": len(control_rows),
        "legal_control_acceptances": sum(row["accepted"] for row in control_rows),
        "historical_source_matches": canonical["historical_source_matches"],
        "historical_source_total": canonical["historical_source_file_count"],
        "current_tree_source_matches": canonical["current_tree_source_matches"],
        "current_tree_source_total": canonical["current_tree_source_total"],
        "current_tree_source_drift_count": canonical["current_tree_source_drift_count"],
        "independent_recompute_max_abs_diff": canonical["independent_recompute_max_abs_diff"],
        "independent_recompute_comparisons": canonical["independent_recompute_comparisons"],
        "engineering_eligible": canonical["engineering_eligible"],
        "remote_jobs": 0,
    }
    criteria = {
        "old_gate_rejects_canonical_due_to_current_tree_drift": (
            old_gate["accepted"] is False and "source hash mismatch" in old_gate["detail"]
        ),
        "current_tree_drift_is_exactly_three_files": summary["current_tree_source_drift_count"] == 3,
        "all_historical_source_hashes_match": summary["historical_source_matches"] == 17,
        "all_predeclared_mutations_are_rejected": summary["mutation_rejections"] == 12,
        "all_legal_controls_are_accepted": summary["legal_control_acceptances"] == 4,
        "independent_metrics_within_tolerance": (
            summary["independent_recompute_max_abs_diff"] <= METRIC_TOLERANCE
        ),
        "engineering_eligibility_remains_closed": summary["engineering_eligible"] is False,
    }
    return {
        "schema": f"{TASK_KEY}/historical-source-audit/v1",
        "task_key": TASK_KEY,
        "pass": all(criteria.values()),
        "summary": summary,
        "criteria": criteria,
        "canonical": canonical,
        "old_gate": old_gate,
        "mutations": mutation_rows,
        "controls": control_rows,
        "checks_not_run": [
            "new solver rollout",
            "FD raw perturbed-loss reproduction",
            "experimental SUBOFF C_T comparison",
            "mesh-convergence or turbulence-model sensitivity",
            "independent-model engineering verification",
        ],
        "independence_limitation": (
            "This audit was executed by the same executor and is not independent-model "
            "engineering verification. Historical source hashes bind code identity, not "
            "the original unrecorded software environment."
        ),
        "disposition": (
            "request_changes_for_current_tree_binding; historical_gate_accepts_the_pinned_"
            "arithmetic_bundle_but_keeps_engineering_eligibility_closed"
        ),
    }


def render_markdown(result: dict[str, Any], bundle: dict[str, Any]) -> str:
    summary = result["summary"]
    canonical = result["canonical"]
    rows = canonical["recomputed_rows"]
    lines = [
        f"# {TASK_KEY}: T10 historical-source provenance audit",
        "",
        "## 1. Case and evidence scope",
        "",
        "The audited artifact is the 20/40-step SUBOFF bare-hull AD comparison at L=12, "
        "Re=1000, with four shape parameters. The forward is FP64; the FP32 and BF16 "
        "backward arms are compared with the FP64 gradient. The archived payload is real "
        "evidence, but this audit runs no new solver rollout.",
        "",
        "| item | value |",
        "|---|---|",
        f"| pinned source commit | `{canonical['source_commit']}` |",
        f"| historical source blobs matched | {summary['historical_source_matches']}/{summary['historical_source_total']} |",
        f"| current-tree source files matched | {summary['current_tree_source_matches']}/{summary['current_tree_source_total']} |",
        f"| current-tree source files drifted | {summary['current_tree_source_drift_count']} |",
        "",
        "## 2. Method",
        "",
        "The new gate reads each pinned source file as a git blob at the fixed commit, "
        "recomputes its SHA-256, verifies the archived payload and environment sidecars, "
        "and independently recomputes all six relative-L2 metrics. Current-tree hashes are "
        "reported only as diagnostics. Twelve mutations were declared before running the "
        "audit; four semantically equivalent JSON layouts are legal controls.",
        "",
        "Reproduce:",
        "",
        "```bash",
        f"PYTHONPATH=src python3 tools/{TASK_KEY}_t10_historical_source_gate.py --check docs/theme-adapp-1230-1734-23/bundle.json",
        f"PYTHONPATH=src python3 tools/{TASK_KEY}_t10_historical_source_gate.py --audit --output-dir docs/{TASK_KEY}",
        f"PYTHONPATH=src python3 -m pytest -q tests/test-{TASK_KEY}_t10_historical_source_gate.py",
        "```",
        "",
        "## 3. Calculation results",
        "",
        "| quantity | result |",
        "|---|---:|",
        f"| old current-tree gate accepts canonical | {str(result['old_gate']['accepted']).lower()} |",
        f"| old gate detail | `{result['old_gate']['detail']}` |",
        f"| mutation rejections | {summary['mutation_rejections']}/{summary['mutation_total']} |",
        f"| legal-control acceptances | {summary['legal_control_acceptances']}/{summary['legal_control_total']} |",
        f"| independent metric comparisons | {summary['independent_recompute_comparisons']} |",
        f"| maximum independent metric difference | {summary['independent_recompute_max_abs_diff']:.3e} |",
        "",
        "### Recomputed archived metrics",
        "",
        "| steps | rel_fp32 | rel_bf16 | rel_fd |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['steps']} | {row['rel_fp32']:.12e} | {row['rel_bf16']:.12e} | {row['rel_fd']:.12e} |"
        )
    lines += [
        "",
        "### Current-tree drift",
        "",
        "| path | expected SHA-256 | current SHA-256 |",
        "|---|---|---|",
    ]
    for item in canonical["current_tree_source_drift"]:
        lines.append(
            f"| `{item['path']}` | `{item['expected_sha256']}` | `{item['actual_sha256']}` |"
        )
    lines += [
        "",
        "### Mutation outcomes",
        "",
        "| mutation | rejected | detail |",
        "|---|:---:|---|",
    ]
    for row in result["mutations"]:
        lines.append(f"| {row['name']} | {str(not row['accepted']).lower()} | `{row['detail']}` |")
    lines += [
        "",
        "## 4. Figure",
        "",
        "![Historical source matches and mutation rejection counts](audit.png)",
        "",
        "The figure compares historical-blob matches with current-tree matches and shows "
        "the predeclared mutation rejection count. No flow-field cloud is applicable because "
        "this is an evidence-integrity audit, not a new flow computation.",
        "",
        "## 5. Notes and limitations",
        "",
        f"- {result['independence_limitation']}",
        "- The 16 FD perturbed losses remain withheld, so FD derivative provenance is not reconstructed.",
        "- No experimental SUBOFF C_T comparison, mesh-convergence study, or turbulence-model sensitivity was run.",
        "- This audit does not replace professional review or sign-off for safety-related marine engineering.",
        "",
        "## 6. Error judgment and disposition",
        "",
        f"All six stored relative-L2 metrics differ from independent recomputation by at most "
        f"{summary['independent_recompute_max_abs_diff']:.3e}; this is below 3% and below the "
        f"predeclared {METRIC_TOLERANCE:g} arithmetic tolerance. That statement concerns evidence "
        "arithmetic only. There is no experimental baseline in this audit, so no SUBOFF engineering "
        "accuracy claim is made.",
        "",
        f"Audit criteria all true: `{str(result['pass']).lower()}`. Disposition: "
        f"`{result['disposition']}`. Engineering eligibility remains closed pending raw FD losses "
        "and independent verification.",
        "",
    ]
    return "\n".join(lines)


def write_figure(result: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = result["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["historical git blobs", "current working tree"]
    matched = [summary["historical_source_matches"], summary["current_tree_source_matches"]]
    total = summary["historical_source_total"]
    axes[0].bar(labels, matched, color=["C0", "C1"])
    axes[0].axhline(total, color="black", linestyle="--", linewidth=1, label="pinned total")
    axes[0].set_ylim(0, total + 1)
    axes[0].set_ylabel("matching source files")
    axes[0].set_title("source identity binding")
    axes[0].legend(fontsize=8)
    for index, value in enumerate(matched):
        axes[0].text(index, value + 0.15, f"{value}/{total}", ha="center", fontsize=9)

    names = [row["name"] for row in result["mutations"]]
    rejected = [int(not row["accepted"]) for row in result["mutations"]]
    axes[1].bar(range(len(names)), rejected, color="C2")
    axes[1].set_ylim(-0.15, 1.15)
    axes[1].set_ylabel("rejected (1) / accepted (0)")
    axes[1].set_title("predeclared mutation rejection")
    axes[1].set_xticks(range(len(names)), [str(i + 1) for i in range(len(names))])
    axes[1].set_xlabel("mutation index (see report table)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": None})
    plt.close(fig)


def write_source_snapshot(result: dict[str, Any], path: Path) -> None:
    canonical = result["canonical"]
    payload = {
        "schema": f"{TASK_KEY}/source-snapshot/v1",
        "source_commit": canonical["source_commit"],
        "source_sha256": dict(PINNED_SOURCE_SHA256),
        "historical_matches": canonical["historical_source_matches"],
        "historical_total": canonical["historical_source_file_count"],
        "current_tree_matches": canonical["current_tree_source_matches"],
        "current_tree_total": canonical["current_tree_source_total"],
        "current_tree_drift_count": canonical["current_tree_source_drift_count"],
        "current_tree_drift": canonical["current_tree_source_drift"],
        "engineering_eligible": False,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="validate a cumulative T10 bundle")
    parser.add_argument("--audit", action="store_true", help="run the 12-mutation historical-source audit")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs" / TASK_KEY,
    )
    args = parser.parse_args(argv)

    if args.check is not None:
        try:
            summary = validate_bundle(strict_json_loads(args.check.read_text(encoding="utf-8")))
        except (EvidenceError, json.JSONDecodeError) as exc:
            print(json.dumps({"check": str(args.check), "pass": False, "error": str(exc)}))
            return 1
        print(json.dumps({"check": str(args.check), "pass": True, **summary}, sort_keys=True))
        return 0

    if args.audit:
        result = run_audit()
        bundle = build_bundle()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "REPORT.md").write_text(
            render_markdown(result, bundle), encoding="utf-8"
        )
        write_source_snapshot(result, args.output_dir / "source_snapshot.json")
        write_figure(result, args.output_dir / "audit.png")
        print(json.dumps(result["summary"], sort_keys=True))
        return 0 if result["pass"] else 1

    parser.error("one of --check or --audit is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

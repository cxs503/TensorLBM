from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import time
import types
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET_X218_COMMIT = "09ab501ae7c3d7fad92f8aa8a5fc86c407135910"
TARGET_X218_PATH = "tools/suboff_accuracy/x218_x212_snapshot_binding_audit.py"
TARGET_X218_JSON_PATH = "docs/suboff_accuracy/X218_x212_snapshot_binding_audit.json"
TARGET_X218_SHA256 = "33a6f629afd834bb3e2997e95dfb559baacbd7ff32236e92b36ef388747c25e6"
TARGET_X218_JSON_SHA256 = "4079151e6fb75ee68116ea8b9506eb609d13eebe01c19da4a37e85fd2e220527"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X222_x218_metadata_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X222_x218_metadata_audit.md"
DEFAULT_PREREG = ROOT / "docs/suboff_accuracy/X222_prereg.json"

BOUND_FIELDS = (
    "schema",
    "run_id",
    "source_commit",
    "runner_sha256",
    "status",
    "termination_reason",
    "ct_normalization",
    "parameters",
    "geometry",
    "force",
    "stationarity",
    "samples",
    "conservation",
)
ALLOWED_TOP_LEVEL = set(BOUND_FIELDS) | {
    "created_utc",
    "environment",
    "performance",
    "audit_note",
}
REQUIRED_TOP_LEVEL = set(BOUND_FIELDS) | {"created_utc", "environment", "performance"}
ENVIRONMENT_KEYS = {"backend_sha256", "numpy_version", "torch_version"}
PERFORMANCE_KEYS = {"cell_steps", "s_per_step", "wall_seconds"}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def _load_frozen_x218() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType, dict]:
    raw = _git_show(TARGET_X218_COMMIT, TARGET_X218_PATH)
    artifact_raw = _git_show(TARGET_X218_COMMIT, TARGET_X218_JSON_PATH)
    source_ok = _sha256(raw) == TARGET_X218_SHA256
    artifact_ok = _sha256(artifact_raw) == TARGET_X218_JSON_SHA256
    if not (source_ok and artifact_ok):
        raise RuntimeError("frozen X218 source or artifact hash mismatch")
    module = types.ModuleType("x222_frozen_x218_gate")
    module.__file__ = str(ROOT / TARGET_X218_PATH)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    x212, x211, frozen = module._load_frozen_x212()
    identity = dict(frozen["identity"])
    identity.update(
        {
            "x218_commit": TARGET_X218_COMMIT,
            "x218_path": TARGET_X218_PATH,
            "x218_sha256": _sha256(raw),
            "x218_hash_ok": source_ok,
            "x218_json_path": TARGET_X218_JSON_PATH,
            "x218_json_sha256": _sha256(artifact_raw),
            "x218_json_hash_ok": artifact_ok,
        }
    )
    identity["all_hashes_ok"] = bool(
        identity["all_hashes_ok"] and source_ok and artifact_ok
    )
    frozen["x218"] = module
    frozen["identity"] = identity
    return module, x212, x211, frozen


def _canonical_token(value: Any) -> list[Any]:
    """Type-tagged canonical form independent of X218's equality helper."""
    if value is None:
        return ["none"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        return ["int", str(value)]
    if type(value) is float:
        return ["float", struct.pack(">d", value).hex()]
    if type(value) is str:
        return ["str", value]
    if type(value) is list:
        return ["list", [_canonical_token(item) for item in value]]
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            raise TypeError("canonical dict keys must be strings")
        return [
            "dict",
            [[key, _canonical_token(value[key])] for key in sorted(value)],
        ]
    raise TypeError(f"unsupported canonical type:{type(value).__name__}")


def _canonical_hash(value: Any) -> str:
    token = _canonical_token(value)
    encoded = json.dumps(token, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return _sha256(encoded.encode("utf-8"))


def _independent_normalized_runs(snapshot: dict) -> list[dict]:
    """Rebuild the two documented identity normalizations directly from raw data."""
    runs = [copy.deepcopy(item["data"]) for item in snapshot["runs"]]

    def one(length: float, wall: str) -> dict:
        matches = [
            run
            for run in runs
            if isinstance(run.get("parameters"), dict)
            and run["parameters"].get("L_lat") == length
            and run["parameters"].get("wall_treatment") == wall
        ]
        if len(matches) != 1:
            raise ValueError(f"independent snapshot cardinality:{length}:{wall}")
        return matches[0]

    one(60.0, "stair")["parameters"]["backend"] = one(60.0, "bfl")["parameters"]["backend"]
    one(120.0, "stair")["source_commit"] = one(120.0, "bfl")["source_commit"]
    return runs


def _independent_canonical_checks(
    x218_normalized: list[dict], independent_runs: list[dict], identity: dict
) -> dict:
    independent_by_id = {run["run_id"]: run for run in independent_runs}
    x218_by_id = {run["run_id"]: run for run in x218_normalized}
    mismatches: list[dict] = []
    comparisons = 0
    fields = BOUND_FIELDS + ("environment",)
    for run_id in sorted(x218_by_id):
        actual = x218_by_id[run_id]
        expected = independent_by_id.get(run_id)
        if expected is None:
            mismatches.append({"run_id": run_id, "field": "run_id"})
            continue
        for field in fields:
            comparisons += 1
            if _canonical_hash(actual.get(field)) != _canonical_hash(expected.get(field)):
                mismatches.append({"run_id": run_id, "field": field})
        comparisons += 1
        actual_cell_steps = {"cell_steps": actual.get("performance", {}).get("cell_steps")}
        expected_cell_steps = {"cell_steps": expected.get("performance", {}).get("cell_steps")}
        if _canonical_hash(actual_cell_steps) != _canonical_hash(expected_cell_steps):
            mismatches.append({"run_id": run_id, "field": "performance.cell_steps"})
    return {
        "all_frozen_hashes_ok": identity["all_hashes_ok"],
        "independent_snapshot_mismatches": len(mismatches),
        "mismatches": mismatches,
        "bound_field_comparisons": comparisons,
        "active_runs": len(x218_normalized),
        "top_level_key_set_mismatches": sum(
            set(x218_by_id[run_id]) != set(independent_by_id[run_id])
            for run_id in x218_by_id
            if run_id in independent_by_id
        ),
        "method": "raw snapshot rebuild plus separate type-tagged SHA-256 comparison",
    }


def _valid_timestamp(value: Any) -> bool:
    if type(value) is not str or not value:
        return False
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _finite_positive_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0.0


def _metadata_reasons(run: dict, expected: dict | None, smoke: bool) -> list[str]:
    reasons: list[str] = []
    keys = set(run)
    for key in sorted(keys - ALLOWED_TOP_LEVEL):
        reasons.append(f"metadata_unexpected_top_level:{key}")
    for key in sorted(REQUIRED_TOP_LEVEL - keys):
        reasons.append(f"metadata_missing_top_level:{key}")

    if not _valid_timestamp(run.get("created_utc")):
        reasons.append("metadata_created_utc_schema")
    if "audit_note" in run and type(run.get("audit_note")) is not str:
        reasons.append("metadata_audit_note_schema")

    environment = run.get("environment")
    if not isinstance(environment, dict) or set(environment) != ENVIRONMENT_KEYS:
        reasons.append("metadata_environment_schema")
    else:
        backend_hash = environment.get("backend_sha256")
        if backend_hash is not None and type(backend_hash) is not str:
            reasons.append("metadata_environment_backend_hash_schema")
        for key in ("numpy_version", "torch_version"):
            if type(environment.get(key)) is not str or not environment.get(key):
                reasons.append(f"metadata_environment_{key}_schema")
    if not smoke:
        if expected is None:
            reasons.append("metadata_run_id_not_bound")
        elif _canonical_hash(environment) != _canonical_hash(expected.get("environment")):
            reasons.append("metadata_environment_snapshot_mismatch")

    performance = run.get("performance")
    if not isinstance(performance, dict) or set(performance) != PERFORMANCE_KEYS:
        reasons.append("metadata_performance_schema")
    else:
        cell_steps = performance.get("cell_steps")
        if type(cell_steps) is not int or cell_steps <= 0:
            reasons.append("metadata_performance_cell_steps_schema")
        for key in ("s_per_step", "wall_seconds"):
            if not _finite_positive_number(performance.get(key)):
                reasons.append(f"metadata_performance_{key}_schema")
        if not smoke:
            if expected is None:
                reasons.append("metadata_run_id_not_bound")
            elif cell_steps != expected.get("performance", {}).get("cell_steps"):
                reasons.append("metadata_performance_cell_steps_snapshot_mismatch")
    return sorted(set(reasons))


def _x222_evaluate(
    x218: types.ModuleType,
    x212: types.ModuleType,
    x211: types.ModuleType,
    frozen: dict,
    runs: list[dict],
    expected_by_id: dict[str, dict],
    require_pair_identity: bool = True,
) -> dict:
    try:
        base = x218._x218_evaluate(
            x212, x211, frozen, runs, expected_by_id, require_pair_identity
        )
    except Exception as exc:  # fail closed on malformed containers
        reason = f"x218_evaluation_error:{type(exc).__name__}"
        return {
            "x218_accepted": False,
            "x218_reasons": [reason],
            "x218_additional_reasons": [],
            "x222_accepted": False,
            "x222_reasons": [reason],
            "x222_additional_reasons": [],
        }
    metadata: list[str] = []
    if require_pair_identity and base["x218_accepted"]:
        try:
            for run in runs:
                if not isinstance(run, dict):
                    metadata.append("unknown:metadata_run_schema")
                    continue
                parameters = run.get("parameters")
                smoke = isinstance(parameters, dict) and parameters.get("smoke_steps") is not None
                run_id = run.get("run_id")
                expected = expected_by_id.get(run_id) if isinstance(run_id, str) else None
                prefix = run_id if isinstance(run_id, str) else "unknown"
                metadata.extend(
                    f"{prefix}:{reason}"
                    for reason in _metadata_reasons(run, expected, smoke)
                )
        except Exception as exc:  # metadata validation must also fail closed
            metadata.append(f"unknown:metadata_evaluation_error:{type(exc).__name__}")
    metadata = sorted(set(metadata))
    return {
        **base,
        "x222_accepted": bool(base["x218_accepted"] and not metadata),
        "x222_reasons": sorted(set(base["x218_reasons"] + metadata)),
        "x222_additional_reasons": metadata,
    }


def _mutate_both(runs: list[dict], length: float, mutate: Callable[[dict], None]) -> None:
    for wall in ("stair", "bfl"):
        matches = [
            run
            for run in runs
            if isinstance(run.get("parameters"), dict)
            and run["parameters"].get("L_lat") == length
            and run["parameters"].get("wall_treatment") == wall
        ]
        if len(matches) != 1:
            raise ValueError(f"mutation cardinality:{length}:{wall}")
        mutate(matches[0])


def _mutation_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def r01(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("engineering_acceptance", "PASS"))

    def r02(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("C_T_ref", 0.003142))

    def r03(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["performance"].__setitem__("engineering_acceptance", "PASS"),
        )

    def r04(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["environment"].__setitem__("backend_sha256", "forged"),
        )

    def r05(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["environment"].__setitem__("numpy_version", "0.0.0"),
        )

    def r06(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["environment"].__setitem__("torch_version", "forged"),
        )

    def r07(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.pop("environment"))

    def r08(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run["performance"].__setitem__("cell_steps", 1))

    def r09(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["performance"].__setitem__("wall_seconds", float("nan")),
        )

    def r10(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("created_utc", float("nan")))

    def r11(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("created_utc", None))

    def r12(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("audit_note", {"verdict": "PASS"}))

    descriptions = [
        "both L60 runs gain a top-level engineering_acceptance PASS claim",
        "both L60 runs gain a top-level C_T_ref experimental value",
        "both L60 performance objects gain a nested engineering_acceptance PASS claim",
        "both L60 environment backend SHA256 values are forged",
        "both L60 environment NumPy versions are replaced by 0.0.0",
        "both L60 environment Torch versions are replaced by a forged string",
        "both L60 environment objects are removed",
        "both L60 performance cell_steps values are replaced by 1",
        "both L60 performance wall_seconds values are replaced by NaN",
        "both L60 created_utc values are replaced by NaN",
        "both L60 created_utc values are replaced by null",
        "both L60 audit_note values are replaced by a verdict object",
    ]
    functions = [r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11, r12]
    return [(f"R{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 13)]


def _probe_mutation(code: str, runs: list[dict]) -> dict:
    run = next(
        item
        for item in runs
        if item["parameters"]["L_lat"] == 60.0
        and item["parameters"]["wall_treatment"] == "bfl"
    )
    if code == "R01":
        return {"engineering_acceptance": run["engineering_acceptance"]}
    if code == "R02":
        return {"C_T_ref": run["C_T_ref"]}
    if code == "R03":
        return {"performance.engineering_acceptance": run["performance"]["engineering_acceptance"]}
    if code == "R04":
        return {"environment.backend_sha256": run["environment"]["backend_sha256"]}
    if code == "R05":
        return {"environment.numpy_version": run["environment"]["numpy_version"]}
    if code == "R06":
        return {"environment.torch_version": run["environment"]["torch_version"]}
    if code == "R07":
        return {"environment_present": "environment" in run}
    if code == "R08":
        return {"performance.cell_steps": run["performance"]["cell_steps"]}
    if code == "R09":
        return {"performance.wall_seconds": "NaN"}
    if code == "R10":
        return {"created_utc": "NaN"}
    if code == "R11":
        return {"created_utc": run["created_utc"]}
    if code == "R12":
        return {"audit_note": run["audit_note"]}
    raise KeyError(code)


def _malformed_catalog() -> list[tuple[str, str, str, Any]]:
    return [
        ("R13", "L60 BFL environment container set to null", "environment", None),
        ("R14", "L60 BFL performance container set to null", "performance", None),
        ("R15", "L60 BFL created_utc set to a list", "created_utc", []),
        ("R16", "L60 BFL audit_note set to a list", "audit_note", []),
    ]


def run_audit() -> dict:
    started = time.perf_counter()
    x218, x212, x211, frozen = _load_frozen_x218()
    x209 = frozen["x209"]
    snapshot = frozen["snapshot"]
    normalized = x209._identity_normalized_runs(snapshot)
    expected_by_id = {run["run_id"]: run for run in normalized}
    independent = _independent_normalized_runs(snapshot)

    canonical_numeric = _x222_evaluate(
        x218,
        x212,
        x211,
        frozen,
        [copy.deepcopy(item["data"]) for item in snapshot["runs"]],
        expected_by_id,
        False,
    )
    normalized_full = _x222_evaluate(
        x218, x212, x211, frozen, copy.deepcopy(normalized), expected_by_id, True
    )

    mutations = []
    for code, description, mutate in _mutation_catalog():
        runs = copy.deepcopy(normalized)
        mutate(runs)
        mutations.append(
            {
                "id": code,
                "description": description,
                "probe": _probe_mutation(code, runs),
                **_x222_evaluate(x218, x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    legal_controls = []
    for code, description, runs, require_identity in x212._legal_control_catalog(frozen, normalized):
        legal_controls.append(
            {
                "id": code,
                "description": description,
                "require_pair_identity": require_identity,
                **_x222_evaluate(
                    x218, x212, x211, frozen, runs, expected_by_id, require_identity
                ),
            }
        )

    prior_mutations = []
    prior_catalog = [(f"X218-{code}", description, mutate) for code, description, mutate in x218._mutation_catalog()]
    prior_catalog.extend(
        x218._prior_mutation_catalogs(x209, x211, x212, frozen["x206"], snapshot)
    )
    for code, description, mutate in prior_catalog:
        runs = copy.deepcopy(normalized)
        mutate(runs)
        prior_mutations.append(
            {
                "id": code,
                "description": description,
                **_x222_evaluate(x218, x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    malformed = []
    for code, description, field, value in _malformed_catalog():
        runs = copy.deepcopy(normalized)
        run = next(
            item
            for item in runs
            if item["parameters"]["L_lat"] == 60.0
            and item["parameters"]["wall_treatment"] == "bfl"
        )
        run[field] = value
        malformed.append(
            {
                "id": code,
                "description": description,
                "probe": {"field": field, "value": value},
                **_x222_evaluate(x218, x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    independent_checks = _independent_canonical_checks(normalized, independent, frozen["identity"])
    independent_checks["x218_self_comparison_aliased"] = all(
        expected_by_id[run["run_id"]] is run for run in normalized
    )
    independent_checks["x218_reported_independent_mismatches"] = x218._independent_canonical_checks(
        normalized, expected_by_id, frozen["identity"]
    )["normalized_binding_field_mismatches"]

    findings = [
        {
            "id": "X222-F1",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "top-level and nested acceptance-claim semantics",
            "evidence": "R01-R03 add structured PASS or experimental-reference claims outside X218's bound fields; X218 accepts 3/3.",
            "remediation": "Allowlist top-level and performance keys; reject unknown claim-bearing keys while retaining the documented harmless audit_note control.",
        },
        {
            "id": "X222-F2",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "environment and backend provenance",
            "evidence": "R04-R07 forge backend SHA256, library versions, or remove environment metadata; X218 accepts 4/4.",
            "remediation": "Require the environment schema and bind the complete active-run environment object to the frozen snapshot.",
        },
        {
            "id": "X222-F3",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "resource accounting and numeric metadata",
            "evidence": "R08 changes cell_steps to 1 and R09 writes NaN wall time; X218 accepts 2/2.",
            "remediation": "Bind cell_steps, require finite positive performance values, and reject non-finite JSON numbers in metadata.",
        },
        {
            "id": "X222-F4",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "timestamp and metadata type contracts",
            "evidence": "R10-R12 replace created_utc with NaN/null or audit_note with an object; X218 accepts 3/3.",
            "remediation": "Validate timezone-aware ISO timestamps and string audit notes; fail closed on malformed metadata containers.",
        },
        {
            "id": "X222-F5",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "independence of canonical evidence checks",
            "evidence": "X218 builds expected_by_id from the same normalized objects and then compares those objects to themselves; all 6/6 expected entries are aliased. Its reported zero mismatches is therefore tautological.",
            "remediation": "Rebuild expected records independently from the raw snapshot and compare with a separate type-tagged canonical hash implementation.",
        },
        {
            "id": "X222-F6",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "cumulative strict-gate regression",
            "evidence": "X222 rejects all 12 new mutations, all 4 malformed metadata probes, and all 68 prior X218/X212/X211/X209/X206 mutations while accepting 7/7 legal controls.",
            "remediation": "Use X222 in strict mode before H5-r2 evidence enters the error budget; retain numeric-only mode solely for isolated diagnostics.",
        },
    ]
    summary = {
        "mutation_total": len(mutations),
        "x218_false_accepts": sum(item["x218_accepted"] for item in mutations),
        "x222_mutation_rejections": sum(not item["x222_accepted"] for item in mutations),
        "legal_control_total": len(legal_controls),
        "x222_legal_control_accepts": sum(item["x222_accepted"] for item in legal_controls),
        "canonical_numeric_x222_accepted": canonical_numeric["x222_accepted"],
        "identity_normalized_full_x222_accepted": normalized_full["x222_accepted"],
        "malformed_probe_total": len(malformed),
        "x218_malformed_false_accepts": sum(item["x218_accepted"] for item in malformed),
        "x222_malformed_rejections": sum(not item["x222_accepted"] for item in malformed),
        "prior_mutation_total": len(prior_mutations),
        "x222_prior_mutation_rejections": sum(not item["x222_accepted"] for item in prior_mutations),
        "cumulative_mutation_total": len(mutations) + len(prior_mutations),
        "cumulative_mutation_rejections": sum(not item["x222_accepted"] for item in mutations)
        + sum(not item["x222_accepted"] for item in prior_mutations),
        "independent_canonical_checks": independent_checks,
    }
    return {
        "schema": "suboff-x222-x218-metadata-provenance-audit/v1",
        "generated_utc": _utc_now(),
        "target": frozen["identity"],
        "auditor_sha256": _sha256(pathlib.Path(__file__).read_bytes()),
        "prereg_sha256": _sha256(DEFAULT_PREREG.read_bytes()) if DEFAULT_PREREG.exists() else None,
        "canonical_numeric_control": {
            "description": "Numeric-only diagnostic; strict metadata binding is intentionally disabled.",
            **canonical_numeric,
        },
        "identity_normalized_control": {
            "description": "Synthetic identity-normalized control; not a repair of archived evidence.",
            **normalized_full,
        },
        "mutations": mutations,
        "legal_controls": legal_controls,
        "prior_mutations": prior_mutations,
        "malformed_probes": malformed,
        "findings": findings,
        "summary": summary,
        "resource_usage": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "wall_s": time.perf_counter() - started,
        },
        "independence_limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "The audit is pilot-informed: exploratory probes preceded the frozen final matrix.",
            "The identity-normalized control isolates gate behavior and is not a physical evidence repair.",
            "No solver steps, field replay, remote jobs, high-Re pair, or experimental reference were used.",
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical solver replay",
            "field/grid-convergence replay",
            "high-Re stair/BFL pair",
            "experimental C_T accuracy and engineering acceptance",
            "filesystem, concurrency, retry, permission, and rollback tests",
            "full-repository test suite",
        ],
        "overstated_claims": [
            "X218's independent canonical check is a same-object self-comparison, not an independent reconstruction.",
            "X218's strict binding covers selected scientific fields but not the complete run metadata/provenance envelope.",
        ],
        "disposition": "REQUEST_CHANGES to X218 before its strict gate is reused; X222 companion gate is pending independent review",
    }


def _markdown(result: dict) -> str:
    summary = result["summary"]
    checks = summary["independent_canonical_checks"]
    lines = [
        "# X222 residual metadata and provenance audit of the X218 snapshot gate",
        "",
        f"Generated: {result['generated_utc']}",
        "",
        "**Status: pending independent review. No engineering-acceptance claim.**",
        "",
        "## 1. Reviewed artifacts and scope",
        "",
        f"Reviewed X218 commit: `{result['target']['x218_commit']}`.",
        f"X218 source SHA256: `{result['target']['x218_sha256']}`; artifact SHA256: `{result['target']['x218_json_sha256']}`.",
        "The audit executes frozen X218 unchanged on the identity-normalized H5-r2 control, applies 12 predeclared single-concept metadata/provenance mutations and 4 malformed metadata probes, replays 68 prior mutations, and checks 7 legal controls. No solver steps or remote jobs are used.",
        "",
        "## 2. Independent reconstruction",
        "",
        f"Independent raw-snapshot rebuild mismatches: `{checks['independent_snapshot_mismatches']}` across `{checks['bound_field_comparisons']}` field comparisons.",
        f"X218 expected-object aliasing: `{checks['x218_self_comparison_aliased']}`; X218 reported mismatches: `{checks['x218_reported_independent_mismatches']}`.",
        "The independent check does not call X218's equality helper or X209's normalization helper; it rebuilds the two documented identity normalizations from raw snapshot records and compares separate type-tagged SHA-256 tokens.",
        "",
        "## 3. Residual mutation matrix",
        "",
        "| ID | Single-concept mutation | X218 accepted | X222 accepted | X222 additional reasons | Probe |",
        "|---|---|:---:|:---:|---|---|",
    ]
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        reasons = ", ".join(item["x222_additional_reasons"]) or "—"
        lines.append(
            f"| {item['id']} | {item['description']} | {item['x218_accepted']} | {item['x222_accepted']} | {reasons} | `{probe}` |"
        )
    lines.extend(
        [
            "",
            "## 4. Malformed metadata probes",
            "",
            "| ID | Probe | X218 accepted | X222 accepted | X222 reasons |",
            "|---|---|:---:|:---:|---|",
        ]
    )
    for item in result["malformed_probes"]:
        lines.append(
            f"| {item['id']} | {item['description']} | {item['x218_accepted']} | {item['x222_accepted']} | {', '.join(item['x222_reasons'])} |"
        )
    lines.extend(
        [
            "",
            "## 5. Legal controls and cumulative regression",
            "",
            f"X222 legal controls accepted: `{summary['x222_legal_control_accepts']}/{summary['legal_control_total']}`.",
            f"X222 cumulative mutation rejections: `{summary['cumulative_mutation_rejections']}/{summary['cumulative_mutation_total']}`.",
            f"X222 malformed metadata rejections: `{summary['x222_malformed_rejections']}/{summary['malformed_probe_total']}`.",
            "",
            "## 6. Severity-ranked findings",
            "",
        ]
    )
    for finding in result["findings"]:
        lines.append(
            f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## 7. Overstated claims and checks not run",
            "",
        ]
    )
    for claim in result["overstated_claims"]:
        lines.append(f"- Overstated: {claim}")
    for check in result["checks_not_run"]:
        lines.append(f"- Not run: {check}")
    lines.extend(
        [
            "",
            "## 8. Reproduction and disposition",
            "",
            "Reproduction: `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x222_x218_metadata_audit.py --check`.",
            f"Disposition: **{result['disposition']}**.",
            "No physical C_T accuracy, grid convergence, high-Re pair, or engineering acceptance is evaluated. `<3%` versus experiment is not evaluated.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=pathlib.Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--check", action="store_true", help="verify predeclared acceptance criteria without writing outputs")
    args = parser.parse_args()
    result = run_audit()
    summary = result["summary"]
    checks = summary["independent_canonical_checks"]
    ok = bool(
        result["target"]["all_hashes_ok"]
        and summary["canonical_numeric_x222_accepted"]
        and summary["identity_normalized_full_x222_accepted"]
        and summary["mutation_total"] == 12
        and summary["x218_false_accepts"] == 12
        and summary["x222_mutation_rejections"] == 12
        and summary["legal_control_total"] == 7
        and summary["x222_legal_control_accepts"] == 7
        and summary["malformed_probe_total"] == 4
        and summary["x218_malformed_false_accepts"] == 4
        and summary["x222_malformed_rejections"] == 4
        and summary["prior_mutation_total"] == 68
        and summary["x222_prior_mutation_rejections"] == 68
        and summary["cumulative_mutation_total"] == 80
        and summary["cumulative_mutation_rejections"] == 80
        and checks["independent_snapshot_mismatches"] == 0
        and checks["bound_field_comparisons"] == 90
        and checks["x218_self_comparison_aliased"] is True
    )
    if not args.check:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        args.out_md.write_text(_markdown(result), encoding="utf-8")
    print(json.dumps({"ok": ok, "summary": summary, "out_json": str(args.out_json), "out_md": str(args.out_md)}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""X230 residual performance/timestamp audit of the X222 metadata gate.

X222 validates positive performance numbers, timezone-aware timestamps, and
string audit notes, but it does not bind those values to the frozen H5-r2
snapshot.  This audit shows that coherent positive timing changes, non-UTC or
future timestamps, and claim-bearing audit notes remain accepted.  The X230
companion gate binds the metadata envelope and checks the wall-time identity.

The audit is deterministic and local: it executes no solver steps and submits
no remote jobs.
"""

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
TARGET_X222_COMMIT = "37249975fce8ec35bf2a6eb355861993c30f38cd"
TARGET_X222_PATH = "tools/suboff_accuracy/x222_x218_metadata_audit.py"
TARGET_X222_JSON_PATH = "docs/suboff_accuracy/X222_x218_metadata_audit.json"
TARGET_X222_MD_PATH = "docs/suboff_accuracy/X222_x218_metadata_audit.md"
TARGET_X222_SHA256 = "cef5b8d5b11e731f28109b53ad26af1b5692c0135227b5c57936ceebafe150b7"
TARGET_X222_JSON_SHA256 = "5058432147c7410b0344ee8a3e798135a4e919c15fb5bd2fa656ec9a0f44d006"
TARGET_X222_MD_SHA256 = "d101395020ec73f5c6145fc405c88482e21c42e90382306c339460e001118c4c"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X230_x222_residual_metadata_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X230_x222_residual_metadata_audit.md"
DEFAULT_PREREG = ROOT / "docs/suboff_accuracy/X230_prereg.json"

N_MUTATIONS = 12
N_LEGAL_CONTROLS = 6
N_PRIOR_MUTATIONS = 80


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def _load_frozen_x222() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType, types.ModuleType, dict]:
    raw = _git_show(TARGET_X222_COMMIT, TARGET_X222_PATH)
    artifact_raw = _git_show(TARGET_X222_COMMIT, TARGET_X222_JSON_PATH)
    markdown_raw = _git_show(TARGET_X222_COMMIT, TARGET_X222_MD_PATH)
    source_ok = _sha256(raw) == TARGET_X222_SHA256
    artifact_ok = _sha256(artifact_raw) == TARGET_X222_JSON_SHA256
    markdown_ok = _sha256(markdown_raw) == TARGET_X222_MD_SHA256
    if not (source_ok and artifact_ok and markdown_ok):
        raise RuntimeError("frozen X222 source or artifact hash mismatch")
    module = types.ModuleType("x230_frozen_x222_gate")
    module.__file__ = str(ROOT / TARGET_X222_PATH)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    x218, x212, x211, frozen = module._load_frozen_x218()
    identity = dict(frozen["identity"])
    identity.update(
        {
            "x222_commit": TARGET_X222_COMMIT,
            "x222_path": TARGET_X222_PATH,
            "x222_sha256": _sha256(raw),
            "x222_hash_ok": source_ok,
            "x222_json_path": TARGET_X222_JSON_PATH,
            "x222_json_sha256": _sha256(artifact_raw),
            "x222_json_hash_ok": artifact_ok,
            "x222_md_path": TARGET_X222_MD_PATH,
            "x222_md_sha256": _sha256(markdown_raw),
            "x222_md_hash_ok": markdown_ok,
        }
    )
    identity["all_hashes_ok"] = bool(
        identity["all_hashes_ok"] and source_ok and artifact_ok and markdown_ok
    )
    frozen["x222"] = module
    frozen["identity"] = identity
    return module, x218, x212, x211, frozen


def _canonical_token(value: Any) -> list[Any]:
    """Type-tagged canonical form independent of X222's equality helper."""

    if value is None:
        return ["none"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        return ["int", str(value)]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite float in canonical evidence")
        return ["float", struct.pack(">d", value).hex()]
    if type(value) is str:
        return ["str", value]
    if type(value) is list:
        return ["list", [_canonical_token(item) for item in value]]
    if type(value) is dict:
        if not all(type(key) is str for key in value):
            raise TypeError("canonical dict keys must be strings")
        return ["dict", [[key, _canonical_token(value[key])] for key in sorted(value)]]
    raise TypeError(f"unsupported canonical type:{type(value).__name__}")


def _canonical_hash(value: Any) -> str:
    token = _canonical_token(value)
    encoded = json.dumps(token, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return _sha256(encoded.encode("utf-8"))


def _parse_utc(value: Any) -> dt.datetime:
    if type(value) is not str or not value:
        raise ValueError("timestamp must be a nonempty string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise ValueError("timestamp must use a zero UTC offset")
    return parsed.astimezone(dt.timezone.utc)


def _format_utc_z(value: str) -> str:
    return _parse_utc(value).isoformat().replace("+00:00", "Z")


def _run_at(runs: list[dict], length: float, wall: str) -> dict:
    matches = [
        run
        for run in runs
        if isinstance(run, dict)
        and isinstance(run.get("parameters"), dict)
        and run["parameters"].get("L_lat") == length
        and run["parameters"].get("wall_treatment") == wall
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one L={length:g} {wall} run, found {len(matches)}")
    return matches[0]


def _mutate_both(runs: list[dict], length: float, mutate: Callable[[dict], None]) -> None:
    for wall in ("stair", "bfl"):
        mutate(_run_at(runs, length, wall))


def _residual_reasons(run: dict, expected: dict | None, require_identity: bool) -> list[str]:
    reasons: list[str] = []
    parameters = run.get("parameters")
    smoke = isinstance(parameters, dict) and parameters.get("smoke_steps") is not None

    performance = run.get("performance")
    if not isinstance(performance, dict) or set(performance) != {"cell_steps", "s_per_step", "wall_seconds"}:
        reasons.append("x230_performance_schema")
    else:
        cell_steps = performance.get("cell_steps")
        s_per_step = performance.get("s_per_step")
        wall_seconds = performance.get("wall_seconds")
        cells_total = parameters.get("cells_total") if isinstance(parameters, dict) else None
        if type(cells_total) is not int or cells_total <= 0:
            reasons.append("x230_performance_cells_total_schema")
        elif type(cell_steps) is int and cell_steps > 0:
            if cell_steps % cells_total != 0:
                reasons.append("x230_performance_nonintegral_steps")
            else:
                steps = cell_steps // cells_total
                expected_wall = steps * s_per_step
                if not math.isclose(wall_seconds, expected_wall, rel_tol=1.0e-12, abs_tol=0.0):
                    reasons.append("x230_performance_wall_identity")
                if not smoke and parameters.get("completed_steps") != steps:
                    reasons.append("x230_performance_completed_steps_mismatch")

    try:
        timestamp = _parse_utc(run.get("created_utc"))
    except (TypeError, ValueError):
        reasons.append("x230_created_utc_not_utc")
        timestamp = None

    if require_identity and not smoke:
        if expected is None:
            reasons.append("x230_run_id_not_bound")
        else:
            if _canonical_hash(performance) != _canonical_hash(expected.get("performance")):
                reasons.append("x230_performance_snapshot_mismatch")
            try:
                expected_timestamp = _parse_utc(expected.get("created_utc"))
            except (TypeError, ValueError):
                reasons.append("x230_expected_created_utc_invalid")
            else:
                if timestamp != expected_timestamp:
                    reasons.append("x230_created_utc_snapshot_mismatch")
            if ("audit_note" in run) != ("audit_note" in expected):
                reasons.append("x230_audit_note_presence_mismatch")
            elif run.get("audit_note") != expected.get("audit_note"):
                reasons.append("x230_audit_note_snapshot_mismatch")
    return sorted(set(reasons))


def _x230_evaluate(
    x222: types.ModuleType,
    x218: types.ModuleType,
    x212: types.ModuleType,
    x211: types.ModuleType,
    frozen: dict,
    runs: list[dict],
    expected_by_id: dict[str, dict],
    require_pair_identity: bool = True,
) -> dict[str, Any]:
    try:
        base = x222._x222_evaluate(
            x218, x212, x211, frozen, runs, expected_by_id, require_pair_identity
        )
    except Exception as exc:  # fail closed on malformed containers
        reason = f"x230_evaluation_error:{type(exc).__name__}"
        return {
            "x218_accepted": False,
            "x218_reasons": [reason],
            "x218_additional_reasons": [],
            "x222_accepted": False,
            "x222_reasons": [reason],
            "x222_additional_reasons": [],
            "x230_accepted": False,
            "x230_reasons": [reason],
            "x230_additional_reasons": [reason],
        }

    residual: list[str] = []
    if base["x222_accepted"]:
        try:
            for run in runs:
                if not isinstance(run, dict):
                    residual.append("unknown:x230_run_schema")
                    continue
                run_id = run.get("run_id")
                expected = expected_by_id.get(run_id) if isinstance(run_id, str) else None
                prefix = run_id if isinstance(run_id, str) else "unknown"
                residual.extend(
                    f"{prefix}:{reason}"
                    for reason in _residual_reasons(run, expected, require_pair_identity)
                )
        except Exception as exc:  # residual validation must also fail closed
            residual.append(f"unknown:x230_residual_error:{type(exc).__name__}")
    residual = sorted(set(residual))
    return {
        **base,
        "x230_accepted": bool(base["x222_accepted"] and not residual),
        "x230_reasons": sorted(set(base["x222_reasons"] + residual)),
        "x230_additional_reasons": residual,
    }


def _mutation_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def r01(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run["performance"].__setitem__("s_per_step", run["performance"]["s_per_step"] * 2.0))

    def r02(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run["performance"].__setitem__("wall_seconds", run["performance"]["wall_seconds"] + 1.0))

    def r03(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            run["performance"]["s_per_step"] *= 2.0
            run["performance"]["wall_seconds"] *= 2.0
        _mutate_both(runs, 60.0, mutate)

    def r04(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            performance = run["performance"]
            performance["s_per_step"], performance["wall_seconds"] = performance["wall_seconds"], performance["s_per_step"]
        _mutate_both(runs, 60.0, mutate)

    def r05(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            performance = run["performance"]
            steps = performance["cell_steps"] // run["parameters"]["cells_total"]
            performance["s_per_step"] = performance["wall_seconds"] / steps * 1.01
        _mutate_both(runs, 60.0, mutate)

    def r06(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            performance = run["performance"]
            steps = performance["cell_steps"] // run["parameters"]["cells_total"]
            performance["wall_seconds"] = performance["s_per_step"] * steps * 0.99
        _mutate_both(runs, 60.0, mutate)

    def r07(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            run["performance"]["s_per_step"] *= 10.0
            run["performance"]["wall_seconds"] *= 10.0
        _mutate_both(runs, 60.0, mutate)

    def r08(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            instant = _parse_utc(run["created_utc"])
            run["created_utc"] = instant.astimezone(dt.timezone(dt.timedelta(hours=8))).isoformat()
        _mutate_both(runs, 60.0, mutate)

    def r09(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("created_utc", "2099-01-01T00:00:00Z"))

    def r10(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("created_utc", "2026-12-30T00:00:00+00:00"))

    def r11(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("audit_note", "harmless metadata"))

    def r12(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run.__setitem__("audit_note", "engineering acceptance PASS"))

    descriptions = [
        "both L60 s_per_step values doubled while wall_seconds stays fixed",
        "both L60 wall_seconds values increased by one second (X222 C06)",
        "both L60 timing pairs doubled coherently but differ from the snapshot",
        "both L60 s_per_step and wall_seconds values swapped",
        "both L60 s_per_step values inflated by one percent",
        "both L60 wall_seconds values deflated by one percent",
        "both L60 timing pairs scaled by ten coherently but differ from the snapshot",
        "both L60 timestamps serialized with a non-UTC +08:00 offset",
        "both L60 timestamps replaced by a future UTC instant",
        "both L60 timestamps replaced by an arbitrary UTC instant (X222 C05)",
        "both L60 runs gain an unbound audit_note (X222 C04)",
        "both L60 runs gain a claim-bearing audit_note",
    ]
    functions = [r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11, r12]
    return [(f"R{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 13)]


def _probe_mutation(code: str, runs: list[dict]) -> dict[str, Any]:
    run = _run_at(runs, 60.0, "bfl")
    if code in {"R01", "R02", "R03", "R04", "R05", "R06", "R07"}:
        return {"performance": copy.deepcopy(run["performance"])}
    if code in {"R08", "R09", "R10"}:
        return {"created_utc": run["created_utc"]}
    if code in {"R11", "R12"}:
        return {"audit_note": run.get("audit_note")}
    raise KeyError(code)


def _legal_control_catalog(
    x212: types.ModuleType, frozen: dict, normalized: list[dict]
) -> list[tuple[str, str, list[dict], bool]]:
    source = {code: (description, runs, identity) for code, description, runs, identity in x212._legal_control_catalog(frozen, normalized)}
    controls: list[tuple[str, str, list[dict], bool]] = []
    for code in ("C01", "C02", "C03", "C07"):
        description, runs, identity = source[code]
        controls.append((code, description, runs, identity))

    timestamps = copy.deepcopy(normalized)
    for run in timestamps:
        run["created_utc"] = _format_utc_z(run["created_utc"])
    controls.append(("C05e", "equivalent UTC timestamp serialization", timestamps, True))

    performance = copy.deepcopy(normalized)
    for run in performance:
        perf = run["performance"]
        steps = perf["cell_steps"] // run["parameters"]["cells_total"]
        perf["wall_seconds"] = perf["s_per_step"] * steps
    controls.append(("C06e", "wall time recomputed from the frozen timing identity", performance, True))
    return controls


def _reclassified_controls(
    x212: types.ModuleType, frozen: dict, normalized: list[dict]
) -> list[tuple[str, str, list[dict], bool]]:
    return [
        item
        for item in x212._legal_control_catalog(frozen, normalized)
        if item[0] in {"C04", "C05", "C06"}
    ]


def _prior_mutation_catalog(
    x222: types.ModuleType,
    x218: types.ModuleType,
    x209: types.ModuleType,
    x211: types.ModuleType,
    x212: types.ModuleType,
    frozen: dict,
    snapshot: dict,
) -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    catalog = [(f"X218-{code}", description, mutate) for code, description, mutate in x218._mutation_catalog()]
    catalog.extend(x218._prior_mutation_catalogs(x209, x211, x212, frozen["x206"], snapshot))
    catalog.extend(x222._mutation_catalog())
    return catalog


def _independent_checks(
    x222: types.ModuleType, normalized: list[dict], independent: list[dict], identity: dict
) -> dict[str, Any]:
    checks = x222._independent_canonical_checks(normalized, independent, identity)
    expected_by_id = {run["run_id"]: run for run in independent}
    checks["x230_expected_objects_aliased"] = all(
        expected_by_id[run["run_id"]] is run for run in normalized
    )
    checks["method"] = "independent raw-snapshot rebuild plus X230 type-tagged SHA-256 comparison"
    return checks


def run_audit() -> dict[str, Any]:
    started = time.perf_counter()
    x222, x218, x212, x211, frozen = _load_frozen_x222()
    x209 = frozen["x209"]
    snapshot = frozen["snapshot"]
    normalized = x209._identity_normalized_runs(snapshot)
    independent = x222._independent_normalized_runs(snapshot)
    expected_by_id = {run["run_id"]: run for run in independent}

    canonical_numeric = _x230_evaluate(
        x222, x218, x212, x211, frozen,
        [copy.deepcopy(item["data"]) for item in snapshot["runs"]],
        expected_by_id, False,
    )
    normalized_full = _x230_evaluate(
        x222, x218, x212, x211, frozen, copy.deepcopy(normalized), expected_by_id, True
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
                **_x230_evaluate(x222, x218, x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    legal_controls = []
    for code, description, runs, require_identity in _legal_control_catalog(x212, frozen, normalized):
        legal_controls.append(
            {
                "id": code,
                "description": description,
                "require_pair_identity": require_identity,
                **_x230_evaluate(
                    x222, x218, x212, x211, frozen, runs, expected_by_id, require_identity
                ),
            }
        )

    reclassified = []
    for code, description, runs, require_identity in _reclassified_controls(x212, frozen, normalized):
        reclassified.append(
            {
                "id": code,
                "description": description,
                "require_pair_identity": require_identity,
                **_x230_evaluate(
                    x222, x218, x212, x211, frozen, runs, expected_by_id, require_identity
                ),
            }
        )

    prior_mutations = []
    prior_catalog = _prior_mutation_catalog(
        x222, x218, x209, x211, x212, frozen, snapshot
    )
    for code, description, mutate in prior_catalog:
        runs = copy.deepcopy(normalized)
        mutate(runs)
        prior_mutations.append(
            {
                "id": code,
                "description": description,
                **_x230_evaluate(x222, x218, x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    checks = _independent_checks(x222, normalized, independent, frozen["identity"])
    summary = {
        "mutation_total": len(mutations),
        "x222_false_accepts": sum(item["x222_accepted"] for item in mutations),
        "x230_mutation_rejections": sum(not item["x230_accepted"] for item in mutations),
        "legal_control_total": len(legal_controls),
        "x230_legal_control_accepts": sum(item["x230_accepted"] for item in legal_controls),
        "reclassified_control_total": len(reclassified),
        "x222_reclassified_accepts": sum(item["x222_accepted"] for item in reclassified),
        "x230_reclassified_rejections": sum(not item["x230_accepted"] for item in reclassified),
        "prior_mutation_total": len(prior_mutations),
        "x230_prior_mutation_rejections": sum(not item["x230_accepted"] for item in prior_mutations),
        "canonical_numeric_x230_accepted": canonical_numeric["x230_accepted"],
        "identity_normalized_full_x230_accepted": normalized_full["x230_accepted"],
        "independent_canonical_checks": checks,
    }
    findings = [
        {
            "id": "X230-F1",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "performance timing identity and snapshot binding",
            "evidence": "R01-R07 are accepted by X222; R03/R07 preserve the wall-time identity while still changing the frozen timing pair, and R02 is X222's own C06 wall_seconds+1 control.",
            "remediation": "Require wall_seconds=(cell_steps/cells_total)*s_per_step and bind the complete performance object to an independently rebuilt frozen snapshot.",
        },
        {
            "id": "X230-F2",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "UTC timestamp qualification and provenance binding",
            "evidence": "R08-R10 are accepted by X222, including a +08:00 timestamp, a future instant, and X222's arbitrary-date C05 control.",
            "remediation": "Require a zero UTC offset and bind the parsed instant to the frozen snapshot while allowing equivalent Z/+00:00 serialization.",
        },
        {
            "id": "X230-F3",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "audit_note claim semantics",
            "evidence": "R11-R12 are accepted by X222; C04 labels an unbound audit_note harmless even though the same field can carry an engineering-acceptance claim.",
            "remediation": "Bind audit_note presence and value to the frozen snapshot for active runs; retain schema-only checks for isolated smoke runs.",
        },
        {
            "id": "X230-F4",
            "severity": "INFO",
            "likelihood": "confirmed",
            "scope": "cumulative regression",
            "evidence": "X230 rejects 12/12 residual mutations, 3/3 reclassified X222 controls, and 80/80 prior mutations while accepting 6/6 legal or equivalent controls.",
            "remediation": "Use X230 in strict mode before H5-r2 performance metadata enters a confirmation budget; keep numeric-only mode solely for isolated diagnostics.",
        },
    ]
    result = {
        "schema": "suboff-x230-x222-residual-metadata-audit/v1",
        "generated_utc": _utc_now(),
        "target": {
            "x222_commit": TARGET_X222_COMMIT,
            "x222_path": TARGET_X222_PATH,
            "x222_sha256": TARGET_X222_SHA256,
            "x222_hash_ok": frozen["identity"]["x222_hash_ok"],
            "x222_json_path": TARGET_X222_JSON_PATH,
            "x222_json_sha256": TARGET_X222_JSON_SHA256,
            "x222_json_hash_ok": frozen["identity"]["x222_json_hash_ok"],
            "x222_md_path": TARGET_X222_MD_PATH,
            "x222_md_sha256": TARGET_X222_MD_SHA256,
            "x222_md_hash_ok": frozen["identity"]["x222_md_hash_ok"],
            "all_hashes_ok": frozen["identity"]["all_hashes_ok"],
        },
        "canonical_numeric_control": canonical_numeric,
        "identity_normalized_control": normalized_full,
        "mutations": mutations,
        "legal_controls": legal_controls,
        "reclassified_x222_controls": reclassified,
        "prior_mutations": prior_mutations,
        "summary": summary,
        "findings": findings,
        "overstated_claims": [
            "X222's metadata audit does not establish performance timing identity or snapshot binding.",
            "X222's timezone-aware timestamp check does not establish UTC qualification or provenance binding.",
            "X222 C04-C06 are not harmless legal controls for strict evidence use.",
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical solver replay",
            "remote or GPU execution",
            "experimental C_T accuracy and engineering acceptance",
            "filesystem, concurrency, retry, permission, and rollback tests",
            "full-repository test suite",
        ],
        "independence_limitations": [
            "The audit reuses X222's frozen snapshot loader but rebuilds expected records independently and uses a separate canonical hash implementation.",
            "No physical resistance result is recomputed; the scope is metadata/evidence integrity only.",
        ],
        "resource_usage": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "audit_wall_s": time.perf_counter() - started,
        },
        "disposition": "REQUEST_CHANGES to X222 before its strict gate is reused; X230 companion gate is pending independent review",
    }
    return result


def _markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X230 residual performance/timestamp audit of the X222 metadata gate",
        "",
        "No engineering-acceptance claim is made. The audit is static and local.",
        "",
        "## 1. Reviewed artifacts and scope",
        "",
        f"Reviewed X222 commit: `{result['target']['x222_commit']}`.",
        f"X222 source SHA256: `{result['target']['x222_sha256']}`; JSON SHA256: `{result['target']['x222_json_sha256']}`; Markdown SHA256: `{result['target']['x222_md_sha256']}`.",
        "The audit applies 12 predeclared single-concept residual mutations to the frozen H5-r2 control, reclassifies X222 C04-C06, replays 80 prior mutations, and checks six legal or equivalent controls. No solver steps or remote jobs are used.",
        "",
        "## 2. Independent reconstruction",
        "",
        f"Independent raw-snapshot mismatches: `{summary['independent_canonical_checks']['independent_snapshot_mismatches']}` across `{summary['independent_canonical_checks']['bound_field_comparisons']}` field comparisons.",
        f"X230 expected-object aliasing: `{summary['independent_canonical_checks']['x230_expected_objects_aliased']}`.",
        "Expected records are rebuilt from the raw snapshot rather than aliased to the normalized objects under test.",
        "",
        "## 3. Residual mutation matrix",
        "",
        "| ID | Single-concept mutation | X222 accepted | X230 accepted | X230 additional reasons | Probe |",
        "|---|---|:---:|:---:|---|---|",
    ]
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        reasons = ", ".join(item["x230_additional_reasons"]) or "—"
        lines.append(
            f"| {item['id']} | {item['description']} | {item['x222_accepted']} | {item['x230_accepted']} | {reasons} | `{probe}` |"
        )
    lines.extend(
        [
            "",
            "## 4. Reclassified X222 controls",
            "",
            "| ID | X222 description | X222 accepted | X230 accepted | X230 additional reasons |",
            "|---|---|:---:|:---:|---|",
        ]
    )
    for item in result["reclassified_x222_controls"]:
        reasons = ", ".join(item["x230_additional_reasons"]) or "—"
        lines.append(
            f"| {item['id']} | {item['description']} | {item['x222_accepted']} | {item['x230_accepted']} | {reasons} |"
        )
    lines.extend(
        [
            "",
            "## 5. Legal controls and cumulative regression",
            "",
            f"X230 legal/equivalent controls accepted: `{summary['x230_legal_control_accepts']}/{summary['legal_control_total']}`.",
            f"X230 residual mutation rejections: `{summary['x230_mutation_rejections']}/{summary['mutation_total']}`.",
            f"X230 reclassified-control rejections: `{summary['x230_reclassified_rejections']}/{summary['reclassified_control_total']}`.",
            f"X230 prior mutation rejections: `{summary['x230_prior_mutation_rejections']}/{summary['prior_mutation_total']}`.",
            "",
            "## 6. Severity-ranked findings",
            "",
        ]
    )
    for finding in result["findings"]:
        lines.append(
            f"- **{finding['id']} {finding['severity']} ({finding['likelihood']})** — {finding['evidence']} Remediation: {finding['remediation']}"
        )
    lines.extend(["", "## 7. Overstated claims and checks not run", ""])
    for claim in result["overstated_claims"]:
        lines.append(f"- Overstated: {claim}")
    for check in result["checks_not_run"]:
        lines.append(f"- Not run: {check}")
    lines.extend(
        [
            "",
            "## 8. Reproduction and disposition",
            "",
            "Reproduction: `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x230_x222_residual_metadata_audit.py --check`.",
            f"Disposition: **{result['disposition']}**.",
            "No physical C_T accuracy, grid convergence, high-Re pair, or engineering acceptance is evaluated. `<3%` versus experiment is not evaluated.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=pathlib.Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--check", action="store_true", help="verify predeclared acceptance criteria without writing outputs")
    args = parser.parse_args(argv)
    result = run_audit()
    summary = result["summary"]
    checks = summary["independent_canonical_checks"]
    ok = bool(
        result["target"]["all_hashes_ok"]
        and summary["canonical_numeric_x230_accepted"]
        and summary["identity_normalized_full_x230_accepted"]
        and summary["mutation_total"] == N_MUTATIONS
        and summary["x222_false_accepts"] == N_MUTATIONS
        and summary["x230_mutation_rejections"] == N_MUTATIONS
        and summary["legal_control_total"] == N_LEGAL_CONTROLS
        and summary["x230_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["reclassified_control_total"] == 3
        and summary["x222_reclassified_accepts"] == 3
        and summary["x230_reclassified_rejections"] == 3
        and summary["prior_mutation_total"] == N_PRIOR_MUTATIONS
        and summary["x230_prior_mutation_rejections"] == N_PRIOR_MUTATIONS
        and checks["independent_snapshot_mismatches"] == 0
        and checks["bound_field_comparisons"] == 90
        and checks["x230_expected_objects_aliased"] is False
        and result["resource_usage"]["solver_steps"] == 0
        and result["resource_usage"]["remote_jobs"] == 0
        and result["resource_usage"]["gpu_jobs"] == 0
        and result["resource_usage"]["node_hours"] == 0.0
    )
    if not args.check:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        args.out_md.write_text(_markdown(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": ok,
                "summary": summary,
                "out_json": str(args.out_json),
                "out_md": str(args.out_md),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""X218 residual adversarial audit of the X212 H5-r2 strict gate.

X212 checks many internal scientific identities, but it binds each active
``run_id`` only to length, wall treatment, and source commit.  This audit
mutates paired runs coherently so that all X212 internal checks still pass,
then applies a cumulative gate that binds the full frozen scientific snapshot.

The audit is static: it executes no solver steps and submits no remote jobs.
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
TARGET_X212_COMMIT = "9e97936922d40bd267a589d8e7669a90e3399f21"
TARGET_X212_PATH = "tools/suboff_accuracy/x212_x211_gate_audit.py"
TARGET_X212_SHA256 = "89adea0595f12ad2acb0437252b793ab7503ae5332a5f669123a984773c640a7"
DEFAULT_OUT_JSON = ROOT / "docs/suboff_accuracy/X218_x212_snapshot_binding_audit.json"
DEFAULT_OUT_MD = ROOT / "docs/suboff_accuracy/X218_x212_snapshot_binding_audit.md"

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


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)


def _load_frozen_x212() -> tuple[types.ModuleType, types.ModuleType, dict]:
    raw = _git_show(TARGET_X212_COMMIT, TARGET_X212_PATH)
    module = types.ModuleType("x218_frozen_x212_gate")
    module.__file__ = str(ROOT / TARGET_X212_PATH)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    x211, frozen = module._load_frozen_x211()
    identity = dict(frozen["identity"])
    identity.update(
        {
            "x212_commit": TARGET_X212_COMMIT,
            "x212_path": TARGET_X212_PATH,
            "x212_sha256": _sha256(raw),
            "x212_hash_ok": _sha256(raw) == TARGET_X212_SHA256,
        }
    )
    identity["all_hashes_ok"] = bool(identity["all_hashes_ok"] and identity["x212_hash_ok"])
    frozen["x212"] = module
    frozen["identity"] = identity
    return module, x211, frozen


def _strict_equal(actual: Any, expected: Any) -> bool:
    """Type-strict, bit-strict equality for frozen scientific evidence."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        if not math.isfinite(actual) or not math.isfinite(expected):
            return False
        return struct.pack(">d", actual) == struct.pack(">d", expected)
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return False
        return all(_strict_equal(actual[key], expected[key]) for key in expected)
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _strict_equal(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _binding_reasons(run: dict, expected: dict | None) -> list[str]:
    if expected is None:
        return ["snapshot_run_id_not_bound"]
    reasons: list[str] = []
    for field in BOUND_FIELDS:
        if field not in run or field not in expected:
            reasons.append(f"snapshot_field_missing:{field}")
        elif not _strict_equal(run[field], expected[field]):
            reasons.append(f"snapshot_field_mismatch:{field}")
    return reasons


def _x218_evaluate(
    x212: types.ModuleType,
    x211: types.ModuleType,
    frozen: dict,
    runs: list[dict],
    expected_by_id: dict[str, dict],
    require_pair_identity: bool = True,
) -> dict:
    base = x212._x212_evaluate(
        x211, frozen, runs, expected_by_id, require_pair_identity=require_pair_identity
    )
    binding: list[str] = []
    if require_pair_identity and base["x212_accepted"]:
        for run in runs:
            if not isinstance(run, dict):
                binding.append("unknown:snapshot_run_schema")
                continue
            parameters = run.get("parameters")
            if isinstance(parameters, dict) and parameters.get("smoke_steps") is not None:
                continue
            run_id = run.get("run_id")
            expected = expected_by_id.get(run_id) if isinstance(run_id, str) else None
            binding.extend(
                f"{run_id if isinstance(run_id, str) else 'unknown'}:{reason}"
                for reason in _binding_reasons(run, expected)
            )
    binding = sorted(set(binding))
    return {
        **base,
        "x218_accepted": bool(base["x212_accepted"] and not binding),
        "x218_reasons": sorted(set(base["x212_reasons"] + binding)),
        "x218_additional_reasons": binding,
    }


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


def _mutation_catalog() -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    def m01(runs: list[dict]) -> None:
        _mutate_both(runs, 60.0, lambda run: run["parameters"].__setitem__("backend", "python"))

    def m02(runs: list[dict]) -> None:
        _mutate_both(runs, 90.0, lambda run: run["parameters"].__setitem__("threads", 64))

    def m03(runs: list[dict]) -> None:
        _mutate_both(runs, 120.0, lambda run: run["parameters"].__setitem__("wall_budget_s", 1.0))

    def m04(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["parameters"].__setitem__("grid_parity", "mutated parity"),
        )

    def m05(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            geometry = run["geometry"]
            analytic = geometry["analytic"]
            analytic["displacement_lu3"] *= 1.01
            analytic["prismatic_coefficient"] *= 1.01
            geometry["analytic_prismatic_coefficient"] = analytic["prismatic_coefficient"]
            difference = (
                abs(geometry["voxel_prismatic_coefficient"] - analytic["prismatic_coefficient"])
                / abs(analytic["prismatic_coefficient"])
                * 100.0
            )
            geometry["voxel_cb_relative_difference_pct"] = difference
            geometry["geometry_validation"]["voxel_cb_within_3pct"] = difference <= 3.0

        _mutate_both(runs, 90.0, mutate)

    def m06(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            geometry = run["geometry"]
            analytic = geometry["analytic"]
            force = run["force"]
            factor = 1.01
            for obj, key in (
                (analytic, "wetted_area_lu2"),
                (analytic, "bare_hull_wetted_area_lu2"),
                (geometry, "analytic_wetted_area_lu2"),
                (force, "wetted_area_lu2"),
                (force, "normalization_denominator"),
            ):
                obj[key] *= factor
            for row in run["samples"]:
                row[2] *= factor

        _mutate_both(runs, 120.0, mutate)

    def m07(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["force"].__setitem__(
                "reference_note", "Unsupported claim: matches AFF-1 within 1 percent."
            ),
        )

    def m08(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            60.0,
            lambda run: run["geometry"]["analytic"].__setitem__(
                "bow_fraction", run["geometry"]["analytic"]["bow_fraction"] + 0.01
            ),
        )

    def m09(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            90.0,
            lambda run: run["geometry"]["analytic"].__setitem__(
                "stern_fraction", run["geometry"]["analytic"]["stern_fraction"] + 0.01
            ),
        )

    def m10(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            120.0,
            lambda run: run["geometry"]["analytic"].__setitem__(
                "r_over_l", run["geometry"]["analytic"]["r_over_l"] + 0.001
            ),
        )

    def m11(runs: list[dict]) -> None:
        _mutate_both(
            runs,
            90.0,
            lambda run: run["geometry"]["analytic"].__setitem__(
                "wetted_area_method", "mutated method"
            ),
        )

    def m12(runs: list[dict]) -> None:
        def mutate(run: dict) -> None:
            parameters = run["parameters"]
            parameters["warmup_steps"] += 20
            parameters["completed_steps"] += 20
            parameters["requested_steps"] += 20
            parameters["warmup_flowthroughs"] = (
                parameters["warmup_steps"] / parameters["flow_through_steps"]
            )
            run["stationarity"]["warmup_flowthroughs"] = parameters["warmup_flowthroughs"]
            for row in run["samples"]:
                row[0] += 20

        _mutate_both(runs, 120.0, mutate)

    descriptions = [
        "both L60 backend labels changed from c to python while remaining pair-identical",
        "both L90 thread counts changed from 32 to 64",
        "both L120 wall budgets changed from 3300 s to 1 s",
        "both L60 grid-parity declarations changed",
        "both L90 analytic displacements and Cb values increased by 1 percent with aliases recomputed",
        "both L120 wetted areas, force denominators, and raw forces scaled by 1 percent",
        "both L60 reference notes replaced by an unsupported accuracy claim",
        "both L60 analytic bow fractions increased by 0.01",
        "both L90 analytic stern fractions increased by 0.01",
        "both L120 analytic r_over_l values increased by 0.001",
        "both L90 analytic wetted-area methods changed",
        "both L120 warmup/completed/requested steps and sample timestamps shifted by 20",
    ]
    functions = [m01, m02, m03, m04, m05, m06, m07, m08, m09, m10, m11, m12]
    return [(f"M{index:02d}", descriptions[index - 1], functions[index - 1]) for index in range(1, 13)]


def _probe_mutation(code: str, runs: list[dict]) -> dict:
    if code == "M01":
        return {
            "stair_backend": _run_at(runs, 60.0, "stair")["parameters"]["backend"],
            "bfl_backend": _run_at(runs, 60.0, "bfl")["parameters"]["backend"],
        }
    if code == "M02":
        return {"threads": _run_at(runs, 90.0, "bfl")["parameters"]["threads"]}
    if code == "M03":
        return {"wall_budget_s": _run_at(runs, 120.0, "bfl")["parameters"]["wall_budget_s"]}
    if code == "M04":
        return {"grid_parity": _run_at(runs, 60.0, "bfl")["parameters"]["grid_parity"]}
    if code == "M05":
        geometry = _run_at(runs, 90.0, "bfl")["geometry"]
        return {
            "displacement_lu3": geometry["analytic"]["displacement_lu3"],
            "prismatic_coefficient": geometry["analytic"]["prismatic_coefficient"],
        }
    if code == "M06":
        run = _run_at(runs, 120.0, "bfl")
        return {
            "wetted_area_lu2": run["force"]["wetted_area_lu2"],
            "normalization_denominator": run["force"]["normalization_denominator"],
            "first_raw_force": run["samples"][0][2],
        }
    if code == "M07":
        return {"reference_note": _run_at(runs, 60.0, "bfl")["force"]["reference_note"]}
    if code == "M08":
        return {"bow_fraction": _run_at(runs, 60.0, "bfl")["geometry"]["analytic"]["bow_fraction"]}
    if code == "M09":
        return {"stern_fraction": _run_at(runs, 90.0, "bfl")["geometry"]["analytic"]["stern_fraction"]}
    if code == "M10":
        return {"r_over_l": _run_at(runs, 120.0, "bfl")["geometry"]["analytic"]["r_over_l"]}
    if code == "M11":
        return {
            "wetted_area_method": _run_at(runs, 90.0, "bfl")["geometry"]["analytic"]["wetted_area_method"]
        }
    parameters = _run_at(runs, 120.0, "bfl")["parameters"]
    return {
        "warmup_steps": parameters["warmup_steps"],
        "completed_steps": parameters["completed_steps"],
        "first_sample_step": _run_at(runs, 120.0, "bfl")["samples"][0][0],
    }


def _prior_mutation_catalogs(x209: types.ModuleType, x211: types.ModuleType, x212: types.ModuleType, x206: types.ModuleType, snapshot: dict) -> list[tuple[str, str, Callable[[list[dict]], None]]]:
    rows: list[tuple[str, str, Callable[[list[dict]], None]]] = []
    for prefix, catalog in (
        ("X212", x212._mutation_catalog(snapshot)),
        ("X211", x211._mutation_catalog(x209)),
        ("X209", x209._mutation_catalog()),
        ("X206", x206._mutation_catalog()),
    ):
        rows.extend((f"{prefix}-{code}", description, mutate) for code, description, mutate in catalog)
    return rows


def _independent_canonical_checks(normalized: list[dict], expected_by_id: dict[str, dict], identity: dict) -> dict:
    mismatches = 0
    bound_scalars = 0
    for run in normalized:
        expected = expected_by_id[run["run_id"]]
        for field in BOUND_FIELDS:
            if not _strict_equal(run[field], expected[field]):
                mismatches += 1
        bound_scalars += len(BOUND_FIELDS)
    return {
        "all_frozen_hashes_ok": identity["all_hashes_ok"],
        "normalized_binding_field_mismatches": mismatches,
        "bound_field_comparisons": bound_scalars,
        "active_runs": len(normalized),
    }


def run_audit() -> dict:
    started = time.perf_counter()
    x212, x211, frozen = _load_frozen_x212()
    x209 = frozen["x209"]
    snapshot = frozen["snapshot"]
    normalized = x209._identity_normalized_runs(snapshot)
    expected_by_id = {run["run_id"]: run for run in normalized}

    canonical_numeric = _x218_evaluate(
        x212,
        x211,
        frozen,
        [copy.deepcopy(item["data"]) for item in snapshot["runs"]],
        expected_by_id,
        False,
    )
    normalized_full = _x218_evaluate(
        x212, x211, frozen, copy.deepcopy(normalized), expected_by_id, True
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
                **_x218_evaluate(x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    legal_controls = []
    for code, description, runs, require_identity in x212._legal_control_catalog(frozen, normalized):
        legal_controls.append(
            {
                "id": code,
                "description": description,
                "require_pair_identity": require_identity,
                **_x218_evaluate(x212, x211, frozen, runs, expected_by_id, require_identity),
            }
        )

    prior_mutations = []
    for code, description, mutate in _prior_mutation_catalogs(x209, x211, x212, frozen["x206"], snapshot):
        runs = copy.deepcopy(normalized)
        mutate(runs)
        prior_mutations.append(
            {
                "id": code,
                "description": description,
                **_x218_evaluate(x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    malformed = []
    for code, description, field in x212._malformed_catalog(normalized):
        runs = copy.deepcopy(normalized)
        _run_at(runs, 60.0, "bfl")[field] = None
        malformed.append(
            {
                "id": code,
                "description": description,
                "probe": {"field": field, "value": None},
                **_x218_evaluate(x212, x211, frozen, runs, expected_by_id, True),
            }
        )

    findings = [
        {
            "id": "X218-F1",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "full run configuration identity",
            "evidence": "M01-M04 change backend, threads, wall budget, and grid-parity declarations in both paired runs; X212 accepts all four although the run_id snapshots changed.",
            "remediation": "Bind the complete parameters object for each active run_id to the frozen identity-normalized snapshot with type-strict equality.",
        },
        {
            "id": "X218-F2",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "analytic geometry identity",
            "evidence": "M05 and M08-M11 coherently change displacement/Cb or analytic shape metadata; X212 accepts because it checks internal aliases but not frozen values.",
            "remediation": "Bind the complete geometry object, including analytic metadata, to the frozen snapshot.",
        },
        {
            "id": "X218-F3",
            "severity": "HIGH",
            "likelihood": "confirmed",
            "scope": "force normalization and raw-sample identity",
            "evidence": "M06 scales wetted area, normalization denominator, and every raw force by 1 percent while preserving C_T; X212 accepts the self-consistent but different physical evidence.",
            "remediation": "Bind force summaries and the full ordered raw sample table to the frozen snapshot.",
        },
        {
            "id": "X218-F4",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "temporal and reference-note provenance",
            "evidence": "M07 inserts an unsupported accuracy claim and M12 shifts warmup/completed/requested steps plus all sample timestamps; X212 accepts both.",
            "remediation": "Bind stationarity, conservation, reference notes, and sample timestamps to the frozen snapshot; reject unsupported reference claims when C_T_ref is null.",
        },
        {
            "id": "X218-F5",
            "severity": "MEDIUM",
            "likelihood": "confirmed",
            "scope": "cumulative gate regression",
            "evidence": "The X218 companion gate rejects all new mutations, all legal controls remain accepted, and all prior X206/X209/X211/X212 mutations remain rejected.",
            "remediation": "Use X218 in strict mode before H5-r2 evidence enters SP1; retain the numeric-only mode solely for isolated diagnostics.",
        },
    ]
    summary = {
        "mutation_total": len(mutations),
        "x212_false_accepts": sum(item["x212_accepted"] for item in mutations),
        "x218_mutation_rejections": sum(not item["x218_accepted"] for item in mutations),
        "legal_control_total": len(legal_controls),
        "x218_legal_control_accepts": sum(item["x218_accepted"] for item in legal_controls),
        "canonical_numeric_x218_accepted": canonical_numeric["x218_accepted"],
        "identity_normalized_full_x218_accepted": normalized_full["x218_accepted"],
        "prior_mutation_total": len(prior_mutations),
        "x218_prior_mutation_rejections": sum(not item["x218_accepted"] for item in prior_mutations),
        "malformed_probe_total": len(malformed),
        "x218_malformed_rejections": sum(not item["x218_accepted"] for item in malformed),
        "independent_canonical_checks": _independent_canonical_checks(
            normalized, expected_by_id, frozen["identity"]
        ),
    }
    return {
        "schema": "suboff-x218-x212-snapshot-binding-audit/v1",
        "generated_utc": _utc_now(),
        "target": frozen["identity"],
        "canonical_numeric_control": {
            "description": "Numeric-only diagnostic; frozen snapshot identity binding is intentionally disabled.",
            **canonical_numeric,
        },
        "identity_normalized_control": {
            "description": "Synthetic in-memory identity-normalized control; not a repair of archived evidence.",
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
            "The identity-normalized control isolates gate behavior and is not a physical evidence repair.",
            "No solver steps, field replay, remote jobs, high-Re pair, or experimental reference were used.",
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical solver replay",
            "field/grid-convergence replay",
            "high-Re stair/BFL pair",
            "experimental C_T accuracy and engineering acceptance",
        ],
        "disposition": "REQUEST_CHANGES to X212 before its strict gate is reused in SP1; X218 companion gate is pending independent review",
    }


def _markdown(result: dict) -> str:
    summary = result["summary"]
    lines = [
        "# X218 residual snapshot-binding audit of the X212 H5-r2 strict gate",
        "",
        f"Generated: {result['generated_utc']}",
        "",
        "**Status: pending independent review. No engineering-acceptance claim.**",
        "",
        "## 1. Scope and method",
        "",
        f"Frozen X212 commit: `{result['target']['x212_commit']}`.",
        f"X212 SHA256: `{result['target']['x212_sha256']}`; all frozen hashes valid: `{result['target']['all_hashes_ok']}`.",
        "The audit applies 12 predeclared paired single-concept mutations to the X209 identity-normalized control. X212 is executed unchanged; X218 adds type-strict binding of each active run_id to the complete frozen parameters, geometry, force, stationarity, samples, conservation, and source identity.",
        "",
        "## 2. Canonical controls",
        "",
        f"Canonical numeric control accepted by X218: `{summary['canonical_numeric_x218_accepted']}`.",
        f"Identity-normalized full control accepted by X218: `{summary['identity_normalized_full_x218_accepted']}`.",
        f"Independent normalized binding mismatches: `{summary['independent_canonical_checks']['normalized_binding_field_mismatches']}` across `{summary['independent_canonical_checks']['bound_field_comparisons']}` field comparisons.",
        "",
        "## 3. Mutation matrix",
        "",
        "| ID | Single-concept mutation | X212 accepted | X218 accepted | X218 additional reasons | Probe |",
        "|---|---|:---:|:---:|---|---|",
    ]
    for item in result["mutations"]:
        probe = json.dumps(item["probe"], ensure_ascii=False, sort_keys=True)
        reasons = ", ".join(item["x218_additional_reasons"]) or "—"
        lines.append(
            f"| {item['id']} | {item['description']} | {item['x212_accepted']} | {item['x218_accepted']} | {reasons} | `{probe}` |"
        )
    lines.extend(
        [
            "",
            "## 4. Legal controls",
            "",
            "| ID | Control | Pair identity required | X218 accepted |",
            "|---|---|:---:|:---:|",
        ]
    )
    for item in result["legal_controls"]:
        lines.append(
            f"| {item['id']} | {item['description']} | {item['require_pair_identity']} | {item['x218_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## 5. Cumulative regressions",
            "",
            f"Prior X206/X209/X211/X212 mutations rejected by X218: `{summary['x218_prior_mutation_rejections']}/{summary['prior_mutation_total']}`.",
            f"Malformed-container probes rejected by X218: `{summary['x218_malformed_rejections']}/{summary['malformed_probe_total']}`.",
            "",
            "## 6. Findings",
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
            "## 7. Verification and limits",
            "",
            f"X212 false accepts: `{summary['x212_false_accepts']}/{summary['mutation_total']}`; X218 mutation rejections: `{summary['x218_mutation_rejections']}/{summary['mutation_total']}`; X218 legal controls accepted: `{summary['x218_legal_control_accepts']}/{summary['legal_control_total']}`.",
            f"Disposition: **{result['disposition']}**.",
            "No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.",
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
    ok = bool(
        result["target"]["all_hashes_ok"]
        and summary["canonical_numeric_x218_accepted"]
        and summary["identity_normalized_full_x218_accepted"]
        and summary["mutation_total"] == 12
        and summary["x212_false_accepts"] == 12
        and summary["x218_mutation_rejections"] == 12
        and summary["legal_control_total"] == 7
        and summary["x218_legal_control_accepts"] == 7
        and summary["prior_mutation_total"] >= 40
        and summary["x218_prior_mutation_rejections"] == summary["prior_mutation_total"]
        and summary["malformed_probe_total"] == 3
        and summary["x218_malformed_rejections"] == 3
        and summary["independent_canonical_checks"]["normalized_binding_field_mismatches"] == 0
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

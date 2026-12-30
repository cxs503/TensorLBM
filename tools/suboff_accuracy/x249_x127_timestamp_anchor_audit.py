"""Audit the default X127 timestamp anchor and provide an explicit-anchor gate.

The reviewed X127 ``run_audit`` path reads ``generated_utc`` from the report it
is about to audit and then uses that value as its own expectation.  This tool
reproduces the resulting false accepts in a pinned, self-consistent fixture and
provides a strict entry point that refuses to derive an anchor from the report
or from mutable audit evidence.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
X154_TOOL = "tools/suboff_accuracy/x154_x127_adversarial_audit.py"
X127_TOOL = "tools/suboff_accuracy/x127_x113_adversarial_audit.py"
X113_TOOL = "tools/suboff_accuracy/x113_x87_provenance_audit.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
AUDIT_JSON = "docs/suboff_accuracy/X249_x127_timestamp_anchor_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X249_x127_timestamp_anchor_audit.md"
SCHEMA = "suboff-accuracy-x249-x127-timestamp-anchor-audit/v1"

TIMESTAMP_MUTATIONS = (
    {
        "id": "forged_utc_offset",
        "value": "2001-02-03T04:05:06+00:00",
        "valid_utc": True,
    },
    {
        "id": "forged_utc_z",
        "value": "2001-02-03T04:05:06Z",
        "valid_utc": True,
    },
    {
        "id": "forged_naive",
        "value": "2001-02-03T04:05:06",
        "valid_utc": False,
    },
    {
        "id": "forged_date_only",
        "value": "2001-02-03",
        "valid_utc": False,
    },
    {
        "id": "forged_non_utc_offset",
        "value": "2001-02-03T04:05:06+14:00",
        "valid_utc": False,
    },
    {
        "id": "forged_surrounding_whitespace",
        "value": " 2001-02-03T04:05:06+00:00 ",
        "valid_utc": False,
    },
)

HONEST_CASES = (
    {"id": "canonical_fixture", "mutation": "baseline"},
    {"id": "no_git_null_source_commit", "mutation": "no_git_null"},
    {"id": "nested_no_git_null_source_commit", "mutation": "nested_null"},
    {"id": "canonical_utc_z_with_explicit_anchor", "mutation": "canonical_z"},
)


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _utc_error(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return "timestamp must be a non-empty string"
    if value != value.strip():
        return "timestamp must not contain surrounding whitespace"
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = dt.datetime.fromisoformat(candidate)
    except ValueError:
        return "timestamp must be ISO-8601"
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        return "timestamp must be timezone-aware UTC"
    return None


def _safe_result(result: Any, *roots: Path) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"ok": False, "errors": ["gate returned a non-object result"], "n_independent_checks": 0}
    errors = [str(item) for item in result.get("errors", [])]
    for root in roots:
        errors = [item.replace(str(root), "<audit-root>") for item in errors]
    return {
        "ok": bool(result.get("ok")),
        "errors": errors,
        "n_independent_checks": int(result.get("n_independent_checks", 0)),
    }


def validate(
    repo_root: Path,
    *,
    expected_generated_utc: str | None,
    x154_module: Any | None = None,
) -> dict[str, Any]:
    """Validate with a mandatory caller-supplied UTC anchor.

    No report or evidence field is consulted to construct the expectation.  A
    missing anchor is a structured rejection rather than an implicit fallback.
    """

    repo_root = Path(repo_root)
    if expected_generated_utc is None:
        return {
            "ok": False,
            "errors": ["expected_generated_utc is required; report/evidence-derived anchors are refused"],
            "n_independent_checks": 1,
        }
    anchor_error = _utc_error(expected_generated_utc)
    if anchor_error:
        return {
            "ok": False,
            "errors": [f"expected_generated_utc: {anchor_error}"],
            "n_independent_checks": 1,
        }
    x154 = x154_module or _load_module("_x249_x154_gate", Path(__file__).resolve().parents[2] / X154_TOOL)
    try:
        raw = x154.validate_strict(repo_root, expected_generated_utc=expected_generated_utc)
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"strict gate raised {type(exc).__name__}: {exc}"],
            "n_independent_checks": 1,
        }
    return _safe_result(raw, repo_root, Path(__file__).resolve().parents[2])


def _copy_required_tools(fixture: Path, archive: Path) -> None:
    for relative in (X113_TOOL, X127_TOOL):
        target = archive / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fixture / relative, target)


@contextmanager
def _timestamp_archive(
    fixture: Path,
    x127: Any,
    base_manifest: dict[str, Any],
    value: str,
) -> Iterator[tuple[Path, dict[str, Any], dict[str, Any]]]:
    with x127._archive(fixture, base_manifest) as archive:
        manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
        _copy_required_tools(fixture, archive)
        report["generated_utc"] = value
        report_path = archive / X07_REPORT
        report_path.write_text(_dump_json(report), encoding="utf-8")
        x127._refresh_report_hashes(manifest, archive, report_path, report, x62)
        (archive / X62_MANIFEST).write_text(_dump_json(manifest), encoding="utf-8")
        yield archive, manifest, report


def _run_x127_default(
    fixture: Path,
    archive: Path,
    x127: Any,
    *,
    use_cli: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not use_cli:
        payload = x127.run_audit(archive)
        return payload, {"mode": "in_process_run_audit", "returncode": None}
    output = archive / "x249_x127_default_audit.json"
    markdown = archive / "x249_x127_default_audit.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(archive / X127_TOOL),
            "audit",
            "--repo-root",
            str(archive),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    return payload, {"mode": "cli_audit", "returncode": completed.returncode}


def _baseline_x127(payload: dict[str, Any]) -> dict[str, Any]:
    for item in payload.get("results", []):
        if item.get("id") == "baseline_source_repo":
            return _safe_result(item.get("x127"))
    return {"ok": False, "errors": ["baseline_source_repo result is absent"], "n_independent_checks": 0}


def _run_invalid_case(
    fixture: Path,
    x127: Any,
    x154: Any,
    base_manifest: dict[str, Any],
    expected_utc: str,
    case: dict[str, Any],
    *,
    use_cli: bool,
) -> dict[str, Any]:
    started = time.monotonic()
    with _timestamp_archive(fixture, x127, base_manifest, case["value"]) as (archive, _manifest, report):
        default_payload, default_mode = _run_x127_default(fixture, archive, x127, use_cli=use_cli)
        default_baseline = _baseline_x127(default_payload)
        strict_original = validate(
            archive,
            expected_generated_utc=expected_utc,
            x154_module=x154,
        )
        strict_mutated_anchor = validate(
            archive,
            expected_generated_utc=case["value"],
            x154_module=x154,
        )
    return {
        "id": case["id"],
        "category": "timestamp_anchor",
        "expected_valid": False,
        "mutated_generated_utc": report["generated_utc"],
        "mutation_is_valid_utc": case["valid_utc"],
        "x127_default": default_baseline,
        "x127_default_mode": default_mode,
        "x127_default_false_accept": bool(default_baseline["ok"]),
        "x249_original_anchor": strict_original,
        "x249_original_anchor_reject": not strict_original["ok"],
        "x249_mutated_anchor": strict_mutated_anchor,
        "x249_mutated_anchor_accept": strict_mutated_anchor["ok"],
        "wall_s": time.monotonic() - started,
    }


def _run_honest_case(
    fixture: Path,
    x127: Any,
    x154: Any,
    base_manifest: dict[str, Any],
    expected_utc: str,
    case: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    mutation = case["mutation"]
    if mutation == "baseline":
        result = validate(fixture, expected_generated_utc=expected_utc, x154_module=x154)
        target_kind = "own_git_fixture"
    else:
        nested = mutation == "nested_null"
        with x127._archive(fixture, base_manifest, nested=nested) as archive:
            manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
            _copy_required_tools(fixture, archive)
            anchor = expected_utc
            if mutation == "canonical_z":
                anchor = expected_utc[:-6] + "Z" if expected_utc.endswith("+00:00") else expected_utc
                report["generated_utc"] = anchor
                report_path = archive / X07_REPORT
                report_path.write_text(_dump_json(report), encoding="utf-8")
                x127._refresh_report_hashes(manifest, archive, report_path, report, x62)
                (archive / X62_MANIFEST).write_text(_dump_json(manifest), encoding="utf-8")
            result = validate(archive, expected_generated_utc=anchor, x154_module=x154)
        target_kind = "nested_no_git_archive" if nested else "no_git_archive"
    return {
        "id": case["id"],
        "category": "honest_control",
        "expected_valid": True,
        "target_kind": target_kind,
        "x249": result,
        "x249_accept": result["ok"],
        "wall_s": time.monotonic() - started,
    }


def run_audit(source_repo: Path = ROOT, *, expected_generated_utc: str) -> dict[str, Any]:
    """Run the predeclared audit against a pinned, self-consistent fixture."""

    started = time.monotonic()
    source_repo = Path(source_repo).resolve()
    anchor_error = _utc_error(expected_generated_utc)
    if anchor_error:
        raise ValueError(f"expected_generated_utc: {anchor_error}")
    x154 = _load_module("_x249_x154_reviewed", source_repo / X154_TOOL)
    with tempfile.TemporaryDirectory(prefix="x249_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        fixture_meta = x154._materialize_fixture(source_repo, x154.PINNED_X127_COMMIT, fixture)
        x127 = _load_module("_x249_x127_reviewed", fixture / X127_TOOL)
        base_manifest = x127._load_json(fixture / X62_MANIFEST)
        base_report = x127._load_json_strict(fixture / X07_REPORT)
        if base_report.get("generated_utc") != expected_generated_utc:
            raise ValueError("explicit expected_generated_utc does not match the pinned canonical report")

        invalid: list[dict[str, Any]] = []
        honest: list[dict[str, Any]] = []
        crashes: list[dict[str, str]] = []
        for index, case in enumerate(TIMESTAMP_MUTATIONS):
            try:
                invalid.append(
                    _run_invalid_case(
                        fixture,
                        x127,
                        x154,
                        base_manifest,
                        expected_generated_utc,
                        case,
                        use_cli=index == 0,
                    )
                )
            except Exception as exc:
                crashes.append({"case": case["id"], "error": f"{type(exc).__name__}: {exc}"})
        for case in HONEST_CASES:
            try:
                honest.append(_run_honest_case(fixture, x127, x154, base_manifest, expected_generated_utc, case))
            except Exception as exc:
                crashes.append({"case": case["id"], "error": f"{type(exc).__name__}: {exc}"})

        reviewed = {
            "x127_tool": {"path": X127_TOOL, "sha256": _sha256(fixture / X127_TOOL)},
            "x154_tool": {"path": X154_TOOL, "sha256": _sha256(source_repo / X154_TOOL)},
            "x113_tool": {"path": X113_TOOL, "sha256": _sha256(fixture / X113_TOOL)},
            "x07_report": {"path": X07_REPORT, "sha256": _sha256(fixture / X07_REPORT)},
            "x07_markdown": {"path": X07_MARKDOWN, "sha256": _sha256(fixture / X07_MARKDOWN)},
            "x62_manifest": {"path": X62_MANIFEST, "sha256": _sha256(fixture / X62_MANIFEST)},
        }

    n_x127_false_accept = sum(item["x127_default_false_accept"] for item in invalid)
    n_original_reject = sum(item["x249_original_anchor_reject"] for item in invalid)
    n_honest_accept = sum(item["x249_accept"] for item in honest)
    n_valid_mutated_accept = sum(
        item["x249_mutated_anchor_accept"] for item in invalid if item["mutation_is_valid_utc"]
    )
    n_invalid_syntax_reject = sum(
        not item["x249_mutated_anchor_accept"] for item in invalid if not item["mutation_is_valid_utc"]
    )
    thresholds_passed = (
        len(invalid) == 6
        and len(honest) == 4
        and n_x127_false_accept == 6
        and n_original_reject == 6
        and n_honest_accept == 4
        and n_valid_mutated_accept == 2
        and n_invalid_syntax_reject == 4
        and not crashes
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "reviewed_commit": x154.PINNED_X127_COMMIT,
        "explicit_expected_generated_utc": expected_generated_utc,
        "fixture": fixture_meta,
        "reviewed_artifacts": reviewed,
        "scope": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "Only report.generated_utc and matching X62 manifest hashes change; source inputs, tools, Markdown, and other report fields stay fixed in a pinned fixture.",
        },
        "thresholds": {
            "required_invalid_cases": 6,
            "required_honest_controls": 4,
            "required_x127_default_false_accept": 6,
            "required_x249_original_anchor_reject": 6,
            "required_x249_honest_accept": 4,
            "required_valid_mutated_anchor_accept": 2,
            "required_invalid_syntax_reject": 4,
            "required_crashes": 0,
        },
        "results": {"invalid": invalid, "honest": honest},
        "crashes": crashes,
        "summary": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "n_x127_default_false_accept": n_x127_false_accept,
            "n_x249_original_anchor_reject": n_original_reject,
            "n_x249_honest_accept": n_honest_accept,
            "n_valid_mutated_anchor_accept": n_valid_mutated_accept,
            "n_invalid_syntax_reject": n_invalid_syntax_reject,
            "n_crashes": len(crashes),
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_x127_false_accept == 0 and not crashes,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
            "solver_steps": 0,
        },
        "limitations": [
            "The audit and strict wrapper share one executor and working-tree context; independent review remains pending.",
            "The explicit timestamp expectation must originate from a trusted caller; this audit validates syntax and binding, not the truth of the external anchor.",
            "A valid forged UTC value is accepted when the caller explicitly supplies that same value as the anchor; this is expected trust delegation, not a false accept relative to the original anchor.",
            "The pinned fixture avoids unrelated source-hash drift in the current tree; no existing file is modified.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X249 — X127 default timestamp-anchor audit",
        "",
        "## 1 Case and contract",
        "",
        "The reviewed X127 default path must not treat the report under audit as its own provenance anchor. The external anchor must be explicit, UTC, and independent of mutable report/evidence fields.",
        "",
        "## 2 Method",
        "",
        "A pinned, self-consistent fixture is materialized. Six timestamp variants are written to `report.generated_utc` and the matching X62 hashes are refreshed. X127's default `run_audit`/CLI baseline is compared with X249 validation under the original explicit anchor. Four honest controls exercise the strict wrapper.",
        "",
        "## 3 Results",
        "",
        f"- X127 default false accepts: **{summary['n_x127_default_false_accept']}/6**.",
        f"- X249 original-anchor rejections: **{summary['n_x249_original_anchor_reject']}/6**.",
        f"- X249 honest accepts: **{summary['n_x249_honest_accept']}/4**.",
        f"- Valid mutated anchors accepted: **{summary['n_valid_mutated_anchor_accept']}/2**; invalid syntax rejected: **{summary['n_invalid_syntax_reject']}/4**.",
        f"- Crashes: **{summary['n_crashes']}**; thresholds passed: **{summary['thresholds_passed']}**.",
        "",
        "| case | X127 default ok | X249 original-anchor ok | X249 mutated-anchor ok |",
        "|---|---:|---:|---:|",
    ]
    for item in payload["results"]["invalid"]:
        lines.append(
            f"| {item['id']} | {item['x127_default']['ok']} | "
            f"{item['x249_original_anchor']['ok']} | {item['x249_mutated_anchor']['ok']} |"
        )
    lines.extend(
        [
            "",
            "## 4 Findings",
            "",
            "- **High — self-referential default anchor.** X127's default path reads the expectation from the report being audited. Coordinated report-plus-manifest timestamp edits are therefore accepted as an honest baseline.",
            "- **Medium — invalid UTC syntax can ride along with the self-derived anchor.** Naive, date-only, non-UTC-offset, and whitespace-padded values are accepted by the default path when hashes are refreshed.",
            "- **Remediation — mandatory external anchor.** X249 refuses a missing anchor, validates UTC syntax, and delegates the remaining provenance checks to the X154 strict gate.",
            "",
            "## 5 Error criterion",
            "",
            "No experimental C_T baseline is used. The audit criteria are exact predeclared counts: 6/6 default false accepts, 6/6 original-anchor rejections, 4/4 honest accepts, 2/2 valid mutated-anchor delegations, 4/4 invalid-syntax rejections, and zero crashes.",
            "",
            "## 6 Checks and limits",
            "",
            "- Performed: pinned-fixture source review; six timestamp mutations; one X127 CLI replay; five in-process default replays; explicit-anchor strict validation; four honest controls.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, or hardware ranking.",
            "- The strict wrapper is scoped to the timestamp-anchor defect; filesystem TOCTOU and hard-link coverage remain separate audit lanes.",
            "",
            "## 7 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x249_x127_timestamp_anchor_audit.py check --expected-generated-utc 2026-12-29T16:26:29.906949+00:00",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x249_test_x127_timestamp_anchor_audit.py",
            "```",
            "",
            "Disposition: **request changes** to X127's default path before reuse as a provenance authority. X249 is **pending independent review**.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="validate with a mandatory external UTC anchor")
    validate_parser.add_argument("--repo-root", type=Path, default=ROOT)
    validate_parser.add_argument("--expected-generated-utc", required=True)
    for name in ("audit", "check"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--source-repo", type=Path, default=ROOT)
        subparser.add_argument("--expected-generated-utc", required=True)
        if name == "audit":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    if args.command == "validate":
        result = validate(args.repo_root, expected_generated_utc=args.expected_generated_utc)
        print(_dump_json(result), end="")
        return 0 if result["ok"] else 1

    payload = run_audit(args.source_repo, expected_generated_utc=args.expected_generated_utc)
    if args.command == "check":
        print(_dump_json(payload["summary"]), end="")
        return 0 if payload["summary"]["thresholds_passed"] else 1

    output = args.output or args.source_repo / AUDIT_JSON
    markdown = args.markdown or args.source_repo / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X249 audit: "
        f"X127 false-accept={payload['summary']['n_x127_default_false_accept']}/6, "
        f"original-anchor-reject={payload['summary']['n_x249_original_anchor_reject']}/6, "
        f"honest-accept={payload['summary']['n_x249_honest_accept']}/4, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

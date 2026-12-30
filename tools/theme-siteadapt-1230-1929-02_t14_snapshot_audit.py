"""Adversarial filesystem audit for the T14 snapshot evidence gate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable
from unittest import mock

SCHEMA = "siteadapt-t14-snapshot-audit/1"
TASK_KEY = "theme-siteadapt-1230-1929-02"
ROOT = Path(__file__).resolve().parents[1]
GATE_REL = Path("tools/theme-siteadapt-1230-1929-02_t14_snapshot_gate.py")
BASELINE_REL = Path("tools/theme-siteadapt-1230-1806-44_t14_residual_gate.py")
HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load("t14_snapshot_gate_audit", ROOT / GATE_REL)
BASELINE = _load("t14_snapshot_baseline_audit", ROOT / BASELINE_REL)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _alternate_bytes(original: bytes, *, loadavg: bool = False) -> bytes:
    data = json.loads(original.decode("utf-8"))
    data["generated_utc"] = data["generated_utc"].removesuffix("Z") + "+00:00"
    if loadavg:
        data["node"]["loadavg_start"][0] = str(float(data["node"]["loadavg_start"][0]) + 1.0)
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _write_regular(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def _setup_case(name: str, root: Path, original: bytes) -> tuple[Path, str | None, Callable[[], None] | None]:
    source = root / "data" / "metrics.json"
    _write_regular(source, original)
    digest = _sha256(original)
    alternate = _alternate_bytes(original)

    if name in {"final_symlink", "final_symlink_pinned"}:
        target = root / "target.json"
        _write_regular(target, original)
        source.unlink()
        source.symlink_to(target)
        return source, digest if name.endswith("pinned") else None, None

    if name in {"parent_symlink", "parent_symlink_pinned"}:
        real = root / "real"
        _write_regular(real / "metrics.json", original)
        link = root / "linked"
        link.symlink_to(real, target_is_directory=True)
        return link / "metrics.json", digest if name.endswith("pinned") else None, None

    if name in {"hardlink", "hardlink_pinned"}:
        os.link(source, root / "alias.json")
        return source, digest if name.endswith("pinned") else None, None

    if name == "toctou_replace_valid":
        def mutate() -> None:
            _write_regular(source, alternate)

        return source, digest, mutate

    if name == "toctou_replace_symlink":
        target = root / "alternate.json"
        _write_regular(target, alternate)

        def mutate() -> None:
            source.unlink()
            source.symlink_to(target)

        return source, digest, mutate

    if name == "toctou_replace_hardlink":
        target = root / "alternate.json"
        _write_regular(target, alternate)

        def mutate() -> None:
            source.unlink()
            os.link(target, source)

        return source, digest, mutate

    if name == "toctou_append_whitespace":
        def mutate() -> None:
            with source.open("ab") as handle:
                handle.write(b"\n")

        return source, digest, mutate

    if name == "toctou_replace_loadavg":
        changed = _alternate_bytes(original, loadavg=True)

        def mutate() -> None:
            _write_regular(source, changed)

        return source, digest, mutate

    if name == "toctou_replace_parent_directory":
        def mutate() -> None:
            old = root / "data_old"
            source.parent.rename(old)
            _write_regular(source, alternate)

        return source, digest, mutate

    raise KeyError(name)


MUTATIONS: list[dict[str, Any]] = [
    {"name": "final_symlink", "severity": "HIGH", "expected_code": "source_symlink"},
    {"name": "parent_symlink", "severity": "HIGH", "expected_code": "source_symlink"},
    {"name": "hardlink", "severity": "HIGH", "expected_code": "source_hardlinked"},
    {"name": "final_symlink_pinned", "severity": "HIGH", "expected_code": "source_symlink"},
    {"name": "parent_symlink_pinned", "severity": "HIGH", "expected_code": "source_symlink"},
    {"name": "hardlink_pinned", "severity": "HIGH", "expected_code": "source_hardlinked"},
    {"name": "toctou_replace_valid", "severity": "HIGH", "expected_code": "source_changed_during_read"},
    {"name": "toctou_replace_symlink", "severity": "HIGH", "expected_code": "source_changed_during_read"},
    {"name": "toctou_replace_hardlink", "severity": "HIGH", "expected_code": "source_changed_during_read"},
    {"name": "toctou_append_whitespace", "severity": "MEDIUM", "expected_code": "source_changed_during_read"},
    {"name": "toctou_replace_loadavg", "severity": "HIGH", "expected_code": "source_changed_during_read"},
    {"name": "toctou_replace_parent_directory", "severity": "HIGH", "expected_code": "source_changed_during_read"},
]


def _outcome(gate: Any, path: Path, expected: str | None, mutate: Callable[[], None] | None, name: str) -> dict[str, Any]:
    try:
        if mutate is None:
            result = gate.validate_file(path, expected)
        elif gate is BASELINE:
            original_read_bytes = Path.read_bytes
            fired = False

            def read_bytes_then_replace(candidate: Path) -> bytes:
                nonlocal fired
                raw = original_read_bytes(candidate)
                if candidate == path and not fired:
                    fired = True
                    mutate()
                return raw

            with mock.patch.object(Path, "read_bytes", read_bytes_then_replace):
                result = gate.validate_file(path, expected)
        else:
            original_read = os.read
            fired = False

            def read_then_replace(fd: int, size: int) -> bytes:
                nonlocal fired
                chunk = original_read(fd, size)
                if chunk and not fired:
                    fired = True
                    mutate()
                return chunk

            with mock.patch.object(os, "read", read_then_replace):
                result = gate.validate_file(path, expected)
        return {
            "outcome": "accepted" if result.get("passed") else "rejected",
            "passed": bool(result.get("passed")),
            "error_codes": sorted(
                {finding.get("code") for finding in result.get("findings", []) if finding.get("severity") == "ERROR"}
            ),
            "source_sha256": result.get("source_sha256"),
        }
    except Exception as exc:  # adversarial audit records crashes instead of hiding them
        return {
            "outcome": "crash",
            "passed": False,
            "error_codes": [],
            "source_sha256": None,
            "exception": f"{type(exc).__name__}: {exc}",
        }


def _run_case(spec: dict[str, Any], original: bytes, gate: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="t14_snapshot_audit_") as tmp:
        root = Path(tmp)
        path, expected, mutate = _setup_case(spec["name"], root, original)
        return _outcome(gate, path, expected, mutate, spec["name"])


def _canonical_controls() -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for path in HISTORICAL:
        result = GATE.validate_file(path)
        controls.append({"name": f"historical_{path.stem}", "passed": result["passed"], "findings": result["findings"]})

    original = HISTORICAL[0].read_bytes()
    with tempfile.TemporaryDirectory(prefix="t14_snapshot_controls_") as tmp:
        root = Path(tmp)
        data = json.loads(original.decode("utf-8"))
        data["generated_utc"] = data["generated_utc"].removesuffix("Z") + "+00:00"
        path = root / "utc_offset.json"
        _write_regular(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        result = GATE.validate_file(path)
        controls.append({"name": "explicit_utc_offset", "passed": result["passed"], "findings": result["findings"]})

        data = json.loads(original.decode("utf-8"))
        extra = copy.deepcopy(data["rounds"][0])
        extra["round"] = 3
        extra["budget_truncated"] = True
        data["rounds"].append(extra)
        data["ledger_counted"]["n_rounds_excluded"] = 1
        data["ledger_counted"]["excluded_rounds"] = [3]
        path = root / "declared_excluded.json"
        _write_regular(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        result = GATE.validate_file(path)
        controls.append({"name": "declared_excluded_round", "passed": result["passed"], "findings": result["findings"]})
    return controls


def run_audit() -> dict[str, Any]:
    source = HISTORICAL[0]
    original = source.read_bytes()
    rows: list[dict[str, Any]] = []
    for spec in MUTATIONS:
        before = _run_case(spec, original, BASELINE)
        after = _run_case(spec, original, GATE)
        rows.append(
            {
                "name": spec["name"],
                "severity": spec["severity"],
                "expected_code": spec["expected_code"],
                "baseline": before,
                "current": after,
                "expected_code_present": spec["expected_code"] in after["error_codes"],
            }
        )

    controls = _canonical_controls()
    digest = _sha256(original)
    correct_hash = GATE.validate_file(source, digest)
    wrong_hash = GATE.validate_file(source, "0" * 64)
    baseline_false_passes = sum(row["baseline"]["passed"] for row in rows)
    current_rejected = sum(not row["current"]["passed"] and row["current"]["outcome"] == "rejected" for row in rows)
    current_crashed = sum(row["current"]["outcome"] == "crash" for row in rows)
    canonical_passed = sum(control["passed"] for control in controls)
    provenance_ok = correct_hash["passed"] and not wrong_hash["passed"] and any(
        finding["code"] == "source_hash_mismatch" for finding in wrong_hash["findings"]
    )
    ok = (
        baseline_false_passes >= 10
        and current_rejected == len(MUTATIONS)
        and current_crashed == 0
        and all(row["expected_code_present"] for row in rows)
        and canonical_passed == len(controls)
        and provenance_ok
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "generated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "current_commit": commit,
        "baseline_tool": BASELINE_REL.as_posix(),
        "baseline_tool_sha256": hashlib.sha256((ROOT / BASELINE_REL).read_bytes()).hexdigest(),
        "current_tool": GATE_REL.as_posix(),
        "current_tool_sha256": hashlib.sha256((ROOT / GATE_REL).read_bytes()).hexdigest(),
        "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": digest,
        "n_mutations": len(MUTATIONS),
        "baseline_false_passes": baseline_false_passes,
        "current_rejected": current_rejected,
        "current_crashed": current_crashed,
        "canonical_passed": canonical_passed,
        "n_canonical": len(controls),
        "provenance_ok": provenance_ok,
        "ok": ok,
        "mutations": rows,
        "canonical_controls": controls,
        "provenance": {
            "correct_hash_passed": correct_hash["passed"],
            "wrong_hash_rejected": not wrong_hash["passed"],
            "wrong_hash_codes": sorted({f["code"] for f in wrong_hash["findings"] if f["severity"] == "ERROR"}),
        },
        "limitations": [
            "Executor-side adversarial audit; independent engineering acceptance remains pending.",
            "The audit demonstrates filesystem and double-read boundaries; it does not rerun a remote workload.",
            "The snapshot gate validates the bytes read from one file description; later replacement of the path cannot change those bytes.",
        ],
    }


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 snapshot filesystem audit",
        "",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline false passes: {report['baseline_false_passes']}/{report['n_mutations']}",
        f"- Current rejected: {report['current_rejected']}/{report['n_mutations']}",
        f"- Current crashes: {report['current_crashed']}",
        f"- Canonical controls: {report['canonical_passed']}/{report['n_canonical']}",
        f"- Provenance pin: `{report['provenance_ok']}`",
        f"- Audit ok: `{report['ok']}`",
        "",
        "## Severity-ranked findings",
        "",
        "| severity | mutation | baseline | current | expected code present |",
        "|---|---|---|---|---|",
    ]
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    for row in sorted(report["mutations"], key=lambda item: (order[item["severity"]], item["name"])):
        lines.append(
            f"| {row['severity']} | {row['name']} | {row['baseline']['outcome']} | {row['current']['outcome']} | {row['expected_code_present']} |"
        )
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "The baseline file entry point requires changes. The snapshot gate rejects every predeclared case in this audit; independent review remains pending.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_md(Path(args.md), report)
    print(
        json.dumps(
            {
                "ok": report["ok"],
                "baseline_false_passes": report["baseline_false_passes"],
                "current_rejected": report["current_rejected"],
                "canonical_passed": report["canonical_passed"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

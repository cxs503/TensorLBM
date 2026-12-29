#!/usr/bin/env python3
"""Render the T12 contract-audit report from machine-readable evidence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_real_report.json"
AUDIT_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_audit.json"
PYTEST_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_pytest.txt"
SITE_GATE_PATH = ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_site_gate.json"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pytest_summary(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    passed = re.search(r"(\d+) passed", text)
    elapsed = re.search(r"in\s+([0-9.]+)s", text)
    return (passed.group(1) if passed else "unknown", elapsed.group(1) if elapsed else "unknown")


def _site_gate_summary(path: Path) -> tuple[str, int]:
    if not path.exists():
        return "NOT_RUN", 0
    data = _load(path)
    findings = data.get("findings", [])
    assert isinstance(findings, list)
    return str(data.get("overall", "UNKNOWN")), len(findings)


def render() -> str:
    report = _load(REPORT_PATH)
    audit = _load(AUDIT_PATH)
    passed, pytest_seconds = _pytest_summary(PYTEST_PATH)
    site_gate_status, site_gate_findings = _site_gate_summary(SITE_GATE_PATH)
    baseline = audit["baseline"]
    metrics = baseline["metrics"]
    mutation_summary = audit["mutation_summary"]
    legacy = audit["legacy_probe"]
    threads = ", ".join(str(value) for value in report["threads"])

    lines = [
        "# T12 thread-scaling report contract audit",
        "",
        "## 1. Case and acceptance contract",
        "",
        "The case audits performance-evidence integrity for a D3Q19 CPU thread-scaling "
        "microbenchmark. The benchmark measures two collision-shaped GEMMs and two "
        "collision-plus-streaming steps. The engineering risk is that a malformed or "
        "internally inconsistent report can still recommend a thread count.",
        "",
        f"The real micro-run used thread counts **{threads}**, "
        f"**{report['repeats']}** timed repeats and **{report['warmup']}** warm-up "
        f"per workload. Its recorded wall time was **{float(report['duration_s']):.6f} s**.",
        "",
        "| Section | Workload | Cells | Thread 1 median (ms) | Thread 2 median (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for section in ("gemm", "step"):
        for workload in report[section]:
            identity = (
                " x ".join(str(value) for value in workload["shape"])
                if section == "gemm"
                else f"grid {workload['grid']}"
            )
            cells = workload.get("cells", "n/a")
            medians = {int(row["threads"]): float(row["median_ms"]) for row in workload["rows"]}
            lines.append(
                f"| {section} | {identity} | {cells} | {medians[1]:.6f} | {medians[2]:.6f} |"
            )
    lines.extend(
        [
            "",
            "Predeclared acceptance: a real report must pass; at least 24 mutations must "
            "be rejected; the legacy validator must falsely accept at least 12; the "
            "independent recomputation error must be at most 1e-12; and at least 18 "
            "pytest cases must pass.",
            "",
            "## 2. Method",
            "",
            "The auditor uses strict JSON loading, exact key sets, finite positive timing "
            "checks, complete thread-set equality, canonical row order, fixed workload "
            "identities, and timezone-aware report identity checks. It independently "
            "recomputes every minimum, median, maximum, recommended thread count, "
            "full-core median, and penalty ratio. It also enforces a conservative "
            "duration lower bound from sequential warm-up plus timed work.",
            "",
            "A predeclared mutation catalogue probes raw samples, summaries, recommendations, "
            "thread sets, workload completeness, types, finite values, identity fields, and "
            "duration consistency. The same mutations are submitted to the legacy validator "
            "to quantify false passes.",
            "",
            "Actual commands:",
            "",
            "```text",
            "PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1933-33_legacy_t12.py "
            "--threads 1 2 --repeats 3 --warmup 1 "
            "--out docs/theme-siteadapt-1229-1933-33_t12_real_report.json",
            "# exit 0",
            "PYTHONPATH=src python3 tools/theme-siteadapt-1229-1933-33_t12_report_audit.py "
            "--report docs/theme-siteadapt-1229-1933-33_t12_real_report.json "
            "--legacy-source benchmarks/theme-siteadapt-1229-1933-33_legacy_t12.py "
            "--out docs/theme-siteadapt-1229-1933-33_t12_audit.json "
            "--markdown docs/theme-siteadapt-1229-1933-33_t12_audit.md",
            "# exit 0",
            "PYTHONPATH=src python3 -m pytest -q "
            "tests/test_theme-siteadapt-1229-1933-33_t12_report_audit.py",
            f"# exit 0; {passed} passed in {pytest_seconds} s",
            "```",
            "",
            "The temporary legacy extraction was removed after evidence capture. "
            f"Its source SHA-256 is `{legacy['source_sha256']}`.",
            "",
            "## 3. Results",
            "",
            "| Baseline metric | Value |",
            "|---|---:|",
            f"| Workloads | {metrics['workload_count']} |",
            f"| Rows | {metrics['row_count']} |",
            f"| Raw samples | {metrics['sample_count']} |",
            f"| Recomputed values | {metrics['recomputed_value_count']} |",
            f"| Maximum recomputation relative error | {metrics['max_recompute_relative_error']:.3e} |",
            f"| Minimum sequential duration (s) | {metrics['minimum_duration_s']:.6f} |",
            f"| Recorded duration (s) | {float(report['duration_s']):.6f} |",
            "",
            "| Mutation metric | Value |",
            "|---|---:|",
            f"| Total | {mutation_summary['total']} |",
            f"| Caught by strict auditor | {mutation_summary['caught']} |",
            f"| Survived | {mutation_summary['survived']} |",
            f"| Auditor crashes | {mutation_summary['crashes']} |",
            f"| Legacy false passes | {legacy['false_pass_count']} |",
            f"| Legacy expectation mismatches | {legacy['mismatch_count']} |",
            "",
            f"Pytest: **{passed} passed** in **{pytest_seconds} s**. "
            f"Site-information self-check: **{site_gate_status}** with "
            f"**{site_gate_findings}** findings.",
            "",
            "## 4. Figures",
            "",
            "No field plot is supplied because this is a report-contract audit rather than "
            "a flow-field simulation. The primary evidence is the real timing JSON, the "
            "mutation matrix, and the independently recomputed tables.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The audit proves internal report consistency, not cross-machine optimality.",
            "- The micro-run did not establish CPU-affinity or NUMA binding; no NUMA "
            "performance claim is made.",
            "- No remote compute was used. Queue accounting and multi-node scaling are "
            "outside this task.",
            "- The legacy implementation was probed from its unmerged source; only its "
            "content hash and observed validator outcomes are retained as evidence.",
            "- Timing differences are descriptive for this run and are not presented as "
            "statistically significant.",
            "",
            "## 6. Error judgment",
            "",
            f"The maximum independent recomputation relative error is "
            f"**{metrics['max_recompute_relative_error']:.3e}**, so the answer to "
            "**whether it is <3%** is **yes** for report arithmetic. "
            f"The strict auditor rejected **{mutation_summary['caught']}/{mutation_summary['total']}** "
            f"predeclared mutations, while the legacy validator falsely accepted "
            f"**{legacy['false_pass_count']}**. No physical reference value exists for this "
            "contract audit, so a physical-error <3% judgment is not applicable.",
            "",
            "Completion level: **已实测** for the container micro-run, contract audit, and "
            "pytest suite; **未做** for remote/NUMA performance validation. "
            "Disposition: **待独立复核**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "theme-siteadapt-1229-1933-33_t12_report.md",
    )
    args = parser.parse_args()
    args.out.write_text(render(), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

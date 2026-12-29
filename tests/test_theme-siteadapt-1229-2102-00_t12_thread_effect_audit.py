"""Tests for the T12 thread-effect audit (effective threads / quota / reproducibility).

The audit re-measures the published T12 thread-scaling evidence with
instrumentation for the effective thread count, the CPU quota and the
round-to-round reproducibility of the full-core penalty ratio.  These tests
exercise the fail-closed report validator against the committed evidence, run
the predeclared mutation suite, and smoke-test the end-to-end pipeline with a
tiny real run (no synthetic measurements are used as evidence).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "tools" / "theme-siteadapt-1229-2102-00_t12_thread_effect_audit.py"
EVIDENCE_DIR = ROOT / "docs" / "evidence" / "theme-siteadapt-1229-2102-00_t12_thread_effect"
REPORT_PATH = EVIDENCE_DIR / "audit.json"
REPLICATION_PATH = EVIDENCE_DIR / "audit_replication.json"
PUBLISHED_PATH = ROOT / "docs" / "theme_siteadapt_t12_thread_scale_evidence.json"
GUIDE_PATH = ROOT / "docs" / "theme_siteadapt_t12_thread_numa_guide.md"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _load_module("theme_siteadapt_1229_2102_00_t12_thread_effect_audit", AUDIT_SCRIPT)


@pytest.fixture(scope="module")
def report() -> dict:
    assert REPORT_PATH.exists(), f"committed audit evidence is missing: {REPORT_PATH}"
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def test_committed_report_validates(report: dict) -> None:
    derived = AUDIT.validate_report(
        report, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH
    )
    assert derived["verdicts"]["overall"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert len(derived["workload_keys"]) == 4
    assert [finding["id"] for finding in derived["findings"]] == [
        "A6-published-missing-instrumentation",
        "A6-published-internal-consistency",
        "A6-guide-headline-range",
        "A5-reproduction-band",
        "A6-published-argmin-noise",
        "posthoc-probe-parallelism",
    ]
    assert set(derived["noise_floor"]) == set(derived["workload_keys"])
    assert set(derived["penalty_by_threads"]) == set(derived["workload_keys"])


def test_predeclared_mutation_suite_rejects_everything(report: dict) -> None:
    summary = AUDIT.self_test(
        report, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH
    )
    assert summary["mutations"] >= 12
    assert summary["survived"] == 0
    assert summary["crashes"] == 0
    assert summary["rejected"] == summary["mutations"]


def test_published_evidence_recomputes_from_its_own_samples(report: dict) -> None:
    consistency = report["derived"]["published"]["internal_consistency"]
    assert consistency["consistent"] is True
    assert consistency["max_relative_error"] <= 1e-12


def test_every_round_covers_every_thread_count(report: dict) -> None:
    pairs = {(arm["round"], arm["requested_threads"]) for arm in report["arms"]}
    assert len(pairs) == report["rounds"] * len(report["threads"])
    assert len(report["arms"]) == len(pairs)


def test_arm_order_is_shuffled_inside_each_round(report: dict) -> None:
    measured_orders = []
    for round_index in range(report["rounds"]):
        arms = [a for a in report["arms"] if a["round"] == round_index]
        order = [
            a["requested_threads"] for a in sorted(arms, key=lambda a: a["order_index"])
        ]
        assert sorted(order) == sorted(report["threads"])
        measured_orders.append(order)
    assert any(order != sorted(order) for order in measured_orders), (
        "the randomised block design must not run the arms in sorted order every round"
    )


def test_workload_specs_come_from_the_published_evidence() -> None:
    published = AUDIT._load_json(PUBLISHED_PATH)
    specs = AUDIT._workload_specs(published)
    assert [spec["key"] for spec in specs] == [
        "gemm:19x19x4096",
        "gemm:19x19x65536",
        "step:grid=8",
        "step:grid=32",
    ]


def test_guide_range_parser_handles_the_quoted_range() -> None:
    text = "## Guidance\n\nthe full-core configuration is 3.7x to 12.3x slower.\n\n## Caveats\n\n1.0x to 2.0x\n"
    assert AUDIT._guide_range(text) == [3.7, 12.3]
    assert AUDIT._guide_range("no guidance section here") is None
    assert AUDIT._guide_range("## Guidance\n\nno numbers\n") is None


def test_effective_parallelism_is_a_median_ratio() -> None:
    assert AUDIT._effective_parallelism([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        AUDIT._effective_parallelism([0.0, 0.0], [1.0, 1.0])


def test_validation_rejects_a_report_without_a_derived_block(report: dict) -> None:
    broken = dict(report)
    broken.pop("derived")
    with pytest.raises(ValueError):
        AUDIT.validate_report(broken, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH)


def test_validation_rejects_a_tampered_published_digest(report: dict) -> None:
    broken = json.loads(json.dumps(report))
    broken["published_evidence_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        AUDIT.validate_report(broken, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH)


def test_replication_session_validates(report: dict) -> None:
    assert REPLICATION_PATH.exists(), f"replication evidence is missing: {REPLICATION_PATH}"
    replication = json.loads(REPLICATION_PATH.read_text(encoding="utf-8"))
    assert replication["seed"] != report["seed"]
    derived = AUDIT.validate_report(
        replication, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH
    )
    assert derived["verdicts"]["overall"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert len(replication["arms"]) == replication["rounds"] * len(replication["threads"])
    assert derived["workload_keys"] == report["derived"]["workload_keys"]


def test_end_to_end_small_run_produces_a_valid_report(tmp_path: Path) -> None:
    out = tmp_path / "small.json"
    md = tmp_path / "small.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--threads",
            "1",
            "2",
            "--rounds",
            "2",
            "--repeats",
            "1",
            "--warmup",
            "1",
            "--out",
            str(out),
            "--md-out",
            str(md),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    small = json.loads(out.read_text(encoding="utf-8"))
    derived = AUDIT.validate_report(
        small, published_path=PUBLISHED_PATH, guide_path=GUIDE_PATH
    )
    assert small["threads"] == [1, 2]
    assert small["threads_source"] == "override"
    assert len(small["arms"]) == 4
    assert derived["verdicts"]["A2_no_quota_throttle"]["passed"] is True
    assert md.exists() and "Predeclared verdicts" in md.read_text(encoding="utf-8")

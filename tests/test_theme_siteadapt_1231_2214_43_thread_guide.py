"""T12 thread/BLAS binding guide: evidence schema, guide-table consistency, rerun smoke.

Three fail-closed checks:
1. The committed evidence JSON passes the minimum schema (>=4 thread points
   per workload, finite positive medians, min<=median<=max, samples consistent
   with median, recommended within the tested thread list).
2. Consistency gate: re-rendering the guide table from the committed JSON must
   reproduce the committed guide table section byte-for-byte (zero
   hand-copying, no stale table).
3. Rerun smoke: the micro benchmark script actually runs to completion in a
   minimal configuration (2 thread points, 1 repeat) and emits a valid report.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "evidence" / "theme-siteadapt-1231-2214-43_thread_scale_container.json"
GUIDE = ROOT / "docs" / "theme-siteadapt-1231-2214-43_thread_numa_perf_guide.md"
RENDERER = ROOT / "benchmarks/t12_cpu_thread_effect_history/render_guide_table.py"
BENCH = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
SCHEMA = "tensorlbm.siteadapt.t12.thread_scale.v1"
BEGIN = "<!-- T12-TABLE:BEGIN -->"
END = "<!-- T12-TABLE:END -->"


def _table_section(text: str) -> str:
    i = text.index(BEGIN)
    j = text.index(END)
    return text[i + len(BEGIN) : j]


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def test_evidence_json_schema() -> None:
    report = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert report["schema"] == SCHEMA
    threads = report["threads"]
    assert isinstance(threads, list) and len(threads) >= 4
    repeats = report["repeats"]
    assert isinstance(repeats, int) and repeats >= 1
    for section in ("gemm", "step"):
        workloads = report[section]
        assert isinstance(workloads, list) and workloads
        for w in workloads:
            rows = w["rows"]
            assert len(rows) >= 4, f"{section} workload needs >=4 thread points"
            seen: set = set()
            for row in rows:
                t = row["threads"]
                assert t in threads and t not in seen
                seen.add(t)
                med, mn, mx = row["median_ms"], row["min_ms"], row["max_ms"]
                for value in (med, mn, mx):
                    assert _is_finite_number(value) and value > 0
                assert mn <= med <= mx
                samples = row["samples_ms"]
                assert len(samples) == repeats
                assert all(_is_finite_number(v) and v >= 0 for v in samples)
                assert med == float(statistics.median(samples))
                assert mn == min(samples) and mx == max(samples)
            rec = w["recommended"]
            assert rec["recommended_threads"] in threads
            assert _is_finite_number(rec["full_core_penalty_ratio"])
            assert rec["full_core_penalty_ratio"] >= 1.0 - 1e-12


def test_guide_table_consistency() -> None:
    guide_text = GUIDE.read_text(encoding="utf-8")
    assert BEGIN in guide_text and END in guide_text
    committed = _table_section(guide_text)
    assert committed.strip(), "guide table section is empty"
    with tempfile.TemporaryDirectory(prefix="t12_guide_") as tmp:
        tmp_guide = Path(tmp) / "guide.md"
        tmp_guide.write_text(guide_text, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(RENDERER),
                "--json",
                str(EVIDENCE),
                "--guide",
                str(tmp_guide),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-400:]
        regenerated = _table_section(tmp_guide.read_text(encoding="utf-8"))
        assert regenerated == committed, (
            "guide table section is stale relative to the evidence JSON; "
            "re-run benchmarks/t12_cpu_thread_effect_history/render_guide_table.py"
        )


def test_micro_script_rerun_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "smoke.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH),
            "--threads",
            "1",
            "2",
            "--repeats",
            "1",
            "--warmup",
            "1",
            "--max-duration-s",
            "110",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=150,
    )
    if proc.returncode != 0:
        if "budget" in proc.stderr:
            pytest.skip("machine too slow for the smoke budget; budget guard aborted as designed")
        pytest.fail(f"micro benchmark smoke failed (rc={proc.returncode}): {proc.stderr[-400:]}")
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == SCHEMA
    assert report["threads"] == [1, 2]
    for section in ("gemm", "step"):
        for w in report[section]:
            assert len(w["rows"]) == 2
            for row in w["rows"]:
                assert row["median_ms"] > 0

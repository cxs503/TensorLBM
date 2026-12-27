"""Smoke contract of :mod:`benchmarks.suboff_fast_cpu_node` (single-node benchmark harness).

The harness wraps ``python -m tensorlbm.suboff_fast_cpu``: it runs the CLI, parses the ``SRES``
summary, samples the node state, accounts the child CPU time and writes one JSON record.  A tiny
case (``L = 20``, ``P = 2``, 20 steps, two back-to-back repeats) pins the record layout:

* every repeat carries the ``SRES`` fields ``mlups, ms_per_step, ms_min, setup_s_max, wall_s, finite``
  and a node snapshot with numeric core/domain/load/memory fields only;
* the CPU accounting is populated (``cpu_total_s > 0``) and ``cpu_util``/``mean_cores`` are the
  declared ratios of it;
* the summary has mean/min/max/range for the headline quantities and ``all_finite``;
* the JSON contains no host identity (no ``hostname``/``node`` name of the machine) and no
  absolute workspace path.

The solver is run in a subprocess (workers are spawned and pinned before torch is imported), so
the test never imports torch in the parent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"
SRES_FIELDS = ("mlups", "ms_per_step", "ms_min", "setup_s_max", "wall_s", "finite")


def _run_harness(tmp_path: Path, repeats: int = 2) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "bench.json"
    cmd = [
        sys.executable,
        "-u",
        str(HARNESS),
        "--L",
        "20",
        "--P",
        "2",
        "--steps",
        "20",
        "--warm",
        "5",
        "--log-every",
        "10",
        "--repeats",
        str(repeats),
        "--node-label",
        "node-test",
        "--tag",
        "smoke",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=300)
    return proc, out


@pytest.fixture(scope="module")
def bench_record(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("suboff_fast_node_smoke")
    proc, out = _run_harness(tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    assert out.exists(), "harness did not write --out JSON"
    return json.loads(out.read_text())


def test_record_layout(bench_record):
    rec = bench_record
    assert rec["schema"] == "tensorlbm-suboff-fast-cpu-node-bench/1"
    assert rec["node_label"] == "node-test"
    assert rec["config"]["L"] == 20.0 and rec["config"]["P"] == 2
    assert rec["config"]["steps"] == 20 and rec["config"]["repeats"] == 2
    assert rec["solver"]["module"] == "tensorlbm.suboff_fast_cpu"
    assert len(rec["solver"]["source_sha256"]) == 64
    assert len(rec["repeats"]) == 2


def test_repeats_carry_sres_fields_and_finite(bench_record):
    for i, rep in enumerate(bench_record["repeats"]):
        assert rep["repeat"] == i + 1
        assert "error" not in rep, rep.get("error")
        assert rep["returncode"] == 0
        sres = rep["sres"]
        for key in SRES_FIELDS:
            assert key in sres, "SRES field %s missing" % key
        assert rep["sres_fields_present"] is True
        assert sres["finite"] is True
        assert sres["L"] == 20.0 and sres["P"] == 2 and sres["steps"] == 20
        assert sres["ms_per_step"] > 0.0 and sres["ms_min"] > 0.0 and sres["mlups"] > 0.0
        assert sres["wall_s"] > 0.0 and sres["setup_s_max"] > 0.0
        # harness-side measurements
        assert rep["wall_external_s"] > 0.0
        assert rep["cpu_user_s"] > 0.0
        assert rep["cpu_total_s"] >= rep["cpu_user_s"]
        n_allowed = rep["node_snapshot"]["n_cpus_allowed"]
        assert rep["cpu_util"] == pytest.approx(
            rep["cpu_total_s"] / (rep["wall_external_s"] * n_allowed), abs=1e-3
        )
        assert rep["mean_cores"] == pytest.approx(
            rep["cpu_total_s"] / rep["wall_external_s"], abs=0.05
        )
        assert rep["fx_file_rows"] >= 1


def test_node_snapshot_is_numeric_and_anonymous(bench_record):
    snap = bench_record["repeats"][0]["node_snapshot"]
    for key in (
        "utc",
        "n_cpus_allowed",
        "n_cpus_node",
        "n_numa_domains",
        "n_numa_domains_node",
        "numa_source",
        "cpus_allowed_per_domain",
        "cpus_total_per_domain",
        "load1",
        "load5",
        "load15",
    ):
        assert key in snap, key
    assert snap["n_cpus_allowed"] == len(os.sched_getaffinity(0))
    assert len(snap["cpus_allowed_per_domain"]) == snap["n_numa_domains_node"]
    assert "hostname" not in json.dumps(snap)


def test_summary_statistics(bench_record):
    s = bench_record["summary"]
    assert s["n_repeats"] == 2 and s["n_ok"] == 2
    assert s["all_finite"] is True
    for key in ("ms_per_step", "ms_min", "mlups", "setup_s", "wall_s", "cpu_util", "mean_cores"):
        entry = s[key]
        assert len(entry["values"]) == 2
        assert entry["min"] <= entry["mean"] <= entry["max"]
        assert entry["range"] == pytest.approx(entry["max"] - entry["min"], abs=1e-3)
    assert s["n_cells"] == int(round(20 * 6)) * int(round(20 * 2.1)) * int(round(20 * 2.1))
    assert s["grid"] == [42, 42, 120]


def test_no_workspace_path_in_record(tmp_path):
    proc, out = _run_harness(tmp_path, repeats=1)
    assert proc.returncode == 0
    out.rename(tmp_path / "leak.json")
    text = (tmp_path / "leak.json").read_text()
    assert str(REPO) not in text
    assert str(Path.home()) not in text

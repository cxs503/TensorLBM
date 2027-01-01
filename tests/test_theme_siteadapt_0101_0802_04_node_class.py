"""Tests for tools/theme_siteadapt_0101_0802_04_node_class.py (T05).

All inputs are synthetic meminfo text; no site information is used.
Run: python3 -m pytest tests/test_theme_siteadapt_0101_0802_04_node_class.py -q
"""

import importlib.util
import json
import os
import sys

import pytest

_TOOLS = os.path.join(os.path.dirname(__file__), os.pardir, "tools")
_spec = importlib.util.spec_from_file_location(
    "nc_tool",
    os.path.join(_TOOLS, "theme_siteadapt_0101_0802_04_node_class.py"),
)
nc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nc)

MEMINFO_592 = "MemTotal:       618644480 kB\nMemFree:        1000000 kB\n"
MEMINFO_525 = "MemTotal:       550502400 kB\nMemFree:        1000000 kB\n"
MEMINFO_64 = "MemTotal:        67108864 kB\nMemFree:        1000000 kB\n"


def test_parse_meminfo_basic():
    assert nc.parse_meminfo(MEMINFO_592) == 618644480


def test_parse_meminfo_extra_whitespace():
    assert nc.parse_meminfo("  MemTotal:      67108864 kB\n") == 67108864


def test_parse_meminfo_missing_field():
    assert nc.parse_meminfo("MemFree: 1 kB\n") is None


def test_parse_meminfo_bad_value():
    assert nc.parse_meminfo("MemTotal: notanumber kB\n") is None


def test_classify_fast_batch():
    assert nc.classify_mem_total_gb(525.0) == "fast"


def test_classify_slow_batch():
    assert nc.classify_mem_total_gb(592.0) == "slow"


def test_classify_unknown_small_node():
    assert nc.classify_mem_total_gb(64.0) == "unknown"


def test_classify_band_boundaries():
    # [lo, hi): 480 -> fast, 560 -> slow, 640 -> unknown
    assert nc.classify_mem_total_gb(480.0) == "fast"
    assert nc.classify_mem_total_gb(560.0) == "slow"
    assert nc.classify_mem_total_gb(640.0) == "unknown"


def test_classify_custom_bands():
    bands = (("tiny", 0.0, 100.0),)
    assert nc.classify_mem_total_gb(64.0, bands=bands) == "tiny"
    assert nc.classify_mem_total_gb(525.0, bands=bands) == "unknown"


def test_classify_invalid_input():
    assert nc.classify_mem_total_gb(None) == "unknown"
    assert nc.classify_mem_total_gb(float("nan")) == "unknown"
    assert nc.classify_mem_total_gb(-1.0) == "unknown"


def test_probe_from_file(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text(MEMINFO_525, encoding="utf-8")
    r = nc.probe(str(p))
    assert r["node_class"] == "fast"
    assert r["source"] == "meminfo"
    assert abs(r["mem_total_gb"] - 525.0) < 0.01


def test_probe_unavailable_path():
    r = nc.probe("/nonexistent/meminfo-xyz")
    assert r["node_class"] == "unknown"
    assert r["mem_total_gb"] is None
    assert r["source"] == "unavailable"


def test_probe_parse_failed(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemFree: 1 kB\n", encoding="utf-8")
    r = nc.probe(str(p))
    assert r["node_class"] == "unknown"
    assert r["source"] == "parse_failed"


def test_probe_deterministic(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text(MEMINFO_592, encoding="utf-8")
    assert nc.probe(str(p)) == nc.probe(str(p))


def test_cli_json_output(tmp_path, capsys):
    p = tmp_path / "meminfo"
    p.write_text(MEMINFO_592, encoding="utf-8")
    rc = nc.main(["--meminfo", str(p), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["node_class"] == "slow"
    assert data["mem_total_gb"] is not None
    assert data["source"] == "meminfo"


def test_cli_snippet():
    snip = nc.job_script_snippet()
    assert "node_class.json" in snip
    assert "probe" in snip


def test_probe_real_container():
    # The container itself is a valid probe target: fields must exist and
    # node_class must be one of the three generic names.
    r = nc.probe()
    assert set(r) == {"node_class", "mem_total_gb", "source"}
    assert r["node_class"] in {"fast", "slow", "unknown"}
    if r["source"] == "meminfo":
        assert r["mem_total_gb"] > 0

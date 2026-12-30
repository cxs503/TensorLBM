"""Tests for X174 stairstep estimation."""

import json
import sys
import pytest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from x174_stairstep_estimation import assemble, check, fit_p, estimate_L_for_2pct  # noqa: E402

OUT = _HERE.parent.parent / "docs" / "suboff_accuracy" / "X174_stairstep_estimation.json"


@pytest.fixture(scope="module")
def result():
    """Run assemble once for all tests."""
    r = assemble()
    assert not r.get("error"), f"assemble failed: {r['error']}"
    return r


def test_schema(result):
    assert result["schema"] == "suboff-acc/x174-stairstep-estimation/v1"


def test_p_range(result):
    p = result["p"]
    assert p is not None
    assert 0.5 <= p <= 2.0, f"p={p} outside [0.5, 2.0]"


def test_ct_monotonic(result):
    records = result["records"]
    valid = [r for r in records if r.get("finite")]
    valid.sort(key=lambda x: x["L"])
    cts = [r["ct"] for r in valid]
    for i in range(len(cts) - 1):
        assert cts[i] >= cts[i + 1], f"C_T not monotonic: {cts}"


def test_L_est_finite(result):
    assert result["L_for_2pct"] is not None
    assert result["L_for_2pct"] > 0


def test_sha256_consistency(result):
    assert "sha256" in result
    assert len(result["sha256"]) == 64


def test_check_rc():
    rc = check()
    assert rc == 0


def test_site_gate():
    import site_gate as sg
    for fpath in [OUT, _HERE / "x174_stairstep_estimation.py", _HERE / "x174_test_stairstep_estimation.py"]:
        if fpath.exists():
            assert sg.scan_strict(fpath.read_text(encoding="utf-8")) == [], f"site_gate failed for {fpath}"

#!/usr/bin/env python3
"""Tests for X337 eps sensitivity experiment.

Verifies:
1. Results JSON has correct structure and numbers.
2. Spread/mean >= 1% (hypothesis supported).
3. All arms non-stationary (CI95 > 1%).
4. C_T values are finite and positive.
5. Site gate passes on all new files.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

WORKTREE = Path(os.environ.get("WORKTREE", "/root/tp-agent/work/m37884"))
SRC = WORKTREE / "src"
TOOLS = WORKTREE / "tools" / "suboff_accuracy"
RESULTS_PATH = TOOLS / "x337_eps_sensitivity_results.json"

sys.path.insert(0, str(SRC))


def load_results():
    """Load results JSON."""
    with open(RESULTS_PATH) as f:
        return json.load(f)


def test_results_structure():
    """Test that results JSON has correct structure."""
    r = load_results()
    assert r["lane"] == "X337"
    assert r["kind"] == "hypothesis"
    assert r["target"] is None
    assert len(r["arms"]) == 3
    epsilons = [a["eps"] for a in r["arms"]]
    assert epsilons == [0.3, 0.5, 0.7]
    for arm in r["arms"]:
        assert "C_T_mean" in arm
        assert "stationary" in arm
        assert "ci95_pct" in arm
        assert "split_pct" in arm
        assert "trend_pct" in arm
        assert "wall_s" in arm
    print("PASS: test_results_structure")


def test_ct_values_finite_positive():
    """Test that all C_T values are finite and positive."""
    r = load_results()
    for arm in r["arms"]:
        ct = arm["C_T_mean"]
        assert math.isfinite(ct), f"C_T not finite for eps={arm['eps']}"
        assert ct > 0, f"C_T not positive for eps={arm['eps']}: {ct}"
    print("PASS: test_ct_values_finite_positive")


def test_spread_exceeds_gate():
    """Test that spread/mean >= 1% (hypothesis supported)."""
    r = load_results()
    spread = r["spread_pct"]
    assert spread >= 1.0, f"spread/mean={spread}% < 1% gate → hypothesis not supported"
    assert spread >= 10.0, f"spread/mean={spread}% is unexpectedly small"
    print(f"PASS: test_spread_exceeds_gate (spread/mean={spread:.2f}%)")


def test_all_non_stationary():
    """Test that all arms are non-stationary (CI95 > 1%)."""
    r = load_results()
    for arm in r["arms"]:
        assert not arm["stationary"], f"Arm eps={arm['eps']} should be non-stationary"
        assert arm["ci95_pct"] > 1.0, f"CI95={arm['ci95_pct']}% <= 1% for eps={arm['eps']}"
    print("PASS: test_all_non_stationary")


def test_ct_monotonic_with_eps():
    """Test that C_T increases monotonically with eps."""
    r = load_results()
    ct_values = [a["C_T_mean"] for a in r["arms"]]
    for i in range(len(ct_values) - 1):
        assert ct_values[i] < ct_values[i + 1], \
            f"C_T not monotonic: eps={r['arms'][i]['eps']} C_T={ct_values[i]} vs eps={r['arms'][i+1]['eps']} C_T={ct_values[i+1]}"
    print(f"PASS: test_ct_monotonic_with_eps ({ct_values})")


def test_verdict():
    """Test that verdict is SUPPORTED."""
    r = load_results()
    assert r["verdict"] == "SUPPORTED", f"Expected SUPPORTED, got {r['verdict']}"
    print("PASS: test_verdict")


def test_site_gate():
    """Run site_gate on all new files."""
    files = [
        str(TOOLS / "x337_eps_sensitivity.py"),
        str(RESULTS_PATH),
        str(WORKTREE / "docs" / "suboff_accuracy" / "X337_eps_sensitivity.md"),
    ]
    for fpath in files:
        if not os.path.exists(fpath):
            print(f"SKIP: {fpath} not found")
            continue
        result = subprocess.run(
            [sys.executable, "-c",
             f"import sys; sys.path.insert(0,'/root/tp-agent'); import site_gate as sg; print(sg.scan_strict(open(sys.argv[1],encoding='utf-8').read()))",
             fpath],
            capture_output=True, text=True
        )
        output = result.stdout.strip()
        assert output == "[]", f"site_gate failed for {fpath}: {output}"
    print("PASS: test_site_gate")


def test_selfcheck():
    """Self-check: verify numbers match expected ranges."""
    r = load_results()
    # eps=0.3: C_T should be ~0.27
    ct_03 = r["arms"][0]["C_T_mean"]
    assert 0.20 < ct_03 < 0.35, f"eps=0.3 C_T={ct_03} outside expected range [0.20, 0.35]"
    # eps=0.5: C_T should be ~0.51
    ct_05 = r["arms"][1]["C_T_mean"]
    assert 0.40 < ct_05 < 0.65, f"eps=0.5 C_T={ct_05} outside expected range [0.40, 0.65]"
    # eps=0.7: C_T should be ~0.93
    ct_07 = r["arms"][2]["C_T_mean"]
    assert 0.80 < ct_07 < 1.10, f"eps=0.7 C_T={ct_07} outside expected range [0.80, 1.10]"
    print("PASS: test_selfcheck")


def main():
    tests = [
        test_results_structure,
        test_ct_values_finite_positive,
        test_spread_exceeds_gate,
        test_all_non_stationary,
        test_ct_monotonic_with_eps,
        test_verdict,
        test_selfcheck,
        test_site_gate,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed+failed} tests passed")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""X300 tests: tau_eff clamp audit verification."""
import sys
import os
import json
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_clamp_found():
    from tools.suboff_accuracy.x300_tau_clamp_audit import audit_clamp
    res = audit_clamp()
    assert res["clamp_found"] is True
    assert res["clamp_value"] == 0.5001

def test_clamp_active_at_low_delta():
    from tools.suboff_accuracy.x300_tau_clamp_audit import audit_clamp
    res = audit_clamp()
    # Check that delta=6.928e-6 is clamped
    row = [r for r in res["impact_table"] if r["delta_nom"] == 6.928e-06][0]
    assert row["clamped"] is True
    assert row["re_ratio"] < 0.9999  # Significant reduction

def test_dynamic_probe():
    from tools.suboff_accuracy.x300_tau_clamp_audit import audit_clamp
    res = audit_clamp()
    dp = res["dynamic_probe"]
    assert dp["clamp_active"] is True
    assert dp["reduction_factor"] < 0.1  # ~10x reduction

def test_site_gate():
    import site_gate as sg
    with open(__file__, encoding='utf-8') as f:
        scan = sg.scan_strict(f.read())
    assert scan == [], f"Site gate failed: {scan}"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

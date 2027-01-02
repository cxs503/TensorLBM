"""Zero-shared independent re-verification tests for the merged SME F64 GEMM
dispatch in ``tensorlbm.gemm_step._mm_out`` (m37940 / PR #4786).

These tests do not reuse any helper from the original change: the reference is
a plain ``torch.mm`` computed here. They assert invariants (bitwise identity of
the default and opt-in-fallback paths, guard exceptions, and the stale-backup
audit), not merely code execution.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_TOOLS = REPO_ROOT / "tools"
_spec = importlib.util.spec_from_file_location(
    "m37940_sme_f64_verify",
    _TOOLS / "theme_suboff_0101_2039_12_m37940_sme_f64_verify.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_default_path_bitwise_identical_to_torch_mm():
    res = mod.run_checks()
    for s in res["shapes"]:
        assert s["default_bitwise_equal_torch_mm"] is True, s
        assert s["default_max_abs_diff"] == 0.0, s


def test_optin_fallback_bitwise_identical_and_kernel_unavailable():
    res = mod.run_checks()
    for s in res["shapes"]:
        # host has no SME -> the kernel entry point must decline (False)
        assert s["optin_sme_try_return"] is False, s
        # and the dispatcher must fall back to torch.mm bitwise
        assert s["optin_bitwise_equal_torch_mm"] is True, s
        assert s["optin_max_abs_diff"] == 0.0, s


def test_guards_overlap_and_shape():
    res = mod.run_checks()
    g = res["guards"]
    assert g["out_overlaps_a"] == "ValueError", g
    assert g["out_overlaps_x"] == "ValueError", g
    assert g["out_partial_overlap_a"] == "ValueError", g
    assert g["out_wrong_shape"] == "RuntimeError", g
    assert g["nonoverlap_control_bitwise"] is True, g
    assert g["pass"] is True, g


def test_premerge_snapshot_is_archived_outside_source():
    res = mod.run_checks()
    b = res["bak_audit"]
    assert b["bak_exists"] is True, b
    assert b["bak_rel"] == mod.ARCHIVED_BAK_REL, b
    assert b["archive_verified"] is True, b
    assert b["bak_equals_pre_merge"] is True, b
    assert b["bak_equals_post_merge"] is False, b
    assert b["source_backup_present"] is False, b
    assert b["stale_backup_defect"] is False, b


def test_all_pass_flag():
    res = mod.run_checks()
    assert res["all_pass"] is True, {
        "shapes": res["shapes"],
        "guards": res["guards"],
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

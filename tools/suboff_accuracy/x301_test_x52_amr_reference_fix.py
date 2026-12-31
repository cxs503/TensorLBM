"""X301 counterexample/contract tests for the X52-residual BARE_HULL guard.

Replays the 10 pre-declared configs (7 falsification set + 3 original-check
preservation controls) through the OLD validate (imported from current main)
and the FIXED validate (standalone reimplementation), and binds FIX_DIFF to
the current file state.  0 solver steps, 0 remote jobs.

Run:
    PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x301_test_x52_amr_reference_fix.py -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import sys

try:
    import pytest
except ImportError:  # node without pytest: fall back to built-in runner
    pytest = None

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "x301_x52_amr_reference_fix", _HERE / "x301_x52_amr_reference_fix.py"
)
x301 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x301)

from tensorlbm.suboff_amr_wallmodel_runner import SuboffAMRWallModelConfig  # noqa: E402


def _cfg(**kwargs) -> SuboffAMRWallModelConfig:
    return SuboffAMRWallModelConfig(**kwargs)


def _old_raises(cfg) -> bool:
    try:
        cfg.validate()
    except ValueError:
        return True
    return False


def _fixed_raises(cfg) -> bool:
    try:
        x301.validate_fixed(cfg)
    except ValueError:
        return True
    return False


# --- falsification set (prereg/X301.json) ---------------------------------


def test_bare_hull_default_reference_old_passes_fixed_raises():
    cfg = _cfg(hull_type="BARE_HULL")
    assert cfg.ct_reference == x301.AFF8_CT_REFERENCE  # inherited AFF-8 anchor
    assert _old_raises(cfg) is False  # defect reproduced: fail-open
    assert _fixed_raises(cfg) is True


def test_bare_hull_explicit_aff8_old_passes_fixed_raises():
    cfg = _cfg(hull_type="BARE_HULL", ct_reference=x301.AFF8_CT_REFERENCE)
    assert _old_raises(cfg) is False
    assert _fixed_raises(cfg) is True


def test_bare_hull_case_insensitive_old_passes_fixed_raises():
    cfg = _cfg(hull_type="bare_hull")
    assert _old_raises(cfg) is False
    assert _fixed_raises(cfg) is True


def test_bare_hull_aff1_reference_passes_both():
    cfg = _cfg(hull_type="BARE_HULL", ct_reference=x301.AFF1_CT_REFERENCE)
    assert _old_raises(cfg) is False
    assert _fixed_raises(cfg) is False


def test_full_default_reference_passes_both():
    cfg = _cfg()
    assert cfg.hull_type == "FULL"
    assert cfg.ct_reference == x301.AFF8_CT_REFERENCE  # consistent for FULL
    assert _old_raises(cfg) is False
    assert _fixed_raises(cfg) is False


def test_with_sail_default_reference_passes_both():
    cfg = _cfg(hull_type="WITH_SAIL")
    assert _old_raises(cfg) is False
    assert _fixed_raises(cfg) is False


def test_invalid_hull_type_raises_both():
    cfg = _cfg(hull_type="BARE")
    assert _old_raises(cfg) is True
    assert _fixed_raises(cfg) is True


# --- original-check preservation controls ----------------------------------


def test_invalid_mesh_source_raises_both():
    cfg = _cfg(mesh_source="other")
    assert _old_raises(cfg) is True
    assert _fixed_raises(cfg) is True


def test_invalid_levels_raises_both():
    cfg = _cfg(levels=3)
    assert _old_raises(cfg) is True
    assert _fixed_raises(cfg) is True


def test_invalid_averaging_window_raises_both():
    cfg = _cfg(warmup_steps=20000, steps=12000)
    assert _old_raises(cfg) is True
    assert _fixed_raises(cfg) is True


# --- FIX_DIFF binding -------------------------------------------------------


def _src() -> str:
    return open(_REPO / x301.SRC_PATH, encoding="utf-8").read()


def test_fix_diff_binds_current_file():
    sha = hashlib.sha256(_src().encode()).hexdigest()
    assert sha == x301.SRC_SHA256


def test_fix_diff_matches_stored_constant():
    assert x301.fix_diff(_src()) == x301.FIX_DIFF


def test_apply_fix_inserts_guard_and_compiles():
    fixed = x301.apply_fix(_src())
    assert fixed.count('self.hull_type.upper() == "BARE_HULL"') == 1
    assert "the dataclass default 0.003667 is the AFF-8 (full hull) anchor" in fixed
    compile(fixed, "fixed_suboff_amr_wallmodel_runner", "exec")


def _expect_value_error(fn):
    if pytest is not None:
        with pytest.raises(ValueError):
            fn()
        return
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError was not raised")


def test_apply_fix_fails_closed_on_missing_anchor():
    src = _src()
    mutated = src.replace(x301.ANCHOR_LINE, "            pass\n", 1)
    _expect_value_error(lambda: x301.apply_fix(mutated))


def test_selfcheck_pass():
    summary = x301.selfcheck()
    assert summary["selfcheck_pass"] is True
    assert summary["bare_hull_counterexamples_rejected_by_fixed"] == 3
    assert summary["bare_hull_counterexamples_rejected_by_old"] == 0
    assert summary["expected_mismatches"] == {}


def _main() -> int:
    """Fallback runner (no pytest dependency): executes every test_* function."""
    import traceback

    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    print(f"TOTAL passed={passed} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())

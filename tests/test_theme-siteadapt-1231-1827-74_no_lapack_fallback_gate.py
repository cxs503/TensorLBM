"""Strong no-LAPACK import gate for ``tensorlbm.solver3d``.

Why this file exists
--------------------
An independent audit of the merged gate
``tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py`` returned
*request changes* with two high findings:

* **F1** - the merged gate blocks only the numpy LAPACK entry points, so the
  torch candidate stays available and the pure-torch fallbacks are never
  executed (measured fallback count: 0).  Mutants M2, M3 and M5 survive it.
* **F2** - the merged gate purges ``sys.modules`` inside the test session, so
  an unrelated test that reads process-wide module state fails when it runs
  after the gate.
* **F4** - only one of its five tests carries a numeric comparison, and the
  module's own import-time rank contract is never re-checked, so the vacuous
  mutant M4 survives.

This gate closes those gaps without touching any existing test:

* every arm runs in a **fresh subprocess** (no session-level side effects);
* the double-blocked arm **A3** forces the pure-torch inverse *and* the
  pure-torch singular-value path, and the fallback calls are **counted**, so
  "the fallback ran" is measured instead of inferred;
* **A4** stubs the rank helper with a wrong rank, so the module-level
  ``rank == 19`` contract must reject the import (this is what kills M4);
* **A5** disables the pure-torch inverse under the double block, so the
  import must fail - the control that proves A3 really depends on the
  fallback;
* every arm asserts the numerical contract (rank 19 by a LAPACK-free pivoted
  elimination, two-sided identity residual <= 1e-10).

Thresholds are the module's own contract values and are not loosened here.

Run with::

    pytest tests/test_theme-siteadapt-1231-1827-74_no_lapack_fallback_gate.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER = REPO_ROOT / "tools" / "theme-siteadapt-1231-1827-74_no_lapack_arm.py"
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")

RESIDUAL_TOL = 1e-10  # the module's own ``_DEFAULT_TOL``; not loosened
RANK_EXPECTED = 19
MIN_PIVOT_RATIO = 1e-6  # keeps the pivoted rank check non-vacuous

_CACHE: dict[str, dict[str, Any]] = {}


def _run_arm(arm: str, *, use_cache: bool = True) -> dict[str, Any]:
    if use_cache and arm in _CACHE:
        return _CACHE[arm]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env.setdefault("OMP_NUM_THREADS", "1")
    completed = subprocess.run(
        [sys.executable, str(DRIVER), "--arm", arm],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=str(REPO_ROOT),
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"arm {arm}: driver exited with {completed.returncode}\n"
            f"stdout tail: {completed.stdout[-800:]}\n"
            f"stderr tail: {completed.stderr[-800:]}"
        )
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:  # pragma: no cover - defensive
        raise AssertionError(
            f"arm {arm}: driver did not emit JSON ({exc})\n"
            f"stdout tail: {completed.stdout[-800:]}"
        ) from exc
    if use_cache:
        _CACHE[arm] = payload
    return payload


def _counter(payload: dict[str, Any], group: str, key: str) -> int:
    return int(payload["counters"].get(group, {}).get(key, 0))


def _assert_contract(payload: dict[str, Any], arm: str) -> None:
    contract = payload["contract"]
    assert contract is not None, f"arm {arm}: no contract payload"
    assert contract["shape"] == [RANK_EXPECTED, RANK_EXPECTED], contract
    assert contract["inverse_shape"] == [RANK_EXPECTED, RANK_EXPECTED], contract
    assert contract["finite"] is True, contract
    assert contract["rank_pivoted"] == RANK_EXPECTED, contract
    assert contract["min_pivot_ratio"] > MIN_PIVOT_RATIO, contract
    assert contract["residual_right_max_abs"] <= RESIDUAL_TOL, contract
    assert contract["residual_left_max_abs"] <= RESIDUAL_TOL, contract
    assert contract["collide_mrt3d_callable"] is True, contract


def test_a0_baseline_import_contract() -> None:
    """Control arm: nothing blocked, the LAPACK-backed path is available."""
    payload = _run_arm("A0")
    assert payload["import_ok"] is True, payload
    _assert_contract(payload, "A0")
    used = sum(payload["counters"].get("attempts", {}).values()) + sum(
        payload["counters"].get("fallback", {}).values()
    )
    assert used >= 1, payload["counters"]


def test_a1_numpy_blocked_still_imports() -> None:
    """The audited gate's own mask: numpy LAPACK blocked, torch still open."""
    payload = _run_arm("A1")
    assert payload["import_ok"] is True, payload
    _assert_contract(payload, "A1")
    assert _counter(payload, "blocked", "np.linalg.inv") >= 1, payload["counters"]
    assert _counter(payload, "attempts", "torch.linalg.inv") >= 1, payload["counters"]


def test_a2_torch_blocked_forces_pure_torch_rank_fallback() -> None:
    """Blocking torch.linalg leaves the rank helper no LAPACK candidate."""
    payload = _run_arm("A2")
    assert payload["import_ok"] is True, payload
    _assert_contract(payload, "A2")
    assert _counter(payload, "blocked", "torch.linalg.svdvals") >= 1, payload["counters"]
    assert _counter(payload, "blocked", "torch.linalg.inv") >= 1, payload["counters"]
    assert _counter(payload, "fallback", "fallback.rank_svd") >= 1, payload["counters"]
    assert _counter(payload, "attempts", "np.linalg.inv") >= 1, payload["counters"]


def test_a3_double_block_reaches_both_pure_torch_fallbacks() -> None:
    """Both LAPACK families blocked: only the pure-torch fallbacks can work."""
    payload = _run_arm("A3")
    assert payload["import_ok"] is True, payload
    _assert_contract(payload, "A3")
    for key in ("torch.linalg.inv", "np.linalg.inv", "torch.linalg.svdvals"):
        assert _counter(payload, "blocked", key) >= 1, (key, payload["counters"])
    assert _counter(payload, "fallback", "fallback.inverse") >= 1, payload["counters"]
    assert _counter(payload, "fallback", "fallback.rank_svd") >= 1, payload["counters"]


def test_a4_rank_contract_is_enforced_at_import() -> None:
    """A wrong rank must make the import fail (kills the vacuous-contract mutant)."""
    payload = _run_arm("A4")
    assert payload["import_ok"] is False, payload
    assert payload["error_type"] == "AssertionError", payload
    assert "rank" in (payload["error_message"] or "").lower(), payload
    assert sum(payload["counters"].get("stub", {}).values()) >= 1, payload["counters"]


def test_a5_pure_torch_inverse_is_load_bearing() -> None:
    """Without the pure-torch inverse the double-blocked import must fail."""
    payload = _run_arm("A5")
    assert payload["import_ok"] is False, payload
    assert _counter(payload, "fallback", "fallback.inverse") >= 1, payload["counters"]
    assert _counter(payload, "blocked", "torch.linalg.inv") >= 1, payload["counters"]
    assert _counter(payload, "blocked", "np.linalg.inv") >= 1, payload["counters"]


def test_arms_run_in_subprocesses_and_leave_no_module_trace() -> None:
    """Running an arm must not add or purge anything in the parent session."""
    before = set(sys.modules)
    payload = _run_arm("A3", use_cache=False)
    after = set(sys.modules)
    assert payload["import_ok"] is True, payload
    added = sorted(name for name in after - before if name.startswith("tensorlbm"))
    assert added == [], f"gate leaked modules into the test session: {added}"
    assert "tensorlbm.solver3d" not in after - before


def test_every_arm_is_exercised() -> None:
    """Guards against an arm silently disappearing from the gate."""
    payloads = {arm: _run_arm(arm) for arm in ARMS}
    assert set(payloads) == set(ARMS)
    assert all(payload["arm"] == arm for arm, payload in payloads.items())
    assert payloads["A3"]["mask"]["block_np"] and payloads["A3"]["mask"]["block_torch"]


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    raise SystemExit(pytest.main([__file__, "-v"]))

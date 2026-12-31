"""Contract pins for the strict gate of the T09 geometry-sensitivity ranking artifact.

The audited artifact (``docs/evidence/ad_opt1/sensitivity_ranking_m37518.json``) ranks the
four bare-hull shape parameters by ``|g_ad * theta0|``.  This suite pins the properties of
the audit machinery delivered with it:

* a fresh recomputation of the audited configuration reproduces the recorded ``g_scaled``
  column and the recorded ranking order, and the AD gradients agree with central finite
  differences inside the predeclared ``1e-5`` tolerance;
* the recomputation is bitwise stable across thread counts;
* the ranking order is stable across the stored resolution / window-length sweep;
* the strict gate accepts a corrected artifact, rejects the table produced by the audited
  code path (loop-variable leak) and rejects every mutation of the predeclared matrix;
* the assertions of the audited test accept the leaked table, which is why the defect was
  not caught by the suite that produced the artifact.

The gate is loaded from the tool file by path because the file name carries the task key.
No test writes into the repository.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TOOL_PATH = ROOT / "tools" / "theme-adapp-1231-1719-48_t09_ranking_audit.py"
EVIDENCE_DIR = ROOT / "docs" / "evidence" / "adapp_1231_1719_48"
MERGED_ARTIFACT = ROOT / "docs" / "evidence" / "ad_opt1" / "sensitivity_ranking_m37518.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("t09_ranking_audit", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


audit = _load_tool()


@pytest.fixture(scope="module")
def arm() -> dict:
    """Fresh recomputation of the audited configuration (L=12, 10 steps, FP64)."""
    return audit.run_arm(12.0, 10, rel_step="1e-4", threads=4)


@pytest.fixture(scope="module")
def reference(arm: dict) -> dict:
    return audit.build_reference_artifact(arm, task_key="reference")


def test_hull_params_mirror() -> None:
    from tensorlbm.suboff_shape_opt import HULL_PARAMS

    assert tuple(HULL_PARAMS) == audit.HULL_PARAMS


def test_ad_matches_fd_within_predeclared_tolerance(arm: dict) -> None:
    for name in audit.HULL_PARAMS:
        row = arm["fd"][name]
        assert row["rel_err"] <= audit.TOL_REL_ERR, (name, row["rel_err"])
        recomputed = abs(row["g_fd"] - row["g_ad"]) / max(abs(row["g_ad"]), 1e-300)
        assert abs(recomputed - row["rel_err"]) <= 1e-12


def test_recomputation_is_bitwise_stable_across_thread_counts(arm: dict, tmp_path: Path) -> None:
    """A second, single-threaded run in a fresh interpreter reproduces the scalars bit for bit.

    The run happens in a subprocess: changing the thread count inside a process that has
    already executed a parallel region can stall the threading runtime, which would turn a
    determinism check into a hang.
    """
    out = tmp_path / "arm_t1.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--arm",
            "12",
            "10",
            str(out),
            "--threads",
            "1",
        ],
        check=True,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
    )
    other = json.loads(out.read_text(encoding="utf-8"))
    assert other["J"] == arm["J"]
    for name in audit.HULL_PARAMS:
        assert other["fd"][name]["g_ad"] == arm["fd"][name]["g_ad"], name


def test_stored_baseline_arm_matches_fresh_recomputation(arm: dict) -> None:
    stored = json.loads((EVIDENCE_DIR / "arm_L12_n10.json").read_text(encoding="utf-8"))
    assert stored["J"] == arm["J"]
    for name in audit.HULL_PARAMS:
        assert audit._rel_diff(stored["fd"][name]["g_ad"], arm["fd"][name]["g_ad"]) <= 1e-12


def test_recorded_scaled_column_and_order_reproduce(arm: dict) -> None:
    """The ranking itself survives; only the recorded ``g_ad`` column is corrupted."""
    merged = json.loads(MERGED_ARTIFACT.read_text(encoding="utf-8"))
    recomputed = {row["parameter"]: row for row in audit.derive_rows(arm)}
    assert [row["parameter"] for row in merged["ranking"]] == [
        row["parameter"] for row in audit.derive_rows(arm)
    ]
    for row in merged["ranking"]:
        ref = recomputed[row["parameter"]]
        assert audit._rel_diff(row["g_scaled"], ref["g_scaled"]) <= audit.TOL_REPRO


def test_audited_code_path_reproduces_the_leaked_column(arm: dict) -> None:
    """The leak is a property of the audited code path, not of a stale artifact."""
    table = audit.reproduce_dev_table(arm)
    assert len({row["g_ad"] for row in table}) == 1
    merged = json.loads(MERGED_ARTIFACT.read_text(encoding="utf-8"))
    merged_by_param = {row["parameter"]: row for row in merged["ranking"]}
    for row in table:
        recorded = merged_by_param[row["parameter"]]
        assert audit._rel_diff(row["g_ad"], recorded["g_ad"]) <= 1e-12
        assert audit._rel_diff(row["g_scaled"], recorded["g_scaled"]) <= audit.TOL_REPRO


def test_gate_accepts_the_reference_artifact(reference: dict, arm: dict) -> None:
    findings = audit.audit_artifact(reference, arm)
    assert audit.blocking(findings) == []
    codes = {f["code"] for f in findings}
    assert codes <= {"W01", "W02", "W03", "W04"}


def test_gate_rejects_the_leaked_table(arm: dict) -> None:
    table = audit.reproduce_dev_table(arm)
    artifact = audit.build_reference_artifact(arm, task_key="leaked")
    artifact["ranking"] = table
    codes = {f["code"] for f in audit.blocking(audit.audit_artifact(artifact, arm))}
    assert {"C08", "C09", "C11"} <= codes


def test_audited_assertions_accept_the_leaked_table(arm: dict) -> None:
    """Documents why the defect survived: the audited assertions never re-derive a value."""
    table = audit.reproduce_dev_table(arm)
    artifact = audit.build_reference_artifact(arm, task_key="leaked")
    artifact["ranking"] = table
    accepted, reasons = audit.dev_gate(artifact)
    assert accepted, reasons


def test_mutation_matrix_is_fully_rejected(reference: dict, arm: dict) -> None:
    summary = audit.run_selftest(reference, arm)
    assert summary["n_mutations"] >= 8
    assert summary["n_rejected"] == summary["n_mutations"]
    for row in summary["rows"]:
        assert set(row["expected_codes"]) <= set(row["blocking_codes"]), row


def test_dev_gate_false_accepts_are_recorded(reference: dict, arm: dict) -> None:
    summary = audit.run_selftest(reference, arm)
    assert summary["n_dev_gate_false_accepts"] >= 8


def test_stored_sweep_keeps_one_ranking_order() -> None:
    orders = set()
    for path in sorted(EVIDENCE_DIR.glob("arm_L*_n*.json")):
        if not audit._ARM_RE.match(path.name):
            continue
        stored = json.loads(path.read_text(encoding="utf-8"))
        rows = audit.derive_rows(stored)
        orders.add(tuple(row["parameter"] for row in rows))
    assert len(orders) == 1, orders


def test_stored_sweep_cross_checks_all_stay_inside_tolerance() -> None:
    for path in sorted(EVIDENCE_DIR.glob("arm_L*_n*.json")):
        if not audit._ARM_RE.match(path.name):
            continue
        stored = json.loads(path.read_text(encoding="utf-8"))
        for name in audit.HULL_PARAMS:
            assert stored["fd"][name]["rel_err"] <= audit.TOL_REL_ERR, (path.name, name)


def test_audit_evidence_is_consistent_with_the_gate(arm: dict) -> None:
    payload = json.loads((EVIDENCE_DIR / "audit_evidence.json").read_text(encoding="utf-8"))
    merged = json.loads(MERGED_ARTIFACT.read_text(encoding="utf-8"))
    findings = audit.audit_artifact(merged, arm)
    assert [f["code"] for f in findings] == [f["code"] for f in payload["findings"]]
    assert audit.blocking(findings), "the audited artifact must stay rejected by the strict gate"
    assert payload["selftest"]["n_rejected"] == payload["selftest"]["n_mutations"]


def test_gate_rejects_a_cross_check_free_artifact(reference: dict) -> None:
    artifact = copy.deepcopy(reference)
    for row in artifact["ranking"]:
        row.pop("g_fd", None)
        row.pop("rel_err", None)
    codes = {f["code"] for f in audit.blocking(audit.audit_artifact(artifact))}
    assert "C11" in codes

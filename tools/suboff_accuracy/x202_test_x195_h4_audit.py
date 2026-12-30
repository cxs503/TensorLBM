"""Regression and adversarial mutation tests for the X202 H4 harness audit."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if path not in sys.path:
        sys.path.insert(0, path)

import x202_x195_h4_audit as x  # noqa: E402

PAYLOAD = json.loads((REPO_ROOT / "docs/suboff_accuracy/X202_x195_h4_audit.json").read_text(encoding="utf-8"))


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(payload: dict[str, Any]) -> None:
        cursor: Any = payload
        parts = path.split(".")
        for part in parts[:-1]:
            cursor = cursor[int(part)] if isinstance(cursor, list) else cursor[part]
        if isinstance(cursor, list):
            cursor[int(parts[-1])] = value
        else:
            cursor[parts[-1]] = value

    return mutate


MUTATIONS = (
    _set("target.commit", "0" * 40),
    _set("target.tool_sha256", "0" * 64),
    _set("target.result_sha256", "0" * 64),
    _set("prereg.sha256", "0" * 64),
    _set("static_audit.variant_only_in_tag", False),
    _set("reduced_x195.C_T.equilibrium_inlet", PAYLOAD["reduced_x195"]["C_T"]["equilibrium_inlet"] + 1.0),
    _set("reduced_x195.max_abs_C_T_delta", 1.0),
    _set("real_x120.runs.equilibrium_inlet.ct_series.0", PAYLOAD["real_x120"]["runs"]["equilibrium_inlet"]["ct_series"][0] + 1.0),
    _set("real_x120.runs.baseline.stationarity.stationary", True),
    _set("synthetic_probe.rows.1.active", False),
    _set("adjudication.h4_confirmed_by_x195", True),
    _set("scope.solver_steps", PAYLOAD["scope"]["solver_steps"] + 1),
)


def _reverse_top_level(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: payload[key] for key in reversed(list(payload))}


def _reverse_target(payload: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    result["target"] = {key: result["target"][key] for key in reversed(list(result["target"]))}
    return result


def _reverse_scope(payload: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    result["scope"] = {key: result["scope"][key] for key in reversed(list(result["scope"]))}
    return result


def _json_roundtrip(payload: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))


LEGAL_CONTROLS = (
    _reverse_top_level,
    _reverse_target,
    _reverse_scope,
    _json_roundtrip,
)


def test_checked_in_evidence_validates() -> None:
    x.validate_payload(PAYLOAD)


def test_variant_has_exactly_one_tag_only_load() -> None:
    assert PAYLOAD["static_audit"]["variant_load_count"] == 1
    assert PAYLOAD["static_audit"]["variant_load_contexts"] == ["tag"]
    assert PAYLOAD["static_audit"]["variant_only_in_tag"] is True
    assert PAYLOAD["static_audit"]["config_has_variant_or_boundary_keyword"] is False


def test_archived_x195_zero_difference_is_real_but_inert() -> None:
    archived = PAYLOAD["archived_x195"]
    assert archived["configs_equal_except_tag_and_timing"] is True
    assert archived["max_abs_C_T_delta"] == 0.0
    assert set(archived["C_T"].values()) == {0.42334695536159705}


def test_reduced_x195_arms_are_bitwise_identical() -> None:
    reduced = PAYLOAD["reduced_x195"]
    assert reduced["max_abs_C_T_delta"] == 0.0
    assert len(set(reduced["C_T"].values())) == 1
    assert all("error" not in record["result"] for record in reduced["runs"].values())


@pytest.mark.parametrize("variant", x.VARIANTS[1:])
def test_real_boundary_variants_change_production_ct(variant: str) -> None:
    row = next(row for row in PAYLOAD["real_x120"]["pairwise"] if row["right"] == variant)
    assert row["max_abs_ct_delta"] > x.MIN_REAL_CT_DELTA


@pytest.mark.parametrize("variant", x.VARIANTS)
def test_every_real_arm_is_explicitly_unstationary(variant: str) -> None:
    stationarity = PAYLOAD["real_x120"]["runs"][variant]["stationarity"]
    assert stationarity["stationary"] is False
    assert stationarity["label"] == "未定常"
    assert stationarity["failed"] == "warmup_lt_2_ftt"


@pytest.mark.parametrize("variant", x.VARIANTS)
def test_every_real_arm_passes_geometry_gates(variant: str) -> None:
    assert PAYLOAD["real_x120"]["runs"][variant]["geometry"]["all_geometry_gates_pass"] is True


@pytest.mark.parametrize("variant", x.VARIANTS)
def test_real_ct_is_the_raw_series_mean(variant: str) -> None:
    run = PAYLOAD["real_x120"]["runs"][variant]
    assert run["C_T"] == sum(run["ct_series"]) / len(run["ct_series"])
    assert run["C_T_ref"] is None
    assert run["rel_err"] is None


def test_synthetic_nonbaseline_operators_are_active() -> None:
    probe = PAYLOAD["synthetic_probe"]
    assert probe["all_nonbaseline_active"] is True
    assert probe["all_contracts_pass"] is True
    assert all(row["active"] for row in probe["rows"][1:])


def test_no_remote_or_gpu_work_is_claimed() -> None:
    assert PAYLOAD["scope"]["remote_jobs"] == 0
    assert PAYLOAD["scope"]["gpu_jobs"] == 0
    assert PAYLOAD["scope"]["node_hours"] == 0.0
    assert PAYLOAD["scope"]["solver_steps"] == 360


def test_adjudication_refuses_h4_confirmation() -> None:
    adjudication = PAYLOAD["adjudication"]
    assert adjudication["label"] == "FALSIFIED_X195_H4_CONFIRMATION"
    assert adjudication["h4_confirmed_by_x195"] is False
    assert adjudication["x120_real_max_abs_ct_delta"] == PAYLOAD["real_x120"]["max_abs_ct_delta"]


@pytest.mark.parametrize("mutator", MUTATIONS, ids=[f"mutation_{index:02d}" for index in range(len(MUTATIONS))])
def test_predeclared_evidence_mutations_fail_closed(mutator: Callable[[dict[str, Any]], None]) -> None:
    payload = copy.deepcopy(PAYLOAD)
    mutator(payload)
    with pytest.raises(ValueError):
        x.validate_payload(payload)


@pytest.mark.parametrize("control", LEGAL_CONTROLS, ids=[f"legal_control_{index:02d}" for index in range(len(LEGAL_CONTROLS))])
def test_semantics_preserving_controls_are_accepted(control: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    x.validate_payload(control(copy.deepcopy(PAYLOAD)))


def test_cli_check_has_zero_solver_side_effects() -> None:
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/suboff_accuracy/x202_x195_h4_audit.py"), "--check"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "X202 --check PASS" in completed.stdout


def test_boolean_cannot_alias_zero_resource_counts() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["scope"]["remote_jobs"] = False
    with pytest.raises(ValueError):
        x.validate_payload(payload)


def test_boolean_cannot_alias_variant_load_count() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["static_audit"]["variant_load_count"] = True
    with pytest.raises(ValueError):
        x.validate_payload(payload)


def test_extra_nested_claim_key_is_rejected() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["target"]["engineering_approved"] = True
    with pytest.raises(ValueError):
        x.validate_payload(payload)


def test_extra_scope_key_is_rejected() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["scope"]["engineering_approved"] = True
    with pytest.raises(ValueError):
        x.validate_payload(payload)


def test_nonfinite_reduced_ct_is_rejected() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["reduced_x195"]["C_T"]["baseline"] = float("nan")
    with pytest.raises(ValueError):
        x.validate_payload(payload)


def test_boolean_cannot_alias_zero_node_hours() -> None:
    payload = copy.deepcopy(PAYLOAD)
    payload["scope"]["node_hours"] = False
    with pytest.raises(ValueError):
        x.validate_payload(payload)

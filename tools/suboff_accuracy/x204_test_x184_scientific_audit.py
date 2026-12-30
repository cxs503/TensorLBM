import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "x204_test_module", HERE / "x204_x184_scientific_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def canonical() -> dict:
    return audit.compute_audit()


@pytest.fixture(scope="module")
def stored() -> dict:
    return audit.load_json_strict(audit.REPO / audit.EVIDENCE_PATH)


def test_target_hashes_match_frozen_identities() -> None:
    assert audit.verify_target_identity() == {
        "commit": audit.TARGET_COMMIT,
        "sha256": {
            "source": "6038c118e915c502f209363f37e5b4d261c6095706976b716dbf6aa6408945e1",
            "results": "c8bf1e062724803cc6afe998ab0c36b85fa78df16b21fd49edad0eb4510fcdcc",
        },
    }


def test_old_fit_replay_matches_archived_values(canonical: dict) -> None:
    replay = canonical["old_model_replay"]
    assert replay["max_stored_identity_relative_error"] <= audit.IDENTITY_REL_TOL
    assert replay["fit"]["p"] == pytest.approx(1.2424622917132355, rel=1.0e-12)
    assert replay["fit"]["R2"] == pytest.approx(0.9865164619554193, rel=1.0e-12)


def test_old_ct_smooth_is_L1_scale_not_asymptote(canonical: dict) -> None:
    old = canonical["old_model_replay"]["fit"]
    assert old["limit_at_infinite_L"] == 0.0
    assert old["scale_at_L1"] == pytest.approx(math.exp(old["a"]), rel=1.0e-15)
    assert canonical["summary"]["ct_smooth_equals_C_at_L1"] == 0.0


def test_old_l_for_2pct_is_outside_domain_by_more_than_12x(canonical: dict) -> None:
    old = canonical["old_model_replay"]
    assert old["fit"]["l_for_2pct_relative_to_L1"] < 1.02
    assert old["extrapolation_factor_min_L_over_l2"] > 12.0
    assert old["gate"]["engineering_eligible"] is False
    assert "l_for_2pct_outside_observed_domain" in old["gate"]["reasons"]


@pytest.mark.parametrize("p", [0.01, 0.1, 0.5, 1.0, 1.2424622917132355, 2.0, 10.0, 100.0])
def test_old_l2_formula_is_always_below_observed_minimum(p: float) -> None:
    l2 = 1.02 ** (-1.0 / p)
    assert 0.0 < l2 < 1.02
    assert l2 < 12.0


def test_corrected_fit_has_nonzero_asymptote_and_out_of_domain_l2(canonical: dict) -> None:
    fit = canonical["asymptotic_model"]["full_fit"]
    assert fit["C_INF"] == pytest.approx(0.1732, rel=2.0e-3)
    assert fit["A"] == pytest.approx(116.98, rel=2.0e-3)
    assert fit["p"] == pytest.approx(1.8759, rel=2.0e-3)
    assert fit["l_for_2pct"] == pytest.approx(259.46, rel=2.0e-3)
    assert fit["l_for_2pct"] > 40.0


def test_leave_one_out_range_and_spread(canonical: dict) -> None:
    model = canonical["asymptotic_model"]
    assert model["l2_min"] == pytest.approx(126.28, rel=2.0e-3)
    assert model["l2_max"] == pytest.approx(358.40, rel=2.0e-3)
    assert model["l2_spread_ratio"] > 2.0
    assert len(model["leave_one_out"]) == 4


def test_canonical_corrected_fit_is_not_engineering_eligible(canonical: dict) -> None:
    gate = canonical["asymptotic_model"]["gate"]
    assert gate["engineering_eligible"] is False
    assert "l_for_2pct_outside_observed_domain" in gate["reasons"]
    assert "not_stationary" in gate["reasons"]
    assert "no_independent_smooth_reference" in gate["reasons"]
    assert "leave_one_out_spread_exceeds_2x" in gate["reasons"]


@pytest.mark.parametrize("index", range(8))
def test_synthetic_known_parameter_recovery(canonical: dict, index: int) -> None:
    control = canonical["synthetic_controls"][index]
    assert control["recovered"] is True
    assert max(control["relative_errors"].values()) <= audit.SYNTHETIC_REL_TOL
    assert control["old_gate"]["engineering_eligible"] is False


def test_synthetic_campaign_summary(canonical: dict) -> None:
    summary = canonical["summary"]
    assert summary["synthetic_recovered"] == summary["synthetic_total"] == 8
    assert summary["old_gate_false_accepts"] == 0


def test_legal_in_domain_stationary_control_is_accepted(canonical: dict) -> None:
    gate = canonical["gate_controls"]["legal_in_domain_stationary"]
    assert gate["engineering_eligible"] is True
    assert gate["reasons"] == []
    assert 12.0 <= gate["l_for_2pct"] <= 40.0


@pytest.mark.parametrize(
    "lengths,values",
    [
        ([], []),
        ([12.0, 20.0], [1.0, 0.5]),
        ([12.0, 12.0, 30.0], [1.0, 0.5, 0.3]),
        ([12.0, 20.0, 30.0], [1.0, 0.5]),
        ([12.0, 20.0, 30.0], [1.0, float("nan"), 0.3]),
        ([12.0, 20.0, 30.0], [1.0, float("inf"), 0.3]),
        ([12.0, 20.0, 30.0], [1.0, 0.0, 0.3]),
        ([12.0, -20.0, 30.0], [1.0, 0.5, 0.3]),
        ([12.0, True, 30.0], [1.0, 0.5, 0.3]),
    ],
)
def test_invalid_series_are_rejected(lengths: list, values: list) -> None:
    with pytest.raises(ValueError):
        audit.validate_series(lengths, values)


def test_gate_rejects_wrong_model() -> None:
    gate = audit.extrapolation_gate(
        model="C_T=exp(a)*L^-p",
        lengths=[12.0, 20.0, 30.0, 40.0],
        l_for_2pct=25.0,
        c_inf=0.2,
        stationary=True,
        independent_smooth_reference=True,
        loo_l2_values=[25.0] * 4,
    )
    assert gate["engineering_eligible"] is False
    assert "wrong_model" in gate["reasons"]


def test_gate_rejects_missing_asymptote() -> None:
    with pytest.raises(ValueError):
        audit.extrapolation_gate(
            model="C_T=C_INF+A*L^-p",
            lengths=[12.0, 20.0, 30.0, 40.0],
            l_for_2pct=25.0,
            c_inf=0.0,
            stationary=True,
            independent_smooth_reference=True,
            loo_l2_values=[25.0] * 4,
        )


def test_gate_rejects_unstationary_control() -> None:
    gate = audit.extrapolation_gate(
        model="C_T=C_INF+A*L^-p",
        lengths=[12.0, 20.0, 30.0, 40.0],
        l_for_2pct=25.0,
        c_inf=0.2,
        stationary=False,
        independent_smooth_reference=True,
        loo_l2_values=[25.0] * 4,
    )
    assert gate["engineering_eligible"] is False
    assert "not_stationary" in gate["reasons"]


def test_gate_rejects_large_leave_one_out_spread() -> None:
    gate = audit.extrapolation_gate(
        model="C_T=C_INF+A*L^-p",
        lengths=[12.0, 20.0, 30.0, 40.0],
        l_for_2pct=25.0,
        c_inf=0.2,
        stationary=True,
        independent_smooth_reference=True,
        loo_l2_values=[20.0, 21.0, 22.0, 50.0],
    )
    assert gate["engineering_eligible"] is False
    assert "leave_one_out_spread_exceeds_2x" in gate["reasons"]


def test_scope_has_no_solver_or_remote_claim(canonical: dict) -> None:
    assert canonical["scope"]["solver_steps"] == 0
    assert canonical["scope"]["remote_jobs"] == 0
    assert canonical["scope"]["physical_accuracy_claim"] is False
    assert canonical["scope"]["engineering_acceptance_claim"] is False


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"a": NaN}')


def test_stored_evidence_matches_deterministic_recomputation(canonical: dict, stored: dict) -> None:
    stored_payload = {key: value for key, value in stored.items() if key != "generated_at"}
    assert audit.canonical_sha256(stored_payload) == audit.canonical_sha256(canonical)


def test_markdown_contains_key_numbers_and_limits(canonical: dict) -> None:
    text = (audit.REPO / audit.REPORT_PATH).read_text(encoding="utf-8")
    assert "12.1927908323" in text
    assert "259.455548678" in text
    assert "126.275141331" in text
    assert "358.398419752" in text
    assert "not evaluated" in text
    assert "Independent review is pending" in text


def test_report_is_finite_json(canonical: dict) -> None:
    encoded = json.dumps(canonical, allow_nan=False)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded


def test_old_claim_gate_rejects_missing_l2() -> None:
    gate = audit.old_claim_gate([12.0, 20.0, 30.0, 40.0], {"model": "C_T=exp(a)*L^-p"})
    assert gate["engineering_eligible"] is False
    assert "missing_l_for_2pct" in gate["reasons"]

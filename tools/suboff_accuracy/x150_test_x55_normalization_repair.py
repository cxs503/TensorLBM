"""Invariant and adversarial tests for the X150 normalization repair proposal."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x150_x55_normalization_repair as x150  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x150.build_payload(ROOT)


@pytest.fixture(scope="module")
def real_case(payload: dict) -> dict:
    return x150.load_json(ROOT / x150.X48_REL)["cases"][0]


@pytest.fixture(scope="module")
def reference(payload: dict) -> dict:
    return payload["reference"]


@pytest.fixture(scope="module")
def analytic_area_m2(payload: dict) -> float:
    return float(payload["reference"]["analytic_area"]["analytic_richardson_m2"])


def test_real_area_methods_agree(payload: dict) -> None:
    area = payload["reference"]["analytic_area"]
    assert area["relative_difference"] <= 1.0e-8
    assert area["analytic_richardson_m2"] == pytest.approx(5.991554691192238, rel=1.0e-10)
    assert area["production_helper_m2"] == pytest.approx(5.99155468, rel=1.0e-8)


def test_summary_counts(payload: dict) -> None:
    assert payload["summary"]["n_cases"] == 4
    assert payload["summary"]["n_samples"] == 160
    assert payload["summary"]["n_summary_values"] == 8
    assert payload["summary"]["repair_proposal_valid"] is True
    assert payload["summary"]["existing_source_defect_present"] is True


def test_all_sample_forces_are_preserved(payload: dict) -> None:
    assert payload["summary"]["max_sample_force_relative_error"] <= 1.0e-12
    assert payload["summary"]["max_summary_force_relative_error"] <= 1.0e-12
    for case in payload["cases"]:
        coeff = case["coefficients"]
        q = coeff["dynamic_pressure"]
        area = coeff["area_analytic_lu2"]
        for row, ct in zip(case["inputs"]["raw_fx"], coeff["ct_series"], strict=True):
            assert ct * q * area == pytest.approx(row["fx"], rel=1.0e-12, abs=1.0e-15)


def test_all_new_identities_hold(payload: dict) -> None:
    assert payload["summary"]["max_new_identity_relative_error"] <= 1.0e-12
    for case in payload["cases"]:
        coeff = case["coefficients"]
        expected = coeff["area_pi_dl_lu2"] / coeff["area_analytic_lu2"]
        assert coeff["ct_tail"] / coeff["cd_tail"] == pytest.approx(expected, rel=1.0e-12)


def test_wsa_metadata_is_preserved(payload: dict) -> None:
    for case in payload["cases"]:
        coeff = case["coefficients"]
        assert coeff["area_wsa_lu2"] > coeff["area_analytic_lu2"]
        assert "S_analytic" in coeff["ct_normalization"]
        assert "area_ratio_pi_dl_over_analytic" in coeff


def test_correction_is_uniform_and_below_three_percent(payload: dict) -> None:
    values = [row["ct_correction_increase_pct"] for row in payload["migration_metrics"]]
    assert max(values) - min(values) <= 1.0e-12
    assert values[0] == pytest.approx(0.10757322831813632, rel=0.0, abs=1.0e-12)
    assert payload["summary"]["normalization_bias_below_3pct"] is True


def test_patch_is_six_hunks_and_applies(payload: dict) -> None:
    check = payload["patch_check"]
    assert check["hunks"] == 6
    assert check["git_apply_check_rc"] == 0
    assert check["temporary_apply_rc"] == 0
    assert check["py_compile_rc"] == 0
    assert "x48_fast_force_ct.py" in payload["patch"]
    assert "x55_normalization_provenance.py" in payload["patch"]


def test_modified_sources_do_not_touch_worktree() -> None:
    paths = [ROOT / x150.X48_SOURCE_REL, ROOT / x150.X55_SOURCE_REL]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    modified = x150.modified_sources(ROOT)
    after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    assert before == after
    assert modified[x150.X48_SOURCE_REL.as_posix()] != paths[0].read_text(encoding="utf-8")
    assert modified[x150.X55_SOURCE_REL.as_posix()] != paths[1].read_text(encoding="utf-8")


def test_payload_is_deterministic(payload: dict) -> None:
    assert x150.build_payload(ROOT) == payload


def test_source_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_scope_records_no_computation(payload: dict) -> None:
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["scope"]["node_hours"] == 0.0
    assert payload["scope"]["stationarity_assessed"] is False
    assert payload["scope"]["physical_accuracy_claim"] is False


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x150.write_evidence(payload, out, md_out)
    assert x150.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x150.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x150.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_samples"] = 159
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x150.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x150.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x150.check_evidence(out, md_out)


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x150.render_markdown(payload)
    assert "160" in text
    assert "0.107573" in text
    assert "**<3%**" in text
    assert "not evaluated" in text
    assert "pending independent review" in text


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        x150.load_json(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + constant + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x150.load_json(path)


@pytest.mark.parametrize("value", [True, False, "1", None, math.nan, math.inf])
def test_number_rejects_bool_string_and_nonfinite(value: object) -> None:
    with pytest.raises(ValueError):
        x150._number("value", value)


@pytest.mark.parametrize("value", [True, 1.0, "1", -1])
def test_integer_rejects_bool_float_string_and_negative(value: object) -> None:
    with pytest.raises(ValueError):
        x150._integer("value", value)


@pytest.mark.parametrize("name", ["L12", "L12_other", "L-12_uniform", "L12_uniform_extra"])
def test_case_length_rejects_malformed_names(name: str) -> None:
    with pytest.raises(ValueError):
        x150._case_length(name)


def test_migration_rejects_mixed_normalization_label(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_normalization"] = "C_T uses experimental S_WSA and S_analytic"
    with pytest.raises(ValueError, match="ambiguous"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_already_analytic_label(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_normalization"] = "C_T uses S_analytic"
    with pytest.raises(ValueError, match="experimental-WSA"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_wsa_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["area_wsa_lu2"] *= 1.01
    with pytest.raises(ValueError, match="experimental WSA"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_pidl_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["area_pi_dl_lu2"] *= 1.01
    with pytest.raises(ValueError, match="piDL area"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_dynamic_pressure_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["dynamic_pressure"] *= 1.01
    with pytest.raises(ValueError, match="dynamic pressure"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_hull_length_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["inputs"]["sres"]["L"] += 1.0
    with pytest.raises(ValueError, match="hull length"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_series_length_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_series"].pop()
    with pytest.raises(ValueError, match="ct_series"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_raw_force_length_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["inputs"]["raw_fx"].pop()
    with pytest.raises(ValueError, match="length 39"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_raw_force_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["inputs"]["raw_fx"][0]["fx"] *= 1.01
    with pytest.raises(ValueError, match="C_T force"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_tail_summary_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_tail"] *= 1.01
    with pytest.raises(ValueError, match="C_T tail"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_mean_summary_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_series_mean"] *= 1.01
    with pytest.raises(ValueError, match="C_T mean"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_identity_mismatch(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["cd_tail"] *= 1.01
    with pytest.raises(ValueError, match="C_D tail"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_nonfinite_series(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["coefficients"]["ct_series"][0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_invalid_tail_rows(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["inputs"]["tail_rows"] = 0
    with pytest.raises(ValueError, match="tail_rows"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_migration_rejects_non_dense_steps(real_case: dict, reference: dict, analytic_area_m2: float) -> None:
    case = copy.deepcopy(real_case)
    case["inputs"]["raw_fx"][1]["step"] = 3
    with pytest.raises(ValueError, match="dense and one-based"):
        x150.migrate_case(case, reference, analytic_area_m2)


def test_cli_check_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x150.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x150.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out

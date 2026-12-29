"""Invariant, provenance, and mutation tests for the X55 area-convention gate."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x55_normalization_provenance as x55  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _synthetic_repo(
    tmp_path: Path,
    *,
    x48_area: str = "analytic",
    benchmark_area: str = "analytic",
    x48_claims_protocol: bool = False,
) -> Path:
    root = tmp_path / "repo"
    length_m = 4.356
    wsa_m2 = 5.998
    analytic_m2 = 5.991554691526388
    r_over_l = 1.0 / 17.14
    _save(
        root / x55.CASE_REL,
        {
            "reference_recomputation_paths": {
                "conventions": {"L_max_m": length_m, "WSA_m2": wsa_m2}
            }
        },
    )
    _save(
        root / x55.X01_REL,
        {"anchor": {"conventions": [{"area_m2": wsa_m2}, {"area_m2": analytic_m2}]}},
    )
    cases = []
    for name, hull_length in (
        ("L12_uniform", 12.0),
        ("L12_rest", 12.0),
        ("L20_uniform", 20.0),
        ("L20_rest", 20.0),
    ):
        area_m2 = wsa_m2 if x48_area == "wsa" else analytic_m2
        area = area_m2 * (hull_length / length_m) ** 2
        area_pi_dl = 2.0 * math.pi * r_over_l * hull_length**2
        ct = 4.0
        cd = ct * area / area_pi_dl
        normalization = (
            "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic_bare_hull)"
            if x48_area == "analytic"
            else "C_T = fx / (0.5 * rho0 * u_in^2 * S_WSA)"
        )
        cases.append(
            {
                "name": name,
                "coefficients": {
                    "area_wsa_lu2": area,
                    "area_pi_dl_lu2": area_pi_dl,
                    "ct_tail": ct,
                    "cd_tail": cd,
                    "ct_normalization": normalization,
                },
            }
        )
    _save(root / x55.X48_REL, {"cases": cases})
    source = root / x55.X48_SOURCE_REL
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        '"""protocol-basis C_T"""\n' if x48_claims_protocol else '"""diagnostic C_T"""\n',
        encoding="utf-8",
    )
    for index, rel in enumerate(x55.BENCHMARK_RUN_RELS):
        hull_length = 30.0 if index == 1 else 40.0
        area_m2 = wsa_m2 if benchmark_area == "wsa" else analytic_m2
        _save(
            root / rel,
            {
                "configuration": {
                    "hull_length": hull_length,
                    "reference_area_convention": "analytic bare hull (refs_lock)",
                },
                "benchmark_meta": {"wsa_m2": wsa_m2},
                "result": {
                    "reference_area": area_m2 * (hull_length / length_m) ** 2,
                },
            },
        )
    return root


def _checks(report: dict) -> dict[str, dict]:
    return {item["name"]: item for item in report["hypothesis_checks"]}


def test_real_audit_summary_and_blocking_disposition() -> None:
    report = x55.audit_repo(ROOT)
    summary = report["summary"]
    assert summary["x48_cases"] == 4
    assert summary["x48_cases_using_experimental_wsa"] == 4
    assert summary["x48_cases_using_analytic_area"] == 0
    assert summary["benchmark_runs"] == 4
    assert summary["benchmark_runs_using_analytic_area"] == 4
    assert summary["hypothesis_checks_passed"] == summary["hypothesis_checks_total"] == 14
    assert summary["blocking_findings"] == 1
    assert summary["gate_pass"] is False


def test_independent_area_matches_published_x01() -> None:
    report = x55.audit_repo(ROOT)
    assert report["summary"]["analytic_vs_x01_relative_error"] <= 1.0e-9
    assert report["integration"]["production_relative_difference"] <= 1.0e-8


def test_real_x48_correction_is_uniform_and_algebraically_consistent() -> None:
    report = x55.audit_repo(ROOT)
    shifts = {item["ct_correction_increase_pct"] for item in report["x48_cases"]}
    assert len(shifts) == 1
    shift = shifts.pop()
    assert shift == pytest.approx(0.10757322831813632, rel=0.0, abs=1.0e-12)
    for item in report["x48_cases"]:
        assert item["ct_tail_analytic_basis"] == pytest.approx(
            x55.convert_ct(
                item["ct_tail_recorded"],
                from_area_m2=item["recorded_area_lu2"],
                to_area_m2=item["expected_analytic_area_lu2"],
            ),
            rel=0.0,
            abs=1.0e-14,
        )


def test_real_benchmark_reference_areas_are_analytic_not_wsa() -> None:
    report = x55.audit_repo(ROOT)
    for item in report["benchmark_runs"]:
        assert item["uses_analytic_area"] is True
        assert item["uses_experimental_wsa"] is False
        assert item["analytic_relative_error"] <= 1.0e-8
        assert item["experimental_wsa_relative_error"] > 1.0e-3


def test_real_x48_source_claim_is_bound_by_hash() -> None:
    report = x55.audit_repo(ROOT)
    assert report["x48_source_claims_protocol_basis"] is True
    source = next(item for item in report["inputs"] if item["path"] == x55.X48_SOURCE_REL.as_posix())
    assert len(source["sha256"]) == 64


def test_build_outputs_are_deterministic(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    json_path = tmp_path / "out/evidence.json"
    md_path = tmp_path / "out/evidence.md"
    first = x55.build_outputs(root, json_path, md_path)
    first_json = json_path.read_bytes()
    first_md = md_path.read_bytes()
    second = x55.build_outputs(root, json_path, md_path)
    assert first == second
    assert json_path.read_bytes() == first_json
    assert md_path.read_bytes() == first_md


def test_markdown_contains_key_numbers_and_fail_closed_result(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path, x48_area="wsa", x48_claims_protocol=True)
    report = x55.audit_repo(root)
    text = x55.render_markdown(report)
    assert "0.107573" in text
    assert "4/4" in text
    assert "Gate result: **FAIL**" in text
    assert "Independent review is pending" in text


@pytest.mark.parametrize("length", [0.0, -1.0, float("nan"), float("inf")])
def test_integrate_rejects_invalid_length(length: float) -> None:
    with pytest.raises(ValueError):
        x55.integrate_analytic_area(length)


@pytest.mark.parametrize("samples", [None, True, 8, 16.5, "bad"])
def test_integrate_rejects_invalid_samples(samples: object) -> None:
    with pytest.raises(ValueError):
        x55.integrate_analytic_area(samples=samples)  # type: ignore[arg-type]


def test_area_conventions_match_closed_form_ratios() -> None:
    values = x55.area_conventions(
        length_m=4.356,
        wsa_m2=5.998,
        analytic_m2=5.991554691526388,
        r_over_l=1.0 / 17.14,
    )
    assert values["pi_dl_solver_radius_m2"] == pytest.approx(6.955763269708959, rel=1.0e-14)
    assert values["pi_dl_darpa_diameter_m2"] == pytest.approx(6.951867020310866, rel=1.0e-14)
    assert values["wsa_excess_over_analytic_pct"] == pytest.approx(0.10757322273511338, rel=1.0e-12)
    assert values["ct_wsa_relative_bias_pct"] == pytest.approx(-0.10745762710256956, rel=1.0e-12)


def test_convert_ct_round_trip_and_invalid_inputs() -> None:
    value = x55.convert_ct(4.0, from_area_m2=6.0, to_area_m2=5.0)
    assert value == pytest.approx(4.8)
    back = x55.convert_ct(value, from_area_m2=5.0, to_area_m2=6.0)
    assert back == pytest.approx(4.0)
    with pytest.raises(ValueError):
        x55.convert_ct(-1.0, from_area_m2=6.0, to_area_m2=5.0)
    with pytest.raises(ValueError):
        x55.convert_ct(1.0, from_area_m2=0.0, to_area_m2=5.0)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("L12_uniform", 12.0), ("L20_rest", 20.0), ("L240_uniform", 240.0)],
)
def test_case_length_parser(name: str, expected: float) -> None:
    assert x55._case_length_lu(name) == expected


@pytest.mark.parametrize("name", ["L12", "L12_other", "L12_uniform_extra", "L-12_uniform"])
def test_case_length_parser_rejects_malformed_names(name: str) -> None:
    with pytest.raises(ValueError):
        x55._case_length_lu(name)


def test_clean_synthetic_repo_passes_gate(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    report = x55.audit_repo(root)
    assert report["summary"]["gate_pass"] is True
    assert report["summary"]["blocking_findings"] == 0
    assert all(item["pass"] for item in report["compliance_checks"])


def test_wsa_normalized_x48_fails_closed(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path, x48_area="wsa", x48_claims_protocol=True)
    report = x55.audit_repo(root)
    assert report["summary"]["gate_pass"] is False
    assert report["summary"]["x48_cases_using_experimental_wsa"] == 4
    assert report["findings"][0]["blocking"] is True


def test_wsa_normalized_benchmark_fails_closed(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path, benchmark_area="wsa")
    report = x55.audit_repo(root)
    assert report["summary"]["gate_pass"] is False
    assert report["summary"]["benchmark_runs_using_analytic_area"] == 0
    assert report["compliance_checks"][1]["pass"] is False


def test_x48_identity_mutation_is_detected(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    path = root / x55.X48_REL
    data = _load(path)
    data["cases"][0]["coefficients"]["cd_tail"] *= 1.01
    _save(path, data)
    report = x55.audit_repo(root)
    check = _checks(report)["L12_uniform:ct_cd_identity"]
    assert check["pass"] is False
    assert check["actual"] > 1.0e-3


def test_benchmark_area_mutation_is_detected(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    path = root / x55.BENCHMARK_RUN_RELS[0]
    data = _load(path)
    data["result"]["reference_area"] *= 1.01
    _save(path, data)
    report = x55.audit_repo(root)
    item = report["benchmark_runs"][0]
    assert item["uses_analytic_area"] is False
    assert item["analytic_relative_error"] > 1.0e-3


def test_source_hash_change_changes_evidence(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    before = x55.audit_repo(root)
    source = root / x55.X48_SOURCE_REL
    source.write_text(source.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
    after = x55.audit_repo(root)
    before_hash = next(item["sha256"] for item in before["inputs"] if item["path"] == x55.X48_SOURCE_REL.as_posix())
    after_hash = next(item["sha256"] for item in after["inputs"] if item["path"] == x55.X48_SOURCE_REL.as_posix())
    assert before_hash != after_hash


def test_check_outputs_returns_one_for_reproduced_findings(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path, x48_area="wsa", x48_claims_protocol=True)
    json_path = tmp_path / "out/evidence.json"
    md_path = tmp_path / "out/evidence.md"
    x55.build_outputs(root, json_path, md_path)
    assert x55.check_outputs(root, json_path, md_path) == 1


def test_check_outputs_returns_zero_for_clean_repo(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    json_path = tmp_path / "out/evidence.json"
    md_path = tmp_path / "out/evidence.md"
    x55.build_outputs(root, json_path, md_path)
    assert x55.check_outputs(root, json_path, md_path) == 0


def test_check_outputs_returns_two_for_tampered_evidence(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    json_path = tmp_path / "out/evidence.json"
    md_path = tmp_path / "out/evidence.md"
    x55.build_outputs(root, json_path, md_path)
    data = _load(json_path)
    data["summary"]["gate_pass"] = False
    _save(json_path, data)
    assert x55.check_outputs(root, json_path, md_path) == 2


def test_check_outputs_returns_two_for_missing_evidence(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    assert x55.check_outputs(root, tmp_path / "missing.json", tmp_path / "missing.md") == 2


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        x55._load_json(path)


def test_non_object_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        x55._load_json(path)


def test_pointer_get_supports_escaped_tokens() -> None:
    document = {"a/b": {"~key": [3.0]}}
    assert x55._pointer_get(document, "/a~1b/~0key/0") == 3.0


def test_deepcopy_prevents_case_mutation(tmp_path: Path) -> None:
    root = _synthetic_repo(tmp_path)
    path = root / x55.X48_REL
    before = copy.deepcopy(_load(path))
    x55.audit_repo(root)
    assert _load(path) == before

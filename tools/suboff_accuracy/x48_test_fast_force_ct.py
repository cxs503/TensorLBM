"""Invariant and mutation tests for the X48 force-history/C_T audit."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x48_fast_force_ct as x48  # noqa: E402


def _rows(n: int = 40) -> list[x48.FxRow]:
    return [
        x48.FxRow(step=i, fx=0.01 + 1.0e-5 * i, fy=-2.0e-5 * i, fz=3.0e-6 * i)
        for i in range(1, n + 1)
    ]


def _sres(rows: list[x48.FxRow], *, length: float = 12.0) -> dict:
    tail = rows[-max(1, len(rows) // 10) :]
    values = [row.fx for row in tail]
    nz = ny = int(round(2.1 * length))
    nx = int(round(6.0 * length))
    return {
        "tag": "synthetic",
        "L": length,
        "grid": [nz, ny, nx],
        "n_cells": nz * ny * nx,
        "P": 1,
        "init": "uniform",
        "tau": 0.50018,
        "u_in": 0.06,
        "re": 1000.0,
        "eps": 0.5,
        "steps": rows[-1].step,
        "finite": True,
        "r_over_l": 0.0585,
        "fx_last": rows[-1].fx,
        "fx_mean_tail": sum(values) / len(values),
        "fx_min_tail": min(values),
        "fx_max_tail": max(values),
    }


def _text(record: dict, rows: list[x48.FxRow] | None = None) -> str:
    rows = rows or _rows()
    fx_lines = "".join(
        f"FX step={row.step} fx={row.fx:.6e} fy={row.fy:.6e} fz={row.fz:.6e}\n"
        for row in rows
    )
    return fx_lines + "SRES " + json.dumps(record) + "\nSDONE\n"


def _fx_text(rows: list[x48.FxRow]) -> str:
    return "".join(f"{row.step} {row.fx:.17g} {row.fy:.17g} {row.fz:.17g}\n" for row in rows)


def _audit(
    rows: list[x48.FxRow] | None = None,
    record: dict | None = None,
    stdout_rows: list[x48.FxRow] | None = None,
):
    reference = x48.load_reference()
    rows = rows or _rows()
    return x48.audit_case(
        "synthetic",
        record if record is not None else _sres(rows),
        rows,
        reference,
        rho0=1.0,
        log_every=1,
        stdout_rows=stdout_rows or rows,
    )


def _failed_checks(report: dict) -> set[str]:
    return {item["name"] for item in report["checks"] if not item["pass"]}


def test_reference_values_are_pointer_bound_to_repository_json() -> None:
    ref = x48.load_reference()
    assert ref.wsa_m2 == pytest.approx(5.998, rel=0.0, abs=0.0)
    assert ref.length_m == pytest.approx(4.356, rel=0.0, abs=0.0)
    assert ref.ct_ref == pytest.approx(0.0031420662705313055, rel=1.0e-15)
    assert ref.sources["wsa_m2"]["pointer"].endswith("/WSA_m2")
    assert ref.sources["ct_ref"]["pointer"].endswith("/CT_ref_S0")
    assert all(len(source["sha256"]) == 64 for source in ref.sources.values())


def test_valid_force_history_passes_every_integrity_check() -> None:
    report = _audit()
    assert report["summary"]["integrity_pass"] is True
    assert report["summary"]["n_pass"] == report["summary"]["n_checks"]
    assert report["summary"]["max_fx_summary_scaled_error"] <= 1.0e-12
    assert report["summary"]["ct_over_cd_scaled_error"] <= 1.0e-12


def test_seven_digit_serialization_is_bounded_but_not_exact() -> None:
    full = [
        x48.FxRow(i, 0.01234567890123 + i * 1.23456789e-5, -i * 3.456789123e-6, i * 7.891234567e-7)
        for i in range(1, 41)
    ]
    rounded = [
        x48.FxRow(row.step, float(format(row.fx, ".7e")), float(format(row.fy, ".7e")), float(format(row.fz, ".7e")))
        for row in full
    ]
    report = x48.audit_case(
        "rounded", _sres(full), rounded, x48.load_reference(),
        history_tolerance=1.0e-7, stdout_rows=full,
    )
    assert report["summary"]["integrity_pass"] is True
    assert report["summary"]["max_fx_summary_scaled_error"] > 1.0e-12
    assert report["summary"]["max_fx_summary_scaled_error"] <= 1.0e-7
    assert report["summary"]["ct_over_cd_scaled_error"] <= 1.0e-12


def test_coefficient_ratio_is_exactly_the_area_ratio() -> None:
    report = _audit()
    coeff = report["coefficients"]
    assert coeff["ct_over_cd_measured"] == pytest.approx(
        coeff["area_ratio_pi_dl_over_wsa"], rel=1.0e-15
    )
    assert coeff["normalization_increase_pct"] == pytest.approx(
        100.0 * (coeff["area_ratio_pi_dl_over_wsa"] - 1.0), rel=1.0e-15
    )
    assert coeff["pi_dl_mislabel_bias_pct"] == pytest.approx(
        100.0 * (1.0 / coeff["area_ratio_pi_dl_over_wsa"] - 1.0), rel=1.0e-15
    )
    assert coeff["normalization_increase_pct"] > 16.0
    assert coeff["pi_dl_mislabel_bias_pct"] < -13.0


def test_scope_explicitly_disclaims_stationarity_and_physical_accuracy() -> None:
    report = _audit()
    assert report["scope"]["stationarity_assessed"] is False
    assert report["scope"]["physical_accuracy_claim"] is False
    assert report["scope"]["full_history_hash_verified_against_solver"] is False
    assert report["coefficients"]["anchor_error_is_diagnostic_only"] is True


def test_parse_sres_requires_exactly_one_record_and_final_done() -> None:
    record = _sres(_rows())
    parsed, meta = x48.parse_sres(_text(record))
    assert parsed == record
    assert meta == {"n_sres": 1, "final_sdone": True}
    with pytest.raises(ValueError, match="final SDONE"):
        x48.parse_sres("SRES " + json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="exactly one"):
        x48.parse_sres("SRES " + json.dumps(record) + "\nSRES " + json.dumps(record) + "\nSDONE\n")
    with pytest.raises(ValueError, match="follows SDONE"):
        x48.parse_sres(_text(record) + "trailing\n")


def test_parse_fx_stdout_accepts_production_lines_and_rejects_malformed() -> None:
    rows = x48.parse_fx_stdout(_text(_sres(_rows())))
    assert len(rows) == 40
    assert rows[0].step == 1
    assert rows[-1].step == 40
    with pytest.raises(ValueError, match="malformed FX"):
        x48.parse_fx_stdout("FX step=1 fx=1 fy=0\n")
    with pytest.raises(ValueError, match="no FX rows"):
        x48.parse_fx_stdout("SRES {}\nSDONE\n")


def test_parse_fx_accepts_production_header() -> None:
    rows = x48.parse_fx_text("# step fx fy fz\n" + _fx_text(_rows()))
    assert len(rows) == 40
    assert rows[0].step == 1
    assert rows[-1].step == 40


def test_parse_fx_rejects_malformed_nonfinite_and_empty_histories() -> None:
    with pytest.raises(ValueError, match="expected 4 columns"):
        x48.parse_fx_text("1 2 3\n")
    with pytest.raises(ValueError, match="step must be an integer"):
        x48.parse_fx_text("1.0 2 3 4\n")
    with pytest.raises(ValueError, match="must be finite"):
        x48.parse_fx_text("1 nan 2 3\n")
    with pytest.raises(ValueError, match="empty"):
        x48.parse_fx_text("\n")


def test_expected_logging_schedule_includes_first_interval_and_last() -> None:
    assert x48.expected_logged_steps(10, 3) == [1, 3, 6, 9, 10]
    assert x48.expected_logged_steps(10, 1) == list(range(1, 11))
    assert x48.expected_logged_steps(3, 10) == [1, 3]


def test_truncated_history_is_rejected() -> None:
    rows = _rows()[:-1]
    assert "logged_step_schedule" in _failed_checks(_audit(rows=rows, record=_sres(_rows())))


def test_duplicate_step_is_rejected() -> None:
    rows = _rows()
    rows[10] = x48.FxRow(rows[9].step, rows[10].fx, rows[10].fy, rows[10].fz)
    failed = _failed_checks(_audit(rows=rows))
    assert "logged_step_schedule" in failed
    assert "steps_strictly_increasing" in failed


def test_stdout_fx_mismatch_is_rejected() -> None:
    rows = _rows()
    stdout_rows = list(rows)
    first = stdout_rows[0]
    stdout_rows[0] = x48.FxRow(first.step, first.fx + 1.0e-3, first.fy, first.fz)
    failed = _failed_checks(_audit(rows=rows, record=_sres(rows), stdout_rows=stdout_rows))
    assert "stdout_values_match_fx_file" in failed


def test_tampered_fx_last_is_rejected() -> None:
    record = _sres(_rows())
    record["fx_last"] += 1.0e-6
    assert "fx_last_matches_history" in _failed_checks(_audit(record=record))


@pytest.mark.parametrize("key", ["fx_mean_tail", "fx_min_tail", "fx_max_tail"])
def test_tampered_tail_statistics_are_rejected(key: str) -> None:
    record = _sres(_rows())
    record[key] += 1.0e-6
    assert f"{key}_matches_history" in _failed_checks(_audit(record=record))


def test_tampered_cell_count_is_rejected() -> None:
    record = _sres(_rows())
    record["n_cells"] += 1
    assert "grid_cell_count" in _failed_checks(_audit(record=record))


def test_nonfinite_summary_flag_is_rejected() -> None:
    record = _sres(_rows())
    record["finite"] = False
    assert "sres_finite_flag" in _failed_checks(_audit(record=record))


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_radius_is_rejected(value: float) -> None:
    record = _sres(_rows())
    record["r_over_l"] = value
    with pytest.raises(ValueError, match="r_over_l"):
        _audit(record=record)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, None])
def test_invalid_positive_integers_are_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        x48._positive_int("value", value)


def test_cli_check_returns_zero_for_valid_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sres = tmp_path / "case.sres.txt"
    fx = tmp_path / "case.fx.txt"
    sres.write_text(_text(_sres(_rows())), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    assert x48.main(["--case", "synthetic", str(sres), str(fx), "--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["overall_integrity_pass"] is True
    assert summary["n_cases"] == 1


def test_cli_check_returns_one_for_tampered_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record = _sres(_rows())
    record["fx_last"] += 1.0
    sres = tmp_path / "bad.sres.txt"
    fx = tmp_path / "bad.fx.txt"
    sres.write_text(_text(record), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    assert x48.main(["--case", "bad", str(sres), str(fx), "--check"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["overall_integrity_pass"] is False


def test_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    sres = tmp_path / "case.sres.txt"
    fx = tmp_path / "case.fx.txt"
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "evidence.md"
    sres.write_text(_text(_sres(_rows())), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    assert x48.main([
        "--case", "synthetic", str(sres), str(fx),
        "--output", str(output), "--markdown", str(markdown),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["overall_integrity_pass"] is True
    assert payload["cases"][0]["inputs"]["files"]["sres"]["path"] == "case.sres.txt"
    assert "Overall integrity pass: **True**" in markdown.read_text(encoding="utf-8")


def test_aggregate_report_is_deterministic_with_fixed_timestamp(tmp_path: Path) -> None:
    sres = tmp_path / "case.sres.txt"
    fx = tmp_path / "case.fx.txt"
    sres.write_text(_text(_sres(_rows())), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    reference = x48.load_reference()
    kwargs = {"repo_root": x48.REPO_ROOT, "generated_at": "2026-01-01T00:00:00+00:00"}
    first = x48.build_report([("synthetic", sres, fx)], reference, **kwargs)
    second = x48.build_report([("synthetic", sres, fx)], reference, **kwargs)
    assert first == second
    json.dumps(first, allow_nan=False)


def test_input_hash_changes_when_history_changes(tmp_path: Path) -> None:
    sres = tmp_path / "case.sres.txt"
    fx = tmp_path / "case.fx.txt"
    sres.write_text(_text(_sres(_rows())), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    reference = x48.load_reference()
    first = x48.build_report([("synthetic", sres, fx)], reference, generated_at="fixed")
    fx.write_text(_fx_text(_rows()) + "\n", encoding="utf-8")
    second = x48.build_report([("synthetic", sres, fx)], reference, generated_at="fixed")
    assert first["input_files"]["synthetic"]["fx_sha256"] != second["input_files"]["synthetic"]["fx_sha256"]


def test_markdown_contains_no_absolute_input_paths(tmp_path: Path) -> None:
    sres = tmp_path / "case.sres.txt"
    fx = tmp_path / "case.fx.txt"
    sres.write_text(_text(_sres(_rows())), encoding="utf-8")
    fx.write_text(_fx_text(_rows()), encoding="utf-8")
    report = x48.build_report([("synthetic", sres, fx)], x48.load_reference(), generated_at="fixed")
    markdown = x48.build_markdown(report)
    assert str(tmp_path) not in markdown
    assert "stationarity" in markdown

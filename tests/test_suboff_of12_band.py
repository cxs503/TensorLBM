from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x181_of12_band as band

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "docs/suboff_accuracy/X181_of12_band_source.json"
OUTPUT_PATH = ROOT / "docs/suboff_accuracy/X181_of12_band.json"
DOC_PATH = ROOT / "docs/suboff_accuracy/X181_of12_band.md"
EXAMPLE_PATH = ROOT / "examples/suboff_experimental_resistance.py"
SP0_PATH = ROOT / "docs/suboff_accuracy/SP0_state_of_the_art.md"
SP0_ANALYSIS_PATH = ROOT / "docs/suboff_accuracy/SP0_analysis.json"
LBM_ARCHIVE_PATH = ROOT / "docs/suboff_accuracy/X02_literature_table.json"
LBM_RESULTS_PATH = ROOT / "benchmarks/LBM-SUBOFF-BENCH/results.json"
LBM_H2_ARCHIVE_PATH = ROOT / "docs/suboff_accuracy/H2_archived_reanalysis.json"
EXPECTED_COMMIT = "4cc3550ab06be362214e6fb51787cee2ffc0aa63"
EXPECTED_OF12_SHA256 = "3717a9f7e78ef3f1835a246f37aa65e6c06159b0297cb74f63ae3ad18da06801"
EXPECTED_STANDALONE_SHA256 = "0238fc5b46cce063578f20a7a22c1bd482fcc09284b391a4c413f2d37167fbb4"


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        source=str(SOURCE_PATH),
        experimental=str(EXAMPLE_PATH),
        sp0=str(SP0_PATH),
        sp0_analysis=str(SP0_ANALYSIS_PATH),
        lbm_archive=str(LBM_ARCHIVE_PATH),
        lbm_results=str(LBM_RESULTS_PATH),
        lbm_h2_archive=str(LBM_H2_ARCHIVE_PATH),
        output=str(OUTPUT_PATH),
        source_root=None,
        check=False,
    )


def _source_data() -> dict:
    return band.load_json(SOURCE_PATH)


def test_conversion_math_known_force_and_area() -> None:
    ct = band.force_to_ct(87.4, 1000.0, 3.04550848, 5.998)
    assert ct == pytest.approx(0.0031420662705313055, rel=0.0, abs=1e-18)
    frontal_area = math.pi * 0.508**2 / 4.0
    ct_from_cd = band.cd_to_ct(0.091811496, frontal_area, 5.991554683620843)
    assert ct_from_cd == pytest.approx(0.0031058097036154152, rel=0.0, abs=1e-18)


def test_source_json_fields_hashes_and_verbatim_values() -> None:
    data = _source_data()
    records = band.validate_source_json(data)
    assert data["source_commit"] == EXPECTED_COMMIT
    assert len(records) == 8
    assert [r["record_id"] for r in records[:4]] == [
        "of12:382279",
        "of12:404467",
        "of12:835814",
        "of12:1379617",
    ]
    assert [r["record_id"] for r in records[4:]] == [
        "standalone:64512",
        "standalone:94208",
        "standalone:153600",
        "standalone:192000",
    ]
    assert {r["source_sha256"] for r in records[:4]} == {EXPECTED_OF12_SHA256}
    assert {r["source_sha256"] for r in records[4:]} == {EXPECTED_STANDALONE_SHA256}
    assert records[0]["raw"]["Cd"] == "0.091811496"
    assert records[0]["raw"]["pressure_Cd"] == "0.013889513"
    assert records[0]["raw"]["viscous_Cd"] == "0.077921983"
    assert records[-1]["raw"]["F_N"] == "86.262"
    for record in records:
        assert hashlib.sha256(record["source_excerpt"].encode("utf-8")).hexdigest() == record[
            "source_excerpt_sha256"
        ]


@pytest.mark.parametrize("missing_key", ["source_repo", "source_commit", "source_path", "source_sha256"])
def test_missing_source_provenance_fails_closed(missing_key: str) -> None:
    data = _source_data()
    del data["records"][0][missing_key]
    with pytest.raises(band.BandError):
        band.validate_source_json(data)


def test_corrupt_source_excerpt_fails_closed() -> None:
    data = _source_data()
    data["records"][0]["source_excerpt"] += "tampered\n"
    with pytest.raises(band.BandError, match="excerpt SHA-256 mismatch"):
        band.validate_source_json(data)


def test_raw_numeric_mismatch_fails_closed() -> None:
    data = _source_data()
    data["records"][0]["values"]["Cd"] += 1e-6
    with pytest.raises(band.BandError, match="raw/numeric mismatch"):
        band.validate_source_json(data)


def test_full_source_sha256_and_excerpt_verification(tmp_path: Path) -> None:
    data = _source_data()
    excerpts = []
    for record in data["records"]:
        excerpts.extend([record["source_excerpt"], record["operating_conditions_source_excerpt"]])
    synthetic_source = "".join(dict.fromkeys(excerpts))
    source_file = tmp_path / "source.md"
    source_file.write_text(synthetic_source, encoding="utf-8")
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    for record in data["records"]:
        record["source_path"] = "source.md"
        record["source_sha256"] = digest
    assert len(band.validate_source_json(data, tmp_path)) == 8

    data["records"][0]["source_sha256"] = "0" * 64
    with pytest.raises(band.BandError, match="full-source SHA-256 mismatch"):
        band.validate_source_json(data, tmp_path)


def test_experimental_transcription_is_read_from_example_registry() -> None:
    experimental = band.load_experimental_transcription(EXAMPLE_PATH)
    assert experimental["length_m"] == 4.356
    assert experimental["knot_to_mps"] == 0.514444
    assert len(experimental["points"]) == 6
    assert experimental["points"][0]["speed_knots"] == 5.92
    assert experimental["points"][0]["resistance_n"] == 87.40
    assert experimental["registry_path"] == "src/tensorlbm/suboff_reference_data.py"


def test_payload_matches_committed_json_and_conversion() -> None:
    payload = band.build_payload(_args())
    assert payload == band.load_json(OUTPUT_PATH)
    assert payload["scope"]["solver_runs"] == 0
    assert payload["scope"]["remote_solver_jobs"] == 0
    assert payload["scope"]["physical_validation_verdict"] is None
    assert len(payload["openfoam12_band"]["records"]) == 4
    assert len(payload["standalone_band"]["records"]) == 4
    first = payload["openfoam12_band"]["records"][0]
    assert first["F_N"] == pytest.approx(86.1711200151273, rel=0.0, abs=1e-12)
    assert first["relative_deviation_from_87_40_N_pct"] == pytest.approx(
        -1.4060411726232291, rel=0.0, abs=1e-12
    )
    assert first["C_T_wetted_SP0"] == pytest.approx(
        0.0031058097036154152, rel=0.0, abs=1e-18
    )
    standalone = payload["standalone_band"]["records"][-1]
    assert standalone["F_N"] == 86.262
    assert standalone["C_T_wetted_SP0"] == pytest.approx(
        0.0031090852318763043, rel=0.0, abs=1e-18
    )
    # Source F is printed to 0.001 N while Cd is printed to 1e-9.
    assert standalone["F_N_roundtrip_relative_difference"] < 1e-5


def test_reynolds_mismatch_is_parallel_only() -> None:
    payload = band.build_payload(_args())
    for section in ("openfoam12_band", "standalone_band"):
        for record in payload[section]["records"]:
            assert record["re_matches_lbm_main_anchor"] is False
            assert record["direct_delta_to_lbm_main_anchor"] is None
    assert payload["comparison"]["Re_matches"] is False
    assert payload["comparison"]["direct_error_or_pass_fail"] is None


def test_lbm_archive_preserves_stationarity_triple_and_withheld() -> None:
    payload = band.build_payload(_args())
    rows = payload["lbm_archived_ct"]
    assert len(rows) == 29
    assert sum(row["sp0_canonical"] for row in rows) == 8
    primary = rows[0]
    assert primary["row_id"] == "bench:S0-A1:primary"
    assert primary["C_T"] == 0.08798992992151564
    assert primary["stationarity"]["half_mean_drift_pct"] == 22.365572222092737
    assert primary["stationarity"]["linear_trend_pct"] == 17.887122208880594
    assert primary["stationarity"]["ci95_pct"] == 32.600038588372186
    withheld = next(row for row in rows if row["row_id"] == "tournament:re1000_cumulant")
    assert withheld["stationarity"]["half_mean_drift_pct"] is None
    assert withheld["stationarity"]["linear_trend_pct"] is None
    assert withheld["stationarity"]["ci95_pct"] is None
    assert withheld["stationarity"]["status"] == "WITHHELD"
    h2 = next(row for row in rows if row["row_id"] == "H2:wm60_re12e6")
    assert h2["C_T"] == 0.010824051070723387
    assert h2["sp0_canonical"] is False
    assert h2["stationarity"]["half_mean_drift_pct"] == 0.01800152149439552
    assert h2["stationarity"]["linear_trend_pct"] == 0.04525016303539196
    assert h2["stationarity"]["ci95_pct"] == 0.024128759759338644
    assert h2["stationarity"]["status"] == "stationary"
    h2_partial = next(row for row in rows if row["row_id"] == "H2:wm120_re12e6_archived_partial")
    assert h2_partial["complete"] is False
    assert h2_partial["stationarity"]["status"] == "not_stationary_incomplete"


def test_terminal_table_and_document_match_json() -> None:
    payload = band.build_payload(_args())
    terminal = band.render_terminal_table(payload)
    document = DOC_PATH.read_text(encoding="utf-8")
    for section in ("openfoam12_band", "standalone_band"):
        for record in payload[section]["records"]:
            assert record["record_id"] in terminal
            assert record["record_id"] in document
            assert band._fmt(record["C_T_wetted_SP0"], 12) in terminal
            assert band._fmt(record["C_T_wetted_SP0"], 12) in document
    for row in payload["lbm_archived_ct"]:
        assert row["row_id"] in terminal
        assert row["row_id"] in document
        assert band._fmt(row["C_T"], 12) in document
    assert "验证通过" not in document
    assert "待做" in document


def test_cli_check_is_reproducible() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x181_of12_band.py"), "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DONE — checked" in proc.stdout

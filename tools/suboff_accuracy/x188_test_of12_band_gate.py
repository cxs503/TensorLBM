"""Regression and adversarial tests for the X188 OpenFOAM 12 reference-band gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x188_of12_band_gate.py"
AUDIT_PATH = ROOT / "docs/suboff_accuracy/X188_of12_band_audit.json"
CORRECTED_PATH = ROOT / "docs/suboff_accuracy/X188_of12_band_corrected.json"
ARTIFACT_PATH = ROOT / "docs/suboff_accuracy/X181_of12_band.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x188_tested_tool", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return _load_tool()


@pytest.fixture(scope="module")
def audit(tool):
    payload, corrected = tool.build_audit(ROOT)
    return payload, corrected


@pytest.fixture(scope="module")
def payload(audit):
    return audit[0]


@pytest.fixture(scope="module")
def corrected(audit):
    return audit[1]


def _source_copy(tmp_path, tool, name="source.json"):
    data = json.loads((ROOT / tool.SOURCE_REL).read_text(encoding="utf-8"))
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, data


def _x02_copy(tmp_path, tool, name="x02.json"):
    data = json.loads((ROOT / tool.LIT_REL).read_text(encoding="utf-8"))
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, data


def _h2_copy(tmp_path, tool, name="h2.json"):
    data = json.loads((ROOT / tool.H2_REL).read_text(encoding="utf-8"))
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, data


def test_independent_recompute_matches_stored_artifact(payload):
    recompute = payload["independent_recompute"]
    assert recompute["max_rel_diff"] <= 1e-12
    assert all(value <= 1e-12 for value in recompute["blocks_max_rel_diff"].values())
    assert recompute["n_experimental_anchors"] == 6
    assert recompute["n_openfoam12_records"] == 4
    assert recompute["n_standalone_records"] == 4
    assert recompute["n_lbm_rows"] == 29
    assert recompute["x02_pointer_bindings_checked"] == 26


def test_d1_unit_defect_counts(payload):
    defect = payload["defect_D1"]
    assert defect["n_rows"] == 3
    assert defect["n_factor_100"] == 3
    assert defect["n_sign_lost"] == 1
    for row in defect["rows"]:
        assert row["stored_rel_err_pct"] == row["h2_archive_rel_err"]
        assert abs(abs(row["factor_corrected_over_stored"]) - 100.0) / 100.0 <= 1e-9
        expected = (row["C_T"] - row["C_T_ref"]) / row["C_T_ref"] * 100.0
        assert row["corrected_signed_rel_err_pct"] == expected
        assert (
            row["unsigned_ratio_recomputed"]
            == abs(row["C_T"] - row["C_T_ref"]) / row["C_T_ref"]
        )
        assert row["sign_lost"] == (row["corrected_signed_rel_err_pct"] < 0.0)


def test_d1_source_definition_in_h2_analyze(tool):
    text = (ROOT / "tools/suboff_accuracy/h2_analyze.py").read_text(encoding="utf-8")
    assert '"rel_err": abs(ct - CT_REF) / CT_REF' in text
    x02 = json.loads((ROOT / tool.LIT_REL).read_text(encoding="utf-8"))
    row = x02["simulation_rows"][0]
    expected = (row["C_T"] - row["C_T_ref"]) / row["C_T_ref"] * 100.0
    assert abs(row["rel_err_pct"] - expected) / abs(expected) <= 1e-9


def test_d2_stale_row_digests(payload, tool):
    defect = payload["defect_D2"]
    assert defect["n_rows"] == 8
    assert defect["n_rows_total"] == 26
    for row in defect["rows"]:
        assert row["source_path"] == tool.RESULTS_REL
        assert row["stored_sha256"] != row["current_sha256"]
        assert row["current_sha256"] == tool.sha256_file(ROOT / row["source_path"])


def test_old_gate_accepts_all_sixteen(payload):
    replay = payload["old_gate_replay"]
    assert replay["n_mutations"] == 16
    assert replay["n_old_gate_accepted"] == 16
    assert replay["n_strict_rejected"] == 16


@pytest.mark.parametrize("mutation_id", [f"A{i}" for i in range(1, 9)])
def test_aliasing_mutations_accepted_by_old_gate(payload, mutation_id):
    entry = next(m for m in payload["old_gate_replay"]["aliasing"] if m["id"] == mutation_id)
    assert entry["old_gate_rc"] == 0
    assert entry["old_gate_accepted"] is True
    assert entry["strict_accepted"] is False
    assert "TYPE_ALIASING" in entry["strict_violation_codes"]


@pytest.mark.parametrize("mutation_id", [f"S{i}" for i in range(1, 9)])
def test_semantic_mutations_accepted_by_old_gate(payload, mutation_id):
    entry = next(m for m in payload["old_gate_replay"]["semantic"] if m["id"] == mutation_id)
    assert entry["old_gate_rc"] == 0
    assert entry["old_gate_accepted"] is True
    assert entry["strict_accepted"] is False
    assert entry["strict_violation_codes"]


def test_canonical_original_rejected_with_d1_and_d2(payload):
    entry = payload["strict_gate"]["canonical_original"]
    assert entry["accepted"] is False
    assert entry["n_violations"] == 11
    assert entry["code_counts"] == {
        "D1_H2_REL_ERR_PCT_UNIT": 3,
        "D2_ROW_SOURCE_SHA_STALE": 8,
    }


def test_corrected_artifact_accepted(payload, corrected, tool):
    assert payload["strict_gate"]["corrected"]["accepted"] is True
    committed = tool.load_json_strict(CORRECTED_PATH)
    assert tool.validate_corrected(ROOT, committed) == []
    diffs: list[dict[str, str]] = []
    tool._cmp(committed, corrected, "/", diffs)
    assert diffs == []


def test_corrected_changes_are_localized(tool, corrected):
    original = tool.load_json_strict(ARTIFACT_PATH)
    assert corrected["schema"] == tool.SCHEMA_CORRECTED
    assert corrected["basis"]["source_artifact_sha256"] == tool.sha256_file(ARTIFACT_PATH)
    orig_rows = {row["row_id"]: row for row in original["lbm_archived_ct"]}
    rel_changes = 0
    sha_changes = 0
    for row in corrected["lbm_archived_ct"]:
        before = orig_rows[row["row_id"]]
        if before["rel_err_pct"] != row["rel_err_pct"]:
            rel_changes += 1
            assert row["row_id"].startswith("H2:")
        if before["source_sha256"] != row["source_sha256"]:
            sha_changes += 1
            assert row["source_path"] == tool.RESULTS_REL
        assert row["rel_err_convention"] == tool.REL_ERR_CONVENTION
        for key, value in before.items():
            if key in ("rel_err_pct", "source_sha256"):
                continue
            assert row[key] == value
    assert rel_changes == 3
    assert sha_changes == 8
    assert corrected["normalization"]["rel_err_pct_definition"] == tool.REL_ERR_DEFINITION


@pytest.mark.parametrize("control_id", ["C1", "C2", "C3"])
def test_legal_controls_accepted(payload, control_id):
    entry = next(
        c for c in payload["strict_gate"]["controls"] if c["id"] == control_id
    )
    assert entry["accepted"] is True
    assert entry["n_violations"] == 0


def test_loader_rejects_duplicate_keys(tmp_path, tool):
    path = tmp_path / "dup.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(tool.GateError):
        tool.load_json_strict(path)


def test_loader_rejects_non_finite(tmp_path, tool):
    path = tmp_path / "nan.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(tool.GateError):
        tool.load_json_strict(path)


def test_source_re_identity_fails_closed(tmp_path, tool):
    path, data = _source_copy(tmp_path, tool)
    tool._semantic_mutations()[0][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="Re_L inconsistent"):
        tool.load_source_records(path, ROOT)


def test_source_cd_sum_fails_closed(tmp_path, tool):
    path, data = _source_copy(tmp_path, tool)
    tool._semantic_mutations()[1][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="pressure_Cd \\+ viscous_Cd"):
        tool.load_source_records(path, ROOT)


def test_source_band_conditions_fail_closed(tmp_path, tool):
    path, data = _source_copy(tmp_path, tool)
    tool._semantic_mutations()[5][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="differ inside"):
        tool.load_source_records(path, ROOT)


def test_source_roundtrip_fails_closed(tmp_path, tool):
    path, data = _source_copy(tmp_path, tool)
    tool._semantic_mutations()[6][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="F_N disagrees"):
        tool.load_source_records(path, ROOT)


def test_x02_truthy_string_fails_closed(tmp_path, tool):
    path, data = _x02_copy(tmp_path, tool)
    tool._semantic_mutations()[3][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="boolean"):
        tool.load_x02_rows(ROOT, path, ROOT / tool.RESULTS_REL)


def test_x02_status_inconsistency_fails_closed(tmp_path, tool):
    path, data = _x02_copy(tmp_path, tool)
    tool._semantic_mutations()[4][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="contradicts frozen thresholds"):
        tool.load_x02_rows(ROOT, path, ROOT / tool.RESULTS_REL)


def test_x02_aff8_reference_fails_closed(tmp_path, tool):
    path, data = _x02_copy(tmp_path, tool)
    tool._semantic_mutations()[7][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(tool.GateError, match="frozen AFF-1 reference"):
        tool.load_x02_rows(ROOT, path, ROOT / tool.RESULTS_REL)


def test_h2_rel_err_mutation_is_caught_at_artifact_level(tmp_path, tool):
    path, data = _h2_copy(tmp_path, tool)
    tool._semantic_mutations()[2][3](data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    rows = tool.load_h2_rows(path)
    assert rows[0]["rel_err_pct"] == (rows[0]["C_T"] - rows[0]["C_T_ref"]) / rows[0]["C_T_ref"] * 100.0


def test_validate_rejects_mutated_payload_type(tmp_path, tool):
    artifact = tool.load_json_strict(ARTIFACT_PATH)
    mutated = copy.deepcopy(artifact)
    mutated["lbm_archived_ct"][0]["sp0_canonical"] = 1
    violations = tool.validate_original(ROOT, mutated)
    assert any(v["code"] == "TYPE_ALIASING" for v in violations)


def test_committed_audit_json_matches_regenerated(payload):
    stored = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert json.dumps(stored, sort_keys=True, ensure_ascii=False) == json.dumps(
        payload, sort_keys=True, ensure_ascii=False
    )


def test_cli_check_passes():
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check"],
        cwd=str(ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-500:]
    assert "CHECK-OK" in proc.stdout


def test_cli_validate_rejects_original_artifact():
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--validate", str(ARTIFACT_PATH)],
        cwd=str(ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 2
    assert "strict gate accepted=False violations=11" in proc.stdout

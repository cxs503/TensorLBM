"""X308 tests: reference-chain gate, remediation record, patches, consumer containment.

Run with::

    PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x308_test_reference_chain_gate.py -q

The suite is deliberately adversarial: it asserts that the gate *fails closed*
on the current tree, that it is clean only on a fully remediated tree, that it
rejects a pre-declared battery of mutations, and that it does not fire on a
legitimate appended-hull artifact.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]  # tools/suboff_accuracy -> repo root
sys.path.insert(0, str(TOOLS))

import x308_consumer_integration as consumer  # noqa: E402
import x308_reference_chain_gate as gate  # noqa: E402
import x308_remediate_artifacts as remediate  # noqa: E402
import x308_verify_remediation as verify  # noqa: E402

ARTIFACT = "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json"
PATCHES = (
    "docs/suboff_accuracy/X308_amr_guard.patch",
    "docs/suboff_accuracy/X308_amr_guard_callsites.patch",
    "docs/suboff_accuracy/X308_artifact_reference_fix.patch",
)


@pytest.fixture(scope="module")
def const():
    return gate.RepoConstants(REPO)


@pytest.fixture(scope="module")
def raw_artifact():
    return json.loads((REPO / ARTIFACT).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def clean_artifact(raw_artifact, const):
    """The artifact as it would be after the remediation is applied."""
    blob = copy.deepcopy(raw_artifact)
    expected, problems = gate._expected_reference(blob, const)
    assert not problems
    blob["result"]["ct_reference"] = expected
    numerator = blob["result"]["Ct_cv"]
    blob["result"]["reference_error_pct"] = abs(numerator - expected) / expected * 100.0
    return blob


def _recompute_error(blob):
    numerator = blob["result"]["Ct_cv"]
    reference = blob["result"]["ct_reference"]
    blob["result"]["reference_error_pct"] = abs(numerator - reference) / reference * 100.0
    return blob


# ---------------------------------------------------------------- mutations
def _m_appended(blob, const):
    blob["result"]["ct_reference"] = const.full_hull_ct
    return _recompute_error(blob)


def _m_in_band_high(blob, const):
    blob["result"]["ct_reference"] = const.full_hull_ct * (1.0 + 2.7e-4)
    return _recompute_error(blob)


def _m_in_band_low(blob, const):
    blob["result"]["ct_reference"] = const.full_hull_ct * (1.0 - 1.0e-3)
    return _recompute_error(blob)


def _m_blanket_a1_literal(blob, const):
    blob["result"]["ct_reference"] = 0.003142
    return _recompute_error(blob)


def _m_tiny_drift(blob, const):
    expected, _ = gate._expected_reference(blob, const)
    blob["result"]["ct_reference"] = expected * (1.0 + 1.0e-6)
    return _recompute_error(blob)


def _m_stale_error(blob, const):
    blob["result"]["reference_error_pct"] = 1943.2222934989222
    return blob


def _m_scaled_error(blob, const):
    blob["result"]["reference_error_pct"] = blob["result"]["reference_error_pct"] * 1.001
    return blob


def _m_error_absent(blob, const):
    blob["result"].pop("reference_error_pct")
    return blob


def _m_hull_meta_flip(blob, const):
    blob["benchmark_meta"]["hull_type"] = "FULL"
    return blob


def _m_hull_both_flip(blob, const):
    blob["benchmark_meta"]["hull_type"] = "FULL"
    blob["configuration"]["hull_type"] = "FULL"
    return blob


def _m_anchor_force(blob, const):
    blob["benchmark_meta"]["anchor_RT_N"] = blob["benchmark_meta"]["anchor_RT_N"] + 0.1
    return blob


def _m_wsa(blob, const):
    blob["benchmark_meta"]["wsa_m2"] = blob["benchmark_meta"]["wsa_m2"] - 0.008
    return blob


def _m_non_finite(blob, const):
    blob["result"]["ct_reference"] = float("nan")
    return blob


def _m_reference_absent(blob, const):
    blob["result"].pop("ct_reference")
    return blob


MUTATIONS = {
    "appended_hull_reference": _m_appended,
    "in_band_high": _m_in_band_high,
    "in_band_low": _m_in_band_low,
    "blanket_a1_literal_on_a3": _m_blanket_a1_literal,
    "tiny_reference_drift": _m_tiny_drift,
    "stale_derived_error": _m_stale_error,
    "scaled_derived_error": _m_scaled_error,
    "derived_error_absent": _m_error_absent,
    "hull_type_meta_flip": _m_hull_meta_flip,
    "hull_type_both_flip": _m_hull_both_flip,
    "anchor_force_tampered": _m_anchor_force,
    "wetted_area_tampered": _m_wsa,
    "non_finite_reference": _m_non_finite,
    "reference_absent": _m_reference_absent,
}


def test_mutation_battery_is_large_enough():
    assert len(MUTATIONS) >= 10


def test_clean_artifact_has_no_violations(clean_artifact, const):
    assert gate.check_artifact(ARTIFACT, clean_artifact, const) == []


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_mutations_are_rejected(name, clean_artifact, const):
    blob = MUTATIONS[name](copy.deepcopy(clean_artifact), const)
    found = gate.check_artifact(ARTIFACT, blob, const)
    assert found, f"mutation {name} was not rejected"
    assert all(v["blocking"] for v in found)


def test_legitimate_appended_hull_artifact_is_accepted(raw_artifact, const):
    blob = copy.deepcopy(raw_artifact)
    blob["benchmark_meta"]["hull_type"] = "FULL"
    blob["configuration"]["hull_type"] = "FULL"
    blob["benchmark_meta"]["hull_configuration"] = "S8"
    blob["result"]["ct_reference"] = const.full_hull_ct
    _recompute_error(blob)
    assert gate.check_artifact(ARTIFACT, blob, const) == []


def test_out_of_band_but_wrong_reference_is_rejected(clean_artifact, const):
    blob = copy.deepcopy(clean_artifact)
    blob["result"]["ct_reference"] = 0.0028  # outside the appended band, still not the anchor
    _recompute_error(blob)
    clauses = {v["clause"] for v in gate.check_artifact(ARTIFACT, blob, const)}
    assert "anchor_provenance" in clauses
    assert "artifact_reference" not in clauses


# ------------------------------------------------------------------- record
def test_record_matches_the_registry(const):
    record = json.loads((REPO / gate.REMEDIATION_REL).read_text(encoding="utf-8"))
    entries = record["artifacts"]
    assert len(entries) == 12
    assert sum(1 for e in entries if e["mode"] == "in_place_patch") == 4
    assert sum(1 for e in entries if e["mode"] == "superseded") == 8
    for entry in entries:
        blob = json.loads((REPO / entry["path"]).read_text(encoding="utf-8"))
        expected, problems = gate._expected_reference(blob, const)
        assert not problems, entry["path"]
        assert math.isclose(entry["corrected_ct_reference"], expected, rel_tol=1e-15)
        assert not const.in_appended_band(entry["corrected_ct_reference"])
        numerator = blob["result"]["Ct_cv"]
        recomputed = abs(numerator - expected) / expected * 100.0
        assert math.isclose(entry["corrected_reference_error_pct"], recomputed, rel_tol=1e-12)


def test_record_flags_the_blanket_literal_defect():
    """The merged X52 fix applied the A1 anchor value to A3/A5 artifacts."""
    record = json.loads((REPO / gate.REMEDIATION_REL).read_text(encoding="utf-8"))
    by_path = {e["path"]: e for e in record["artifacts"]}
    a3 = by_path["benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json"]
    a5 = by_path["benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json"]
    assert a3["corrected_ct_reference"] < 0.003142 * 0.96  # >4% below the blanket literal
    assert a5["corrected_ct_reference"] < 0.003142 * 0.92  # >8% below the blanket literal


# ------------------------------------------------------------------ patches
@pytest.mark.parametrize("patch", PATCHES)
def test_patch_applies(patch):
    proc = subprocess.run(
        ["git", "apply", "--check", patch], cwd=str(REPO), capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------- gate
def _gate_cli(root: Path, out: Path) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "suboff_accuracy" / "x308_reference_chain_gate.py"),
            "--root",
            str(root),
            "--json",
            str(out),
            "--quiet",
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    report["_rc"] = proc.returncode
    return report


def test_gate_fails_closed_on_current_tree(tmp_path):
    report = _gate_cli(REPO, tmp_path / "gate.json")
    assert report["_rc"] == 1
    assert report["n_blocking"] >= 8
    clauses = set(report["clauses"])
    assert {"artifact_reference", "anchor_provenance", "config_guard"} <= clauses
    assert report["remediation_record"] is not None


def test_gate_clean_on_remediated_tree(tmp_path_factory):
    tree = tmp_path_factory.mktemp("x308_remediated") / "tree"
    tree.mkdir(parents=True)
    info = verify.build_tree(REPO, tree)
    assert info["source_patch_apply"]["rc"] == 0
    report = _gate_cli(tree, tmp_path_factory.mktemp("x308_out") / "gate.json")
    assert report["_rc"] == 0, report["violations"][:5]
    assert report["n_blocking"] == 0
    assert report["clean"] is True


def test_current_tree_guard_probe_table_documents_the_defect(const):
    violations, table = gate.check_config_guards(const)
    amr = {row["value"]: row["outcome"] for row in table["SuboffAMRWallModelConfig"]}
    les = {row["value"]: row["outcome"] for row in table["SuboffWallModelLesConfig"]}
    assert amr[const.full_hull_ct] == "accepted"  # the live defect
    assert les[const.full_hull_ct] == "rejected"  # the merged guard
    assert any(v["clause"] == "config_guard" for v in violations)


# ----------------------------------------------------------------- consumer
def test_consumer_side_containment(tmp_path):
    out = tmp_path / "consumer.json"
    rc = consumer.main(["--out", str(out)])
    assert rc == 0
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert evidence["artifact_inputs_differ"] is True
    assert len(evidence["changed_artifacts"]) == 4
    assert evidence["published_numbers_changed"] is False
    assert evidence["comparison"]["results.json"]["n_changed"] == 0
    assert evidence["comparison"]["verdict.json"]["n_changed"] == 0
    assert evidence["verdict_original"] == evidence["verdict_remediated"]
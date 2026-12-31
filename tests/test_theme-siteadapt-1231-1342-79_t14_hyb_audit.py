"""Tests for the independent T14 retest-evidence audit gate.

The gate under test is ``tools/theme-siteadapt-1231-1342-79_t14_hyb_audit.py``.
The audited artifact is the committed T14 retest evidence
``docs/evidence/theme-siteadapt-1231-1037-19/remote_fastbatch.json`` together
with the retest harness source.  Nothing in the audited artifact is modified.

Coverage:

* the ledger identities are re-derived from the raw item fields;
* the stored component columns are compared with the reference implementation
  ``examples/hybrid_compute_demo/analyze_scale.py`` on the same data;
* the job envelope, the core-count chain and the node-class memory unit are
  audited;
* evidence mutants must be rejected (fail-closed) while a repaired control
  must pass, so the gate is not a constant FAIL;
* the gate is run end to end on a fresh container micro run of the harness.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
BENCH = REPO / "benchmarks"
EVIDENCE = REPO / "docs" / "evidence" / "theme-siteadapt-1231-1037-19" / "remote_fastbatch.json"
HARNESS = BENCH / "theme-siteadapt-1231-1037-19_t14_hyb_retest.py"
ANALYZE_DIR = REPO / "examples" / "hybrid_compute_demo"
AUDIT_MODULE = "theme-siteadapt-1231-1342-79_t14_hyb_audit"

for _path in (str(TOOLS), str(ANALYZE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

audit_mod = importlib.import_module(AUDIT_MODULE)

IDENTITY_CHECKS = (
    "structure",
    "ledger_keys",
    "cores_type",
    "domains_type",
    "items_finite",
    "window_positive",
    "window_covers_items",
    "identity_utilisation",
    "identity_effective_efficiency",
    "identity_waste",
    "identity_t_serial",
    "ratio_internal",
)


# ------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit_mod.load_json_strict(EVIDENCE)


@pytest.fixture(scope="module")
def harness_text() -> str:
    return HARNESS.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def report(evidence: dict, harness_text: str) -> dict:
    return audit_mod.audit(evidence, harness_text)


@pytest.fixture(scope="module")
def microrun(tmp_path_factory) -> dict:
    """Run the audited harness once on the CPU runner (micro list).

    The re-run needs an interpreter that can import the package, which declares
    a minimum interpreter version.  When the environment cannot import it the
    fixture skips with the reason instead of reporting a false failure; any other
    non-zero exit is still a failure.
    """
    out = tmp_path_factory.mktemp("t14_micro")
    env = dict(os.environ)
    env["PYTHONPATH"] = "%s:%s" % (REPO / "src", REPO / "tools")
    proc = subprocess.run(
        [sys.executable, str(HARNESS), "--out", str(out), "--items", "micro", "--threads", "4"],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        stderr = proc.stderr
        markers = ("ImportError", "ModuleNotFoundError", "cannot import name")
        if any(marker in stderr for marker in markers):
            last = [line for line in stderr.strip().splitlines() if line.strip()]
            pytest.skip(
                "the environment cannot import the package for the micro re-run: %s"
                % (last[-1][:200] if last else "import failure")
            )
        raise AssertionError((proc.stdout[-2000:], stderr[-2000:]))
    return audit_mod.load_json_strict(out / "retest_result.json")


def _check(block: dict, cid: str) -> dict:
    for entry in block["checks"]:
        if entry["id"] == cid:
            return entry
    raise AssertionError("check %s not present" % cid)


def _finding(report: dict, fid: str) -> dict:
    for entry in report["findings"]:
        if entry["id"] == fid:
            return entry
    raise AssertionError("finding %s not present" % fid)


# ------------------------------------------------------- committed evidence
def test_identities_hold_on_the_committed_remote_block(evidence: dict, report: dict) -> None:
    block = report["blocks"]["result"]
    for cid in IDENTITY_CHECKS:
        entry = _check(block, "result.%s" % cid)
        assert entry["ok"], entry["detail"]
    rec = block["recomputed"]
    led = evidence["result"]["ledger"]
    assert rec["rounded_transcription"] is False
    assert math.isclose(rec["utilisation"], led["utilisation"], rel_tol=1e-9)
    assert math.isclose(
        rec["effective_efficiency"], led["effective_efficiency"], rel_tol=1e-9
    )
    assert math.isclose(rec["waste_domain_s"], led["waste_domain_s"], rel_tol=1e-9)
    assert math.isclose(rec["t_serial_s"], led["t_serial_s"], rel_tol=1e-9)
    assert math.isclose(rec["busy_core_s"], led["busy_domain_s"], rel_tol=1e-9)


def test_component_columns_are_the_core_count_times_the_reference_units(report: dict) -> None:
    rec = report["blocks"]["result"]["recomputed"]
    assert rec["unit_factor_allocated"] == pytest.approx(8.0, rel=1e-12)
    assert rec["unit_factor_busy"] == pytest.approx(8.0, rel=1e-12)
    assert rec["waste_pct_from_stored_columns"] == pytest.approx(5.0549853, rel=1e-6)
    assert rec["waste_pct_reference_units"] == pytest.approx(40.439883, rel=1e-6)
    ratio = rec["waste_pct_reference_units"] / rec["waste_pct_from_stored_columns"]
    assert ratio == pytest.approx(rec["cores"], rel=1e-9)


def test_container_block_is_a_rounded_transcription(report: dict) -> None:
    rec = report["blocks"]["container_smoke"]["recomputed"]
    assert rec["rounded_transcription"] is True
    assert rec["unit_factor_allocated"] == pytest.approx(4.0, rel=1e-4)
    assert rec["unit_factor_busy"] == pytest.approx(4.0, rel=1e-4)
    ids = {f["id"] for f in report["findings"]}
    assert "container_smoke.node_class_record_missing" in ids
    assert "container_smoke.envelope_missing" in ids
    assert "container_smoke.item_definitions_missing" in ids


def test_envelope_and_core_chain_findings(evidence: dict, report: dict) -> None:
    """Envelope quantities are re-derived here from the raw evidence fields."""
    rec = report["blocks"]["result"]["recomputed"]
    result = evidence["result"]
    led = result["ledger"]
    job = evidence["remote_job"]
    window = float(led["window_s"])
    busy = sum(float(i["cpu_s"]) for i in result["item_summaries"])
    envelope_core_s = float(job["request_cpus"]) * float(job["wall_s"])
    allocated_core_s = float(result["domains"]) * float(result["cores"]) * window

    assert rec["envelope_core_s"] == pytest.approx(envelope_core_s, rel=1e-12)
    assert rec["ledger_allocated_fraction_of_envelope"] == pytest.approx(
        allocated_core_s / envelope_core_s, rel=1e-12
    )
    assert rec["envelope_busy_fraction"] == pytest.approx(busy / envelope_core_s, rel=1e-12)
    assert rec["allocation_consistent_utilisation"] == pytest.approx(
        busy / (float(job["request_cpus"]) * window), rel=1e-12
    )
    assert rec["ledger_window_fraction_of_job_wall"] == pytest.approx(
        window / float(job["wall_s"]), rel=1e-12
    )
    # human-readable anchors
    assert rec["ledger_allocated_fraction_of_envelope"] == pytest.approx(0.118, rel=1e-2)
    assert rec["envelope_busy_fraction"] == pytest.approx(0.0113, rel=1e-2)
    assert rec["allocation_consistent_utilisation"] == pytest.approx(0.0478, rel=1e-2)
    assert rec["ledger_window_fraction_of_job_wall"] == pytest.approx(0.236, rel=1e-2)
    finding = _finding(report, "result.cores_below_allocation")
    assert finding["severity"] == "high"
    assert finding["blocking"] is False
    assert finding["evidence"]["ledger_cores"] == 8
    assert finding["evidence"]["request_cpus"] == 16


def test_node_class_memory_unit(report: dict) -> None:
    rec = report["blocks"]["result"]["recomputed"]
    assert rec["mem_total_gb_true_decimal"] == pytest.approx(537.945235456, rel=1e-12)
    assert rec["mem_total_gb_reported"] == pytest.approx(525.337144, rel=1e-12)
    assert rec["mem_total_gb_rel_error"] == pytest.approx(0.0234375, rel=1e-9)
    finding = _finding(report, "result.node_class_memory_unit")
    assert finding["severity"] == "medium"
    assert finding["evidence"]["disagreement_band_kb"] == [546875000.0, 560000000.0]


def test_expected_finding_set_and_verdicts(report: dict) -> None:
    expected = {
        "result.component_columns_not_reference_units": ("high", True),
        "container_smoke.component_columns_not_reference_units": ("high", True),
        "result.cores_below_allocation": ("high", False),
        "result.envelope_not_covered": ("high", False),
        "result.envelope_disclosed": ("medium", False),
        "result.node_class_memory_unit": ("medium", False),
        "result.item_definitions_missing": ("medium", False),
        "container_smoke.node_class_record_missing": ("medium", False),
        "container_smoke.envelope_missing": ("medium", False),
        "container_smoke.item_definitions_missing": ("medium", False),
        "container_smoke.rounded_transcription": ("low", False),
        "harness.resume_identity_id_only": ("low", False),
        "harness.gemm_threads_hardcoded": ("low", False),
        "harness.item_threads_from_item_params": ("low", False),
        "harness.no_foreign_load_indicator": ("medium", False),
    }
    for fid, (severity, blocking) in expected.items():
        finding = _finding(report, fid)
        assert finding["severity"] == severity, fid
        assert finding["blocking"] is blocking, fid
    assert not [f for f in report["findings"] if "uncovered_failed_check" in f["id"]]
    assert report["verdict"] == "FAIL"
    assert report["claim_readiness"] == "NOT_READY"
    assert report["n_blocking_findings"] == 2
    assert report["comparability"]["batch_class_claim_supported"] is False


def test_every_failed_check_is_explained(report: dict) -> None:
    covered = {cid for f in report["findings"] for cid in f.get("check_ids", [])}
    for entry in report["checks"]:
        if not entry["ok"]:
            assert entry["id"] in covered, entry


# ------------------------------------------------- reference implementation
def test_reference_implementation_crosscheck(evidence: dict, tmp_path: Path) -> None:
    """Compare the audited ledger with analyze_scale.py on the same data."""
    analyze = importlib.import_module("analyze_scale")
    result = evidence["result"]
    led = result["ledger"]
    cores = int(result["cores"])
    window = float(led["window_s"])
    items = result["item_summaries"]

    base = tmp_path / "orch"
    round_dir = base / "orch_r0"
    round_dir.mkdir(parents=True)
    clock = 0.0
    synth = []
    for item in items:
        wall = float(item["wall_s"])
        cpu = float(item["cpu_s"])
        cls = "suboff" if str(item["id"]).startswith("suboff") else "gemm"
        typ = "fwd" if cls == "suboff" else "gemm"
        synth.append(
            {
                "id": item["id"],
                "cls": cls,
                "type": typ,
                "t_start": clock,
                "t_end": clock + wall,
                "wall_s": wall,
                "cpu_s": cpu,
                "mlups": float(item.get("mlups") or 1.0),
                "threads": 1,
                "work": 0.0,
            }
        )
        clock += wall
    summary = {
        "items": synth,
        "wall_s": window,
        "domains": ["0"],
        "cores": {"0": cores},
        "n_items": len(synth),
        "n_done": len(synth),
        "n_ok": len(synth),
    }
    (round_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    solo = {
        it["cls"]: {"wall_mean_s": it["wall_s"], "cpu_mean_s": it["cpu_s"]} for it in synth
    }
    ref = analyze.round_metrics(str(base), 0, {}, solo, 1, 1, 1, cores)

    busy_core = sum(float(i["cpu_s"]) for i in items)
    t_serial = sum(float(i["wall_s"]) for i in items)
    # the reference stores domain-seconds
    assert ref["allocated_domain_s"] == pytest.approx(window, abs=0.05)
    assert ref["busy_domain_s"] == pytest.approx(busy_core / cores, abs=0.05)
    # the three headline columns agree with the audited artifact
    assert ref["utilisation"] == pytest.approx(led["utilisation"], abs=1e-4)
    assert ref["effective_efficiency"] == pytest.approx(led["effective_efficiency"], abs=1e-4)
    assert ref["waste_domain_s"] == pytest.approx(led["waste_domain_s"], abs=0.05)
    assert ref["t_serial_list_s"] == pytest.approx(t_serial, abs=0.05)
    # the stored component columns are the reference columns times the core count
    assert led["allocated_domain_s"] / ref["allocated_domain_s"] == pytest.approx(
        cores, rel=0.01
    )
    assert led["busy_domain_s"] / ref["busy_domain_s"] == pytest.approx(cores, rel=0.01)
    # a consumer dividing waste by the stored allocated column understates the
    # reference percentage by exactly the core count
    assert 100.0 * led["waste_domain_s"] / led["allocated_domain_s"] == pytest.approx(
        ref["waste_pct_of_allocated"] / cores, rel=0.01
    )
    assert ref["waste_pct_of_allocated"] == pytest.approx(
        100.0 * led["waste_domain_s"] / window, abs=0.01
    )


# --------------------------------------------------------------- mutants
def _m_utilisation_scaled(doc: dict) -> None:
    doc["result"]["ledger"]["utilisation"] *= 1.01


def _m_effective_shifted(doc: dict) -> None:
    doc["result"]["ledger"]["effective_efficiency"] += 0.05


def _m_waste_shifted(doc: dict) -> None:
    doc["result"]["ledger"]["waste_domain_s"] += 1.0


def _m_busy_column_doubled(doc: dict) -> None:
    doc["result"]["ledger"]["busy_domain_s"] *= 2.0


def _m_allocated_column_rescaled_only(doc: dict) -> None:
    led = doc["result"]["ledger"]
    led["allocated_domain_s"] = led["allocated_domain_s"] / doc["result"]["cores"]


def _m_negative_item_cpu(doc: dict) -> None:
    doc["result"]["item_summaries"][0]["cpu_s"] = -1.0


def _m_nan_item_wall(doc: dict) -> None:
    doc["result"]["item_summaries"][0]["wall_s"] = float("nan")


def _m_node_class_flipped(doc: dict) -> None:
    doc["result"]["node_class"] = "slow"


def _m_memory_figure_crosses_threshold(doc: dict) -> None:
    doc["result"]["node_class_record"]["mem_total_kb"] *= 2


def _m_cores_zero(doc: dict) -> None:
    doc["result"]["cores"] = 0
    doc["result"]["ledger"]["cores"] = 0


def _m_domains_rescaled_consistently(doc: dict) -> None:
    result = doc["result"]
    led = result["ledger"]
    cores = result["cores"]
    window = led["window_s"]
    busy = sum(float(i["cpu_s"]) for i in result["item_summaries"])
    t_serial = sum(float(i["wall_s"]) for i in result["item_summaries"])
    result["domains"] = 2
    led["domains"] = 2
    led["allocated_domain_s"] = 2 * window
    led["busy_domain_s"] = busy / cores
    led["utilisation"] = busy / (2 * cores * window)
    led["effective_efficiency"] = (t_serial / window) / 2
    led["waste_domain_s"] = 2 * window - t_serial


def _m_window_below_items(doc: dict) -> None:
    result = doc["result"]
    led = result["ledger"]
    t_serial = sum(float(i["wall_s"]) for i in result["item_summaries"])
    led["window_s"] = t_serial - 1.0


def _m_t_serial_column_shifted(doc: dict) -> None:
    doc["result"]["ledger"]["t_serial_s"] += 0.5


def _m_item_cap_above_cores(doc: dict) -> None:
    result = doc["result"]
    result["items"] = [
        {
            "id": item["id"],
            "type": item["type"],
            "cls": item["cls"],
            "params": {"threads": 64},
        }
        for item in result["item_summaries"]
    ]


def _m_ledger_key_dropped(doc: dict) -> None:
    del doc["result"]["ledger"]["waste_domain_s"]


def _m_cores_above_allocation(doc: dict) -> None:
    doc["remote_job"]["request_cpus"] = 4


def _m_envelope_wall_below_window(doc: dict) -> None:
    doc["remote_job"]["wall_s"] = 10.0


def _m_envelope_field_missing(doc: dict) -> None:
    del doc["remote_job"]["waited_s"]


MUTANTS = {
    "utilisation_scaled": (_m_utilisation_scaled, "result.identity_utilisation"),
    "effective_shifted": (_m_effective_shifted, "result.identity_effective_efficiency"),
    "waste_shifted": (_m_waste_shifted, "result.identity_waste"),
    "busy_column_doubled": (_m_busy_column_doubled, "result.unit_busy_domain_s"),
    "allocated_column_rescaled_only": (
        _m_allocated_column_rescaled_only,
        "result.ratio_internal",
    ),
    "negative_item_cpu": (_m_negative_item_cpu, "result.items_finite"),
    "nan_item_wall": (_m_nan_item_wall, "result.items_finite"),
    "node_class_flipped": (_m_node_class_flipped, "result.node_class_rule"),
    "memory_figure_crosses_threshold": (
        _m_memory_figure_crosses_threshold,
        "result.node_class_rule",
    ),
    "cores_zero": (_m_cores_zero, "result.cores_type"),
    "domains_rescaled_consistently": (_m_domains_rescaled_consistently, "result.domains_evidenced"),
    "window_below_items": (_m_window_below_items, "result.window_covers_items"),
    "t_serial_column_shifted": (_m_t_serial_column_shifted, "result.identity_t_serial"),
    "item_cap_above_cores": (_m_item_cap_above_cores, "result.item_caps_within_cores"),
    "ledger_key_dropped": (_m_ledger_key_dropped, "result.ledger_keys"),
    "cores_above_allocation": (_m_cores_above_allocation, "result.cores_within_allocation"),
    "envelope_wall_below_window": (_m_envelope_wall_below_window, "result.window_within_job_wall"),
    "envelope_field_missing": (_m_envelope_field_missing, "result.envelope_fields"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutants_are_rejected(evidence: dict, name: str) -> None:
    mutate, expected_check = MUTANTS[name]
    doc = copy.deepcopy(evidence)
    mutate(doc)
    report = audit_mod.audit(doc)
    assert report["verdict"] == "FAIL", name
    assert report["claim_readiness"] == "NOT_READY", name
    failed = {c["id"] for c in report["checks"] if not c["ok"]}
    assert expected_check in failed, (name, sorted(failed))
    covered = {cid for f in report["findings"] for cid in f.get("check_ids", [])}
    assert expected_check in covered, name
    assert not [f for f in report["findings"] if "uncovered_failed_check" in f["id"]], name


def test_strict_reader_rejects_hostile_json(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError):
        audit_mod.load_json_strict(duplicate)
    nan_text = tmp_path / "nan.json"
    nan_text.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        audit_mod.load_json_strict(nan_text)


# ------------------------------------------------------- repaired control
def _repaired(evidence: dict) -> dict:
    result = copy.deepcopy(evidence["result"])
    job = copy.deepcopy(evidence["remote_job"])
    cores = int(job["request_cpus"])
    led = result["ledger"]
    window = float(led["window_s"])
    busy = sum(float(i["cpu_s"]) for i in result["item_summaries"])
    t_serial = sum(float(i["wall_s"]) for i in result["item_summaries"])
    result["cores"] = cores
    led["cores"] = cores
    led["busy_domain_s"] = busy / cores
    led["allocated_domain_s"] = window
    led["utilisation"] = busy / (cores * window)
    led["effective_efficiency"] = t_serial / window
    led["waste_domain_s"] = window - t_serial
    led["envelope_core_s"] = cores * float(job["wall_s"])
    led["envelope_busy_fraction"] = busy / (cores * float(job["wall_s"]))
    result["items"] = [
        {
            "id": item["id"],
            "type": item["type"],
            "cls": item["cls"],
            "params": {"threads": cores},
        }
        for item in result["item_summaries"]
    ]
    record = result["node_class_record"]
    record["mem_total_gb_decimal"] = record["mem_total_kb"] * 1024.0 / 1e9
    return {"schema": evidence["schema"], "remote_job": job, "result": result}


def test_repaired_control_passes_and_is_ready(evidence: dict) -> None:
    report = audit_mod.audit(_repaired(evidence))
    assert report["verdict"] == "PASS", [f["id"] for f in report["findings"] if f["blocking"]]
    assert report["claim_readiness"] == "READY", report["readiness_reasons"]
    assert not [f for f in report["findings"] if f["blocking"]]
    # the envelope gap stays visible as a non-blocking finding
    ids = {f["id"] for f in report["findings"]}
    assert "result.envelope_not_covered" in ids


@pytest.mark.parametrize(
    "name",
    [
        "envelope_removed",
        "cores_below_allocation",
        "memory_unit_mislabeled",
        "envelope_not_disclosed",
        "item_caps_removed",
    ],
)
def test_readiness_axis_is_independent_of_the_verdict(evidence: dict, name: str) -> None:
    doc = _repaired(evidence)
    if name == "envelope_removed":
        del doc["remote_job"]
    elif name == "cores_below_allocation":
        result = doc["result"]
        led = result["ledger"]
        cores = 8
        window = float(led["window_s"])
        busy = sum(float(i["cpu_s"]) for i in result["item_summaries"])
        result["cores"] = cores
        led["cores"] = cores
        led["busy_domain_s"] = busy / cores
        led["allocated_domain_s"] = window
        led["utilisation"] = busy / (cores * window)
        for definition in result["items"]:
            definition["params"]["threads"] = cores
    elif name == "memory_unit_mislabeled":
        record = doc["result"]["node_class_record"]
        record["mem_total_gb_decimal"] = record["mem_total_kb"] / 1e6
    elif name == "envelope_not_disclosed":
        del doc["result"]["ledger"]["envelope_core_s"]
        del doc["result"]["ledger"]["envelope_busy_fraction"]
    elif name == "item_caps_removed":
        del doc["result"]["items"]
    report = audit_mod.audit(doc)
    assert report["verdict"] == "PASS", [f["id"] for f in report["findings"] if f["blocking"]]
    assert report["claim_readiness"] == "NOT_READY", name


def test_comparability_requires_a_same_family_counterpart(evidence: dict) -> None:
    doc = _repaired(evidence)
    twin = copy.deepcopy(doc["result"])
    twin["node_class"] = "slow"
    twin["node_class_record"]["node_class"] = "slow"
    twin["node_class_record"]["mem_total_kb"] = 592000000
    twin["node_class_record"]["mem_total_gb_decimal"] = 592000000 * 1024.0 / 1e9
    doc["container_smoke"] = twin
    report = audit_mod.audit(doc)
    assert report["comparability"]["batch_class_claim_supported"] is True
    assert report["comparability"]["same_arch_opposite_class_pairs"] == [
        ["result", "container_smoke"]
    ]


# --------------------------------------------------------------- CLI
def test_cli_exit_codes(evidence: dict, tmp_path: Path) -> None:
    tool = str(TOOLS / (AUDIT_MODULE + ".py"))
    env = dict(os.environ)
    env["PYTHONPATH"] = "%s:%s" % (REPO / "src", REPO / "tools")

    committed = subprocess.run(
        [sys.executable, tool, "--evidence", str(EVIDENCE), "--quiet"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert committed.returncode == 1, committed.stdout
    assert "verdict=FAIL" in committed.stdout

    repaired_path = tmp_path / "repaired.json"
    repaired_path.write_text(json.dumps(_repaired(evidence)), encoding="utf-8")
    repaired = subprocess.run(
        [sys.executable, tool, "--evidence", str(repaired_path), "--quiet"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert repaired.returncode == 0, repaired.stdout

    hostile = tmp_path / "hostile.json"
    hostile.write_text('{"result": {"ledger": {}}, "result": {}}', encoding="utf-8")
    broken = subprocess.run(
        [sys.executable, tool, "--evidence", str(hostile), "--quiet"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert broken.returncode == 2, broken.stdout


# ------------------------------------------------------- container micro run
def test_container_microrun_end_to_end(microrun: dict) -> None:
    report = audit_mod.audit(microrun)
    block = report["blocks"]["result"]
    for cid in IDENTITY_CHECKS:
        entry = _check(block, "result.%s" % cid)
        assert entry["ok"], entry["detail"]
    rec = block["recomputed"]
    assert rec["rounded_transcription"] is False
    assert rec["busy_core_s"] > 0.0
    assert rec["t_serial_s"] > 0.0
    assert rec["unit_factor_allocated"] == pytest.approx(rec["cores"], rel=1e-12)
    assert rec["unit_factor_busy"] == pytest.approx(rec["cores"], rel=1e-12)
    assert report["verdict"] == "FAIL"
    ids = {f["id"] for f in report["findings"]}
    assert "result.component_columns_not_reference_units" in ids
    assert "result.envelope_missing" in ids
    readiness = {entry["id"]: entry["ok"] for entry in report["readiness"]}
    assert readiness["result.item_caps_recorded"] is True
    assert readiness["result.envelope_metadata"] is False
    assert readiness["result.arch_recorded"] is True
    assert not [f for f in report["findings"] if "uncovered_failed_check" in f["id"]]


def test_container_microrun_ledger_matches_the_harness_definition(microrun: dict) -> None:
    """The fresh run must reproduce the harness ledger function bit for bit."""
    spec = importlib.util.spec_from_file_location("t14_harness", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    led = microrun["ledger"]
    recomputed = harness.three_column_ledger(
        microrun["item_summaries"],
        domains=microrun["domains"],
        cores=microrun["cores"],
        window_s=led["window_s"],
    )
    for key, value in recomputed.items():
        assert led[key] == value, key

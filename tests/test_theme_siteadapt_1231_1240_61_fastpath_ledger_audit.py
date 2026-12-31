"""Independent audit of the three-column ledger of the fast-path benchmark harness.

Covers the audit tool ``tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py`` and the
fail-closed ledger flags added to ``benchmarks/suboff_fast_cpu_node.py``:

* the mutation self-test of the auditor (every semantic / malformed mutation must be rejected,
  no crash, legitimate record accepted);
* the harness' own ``ledger_violations`` flags (a ledger whose effective efficiency leaves the
  unit interval -- which silently produces a negative waste column -- must be flagged);
* a real micro run of the harness whose record is audited end to end;
* a real phase probe that separates the CPU spent inside the stepping window from the CPU spent
  before and after it, and derives the canonical three-column ledger of the same run.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AUDIT_TOOL = REPO / "tools" / "theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py"
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_mod = _load(AUDIT_TOOL, "_fastpath_ledger_audit")
harness_mod = _load(HARNESS, "_fast_cpu_harness")


def test_mutation_selftest_rejects_everything() -> None:
    result = audit_mod.selftest()
    assert result["legitimate_accepted"] is True
    assert result["n_mutations"] >= 12, result["n_mutations"]
    assert result["n_rejected"] == result["n_mutations"], [
        name for name, v in result["mutations"].items() if not v.get("rejected")
    ]
    assert result["n_crashes"] == 0
    assert result["ok"] is True


def test_auditor_flags_negative_waste_record() -> None:
    record = audit_mod.legitimate_record()
    rep = record["repeats"][0]
    rep.update(
        {
            "cpu_total_s": 100.0 * 64 * 1.5,
            "cpu_user_s": 100.0 * 64 * 1.5,
            "cpu_sys_s": 0.0,
            "effective_efficiency": 1.5,
            "waste": -0.5,
        }
    )
    result = audit_mod.audit_record(record)
    assert result["ok"] is False
    assert any("EFF_RANGE" in reason for reason in result["blocking"]), result["blocking"]
    assert any("WASTE_RANGE" in reason for reason in result["blocking"]), result["blocking"]


def test_auditor_rejects_duplicate_keys_and_non_finite_json(tmp_path: Path) -> None:
    dup = tmp_path / "dup.json"
    dup.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    with pytest.raises(ValueError):
        audit_mod.load_json_strict(dup)
    nan = tmp_path / "nan.json"
    nan.write_text('{"schema": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        audit_mod.load_json_strict(nan)


def test_harness_ledger_violations_flags_out_of_range() -> None:
    clean = harness_mod.ledger_violations(
        utilization=0.5,
        effective_efficiency=0.25,
        waste=0.75,
        sres_wall_s=10.0,
        sres_setup_s=5.0,
    )
    assert clean == []

    over = harness_mod.ledger_violations(
        utilization=0.5,
        effective_efficiency=1.5,
        waste=-0.5,
        sres_wall_s=10.0,
        sres_setup_s=5.0,
    )
    assert "EFFECTIVE_EFFICIENCY_OUT_OF_UNIT_INTERVAL" in over
    assert "WASTE_OUT_OF_UNIT_INTERVAL" in over

    negative_window = harness_mod.ledger_violations(
        utilization=0.0,
        effective_efficiency=0.25,
        waste=0.75,
        sres_wall_s=4.0,
        sres_setup_s=5.0,
    )
    assert "NEGATIVE_USEFUL_WINDOW" in negative_window

    non_finite = harness_mod.ledger_violations(
        utilization=float("nan"),
        effective_efficiency=0.25,
        waste=0.75,
        sres_wall_s=10.0,
        sres_setup_s=5.0,
    )
    assert "UTILIZATION_OUT_OF_UNIT_INTERVAL" in non_finite


def _run_harness(tmp_path: Path) -> dict:
    out = tmp_path / "bench.json"
    cmd = [
        sys.executable,
        "-u",
        str(HARNESS),
        "--L",
        "20",
        "--P",
        "2",
        "--steps",
        "20",
        "--warm",
        "5",
        "--log-every",
        "10",
        "--threads",
        "2",
        "--repeats",
        "1",
        "--node-label",
        "node-test",
        "--tag",
        "audit",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_real_record_is_audited_clean_with_advisory_findings(tmp_path: Path) -> None:
    record = _run_harness(tmp_path)
    rep = record["repeats"][0]
    assert "ledger_provenance" in rep
    assert rep["ledger_violations"] == []
    assert record["summary"]["ledger_clean"] is True
    assert record["summary"]["ledger_violations"] == []

    result = audit_mod.audit_record(record)
    assert result["ok"] is True, result["blocking"]
    assert result["n_repeats_audited"] == 1
    codes = {finding["code"] for finding in result["repeats"][0]["advisory"]}
    assert audit_mod.ADV_DENOMINATOR_MISMATCH in codes
    assert audit_mod.ADV_NUMERATOR_SCOPE in codes
    assert audit_mod.ADV_AFFINITY_DENOMINATOR in codes
    assert audit_mod.ADV_MISSING_WAITED in codes
    assert audit_mod.ADV_ROUNDING in codes
    assert audit_mod.ADV_CANONICAL_UNAVAILABLE in codes
    canonical = next(
        f for f in result["repeats"][0]["advisory"] if f["code"] == audit_mod.ADV_CANONICAL_UNAVAILABLE
    )
    assert any("MISSING_PAIR" in reason for reason in canonical.get("reasons", []))


def test_phase_probe_separates_cpu_and_yields_canonical_ledger(tmp_path: Path) -> None:
    cmd, env = audit_mod.build_solver_command(
        ["--L", "20", "--P", "2", "--steps", "10", "--warm", "2", "--log-every", "5",
         "--threads", "2", "--tag", "probe"],
        "",
    )
    probe = audit_mod.probe_phases(cmd, cwd=REPO, env=env, timeout_s=300.0)
    assert probe["returncode"] == 0
    window = probe["stepping_window"]
    assert window is not None, "no stepping window measured"
    assert window["wall_s"] > 0.0
    assert window["cpu_core_s"] > 0.0

    # the polled process-tree CPU must agree with the kernel's child accounting
    polled = float(probe["tree_cpu_final_s"])
    rusage = float(probe["rusage_children_delta_s"])
    assert abs(polled - rusage) <= 0.05 * rusage, (polled, rusage)

    comparison = audit_mod.compare_with_probe(probe)
    assert comparison["canonical"]["ok"] is True, comparison["canonical"]
    canonical = comparison["canonical"]["ledger"]
    heq = comparison["harness_equivalent"]
    assert 0.0 <= canonical["effective_efficiency"] <= 1.0
    assert 0.0 <= canonical["utilization"] <= 1.0
    # the harness numerator covers CPU outside the stepping window, so it can only overstate
    assert heq["effective_efficiency"] >= canonical["effective_efficiency"]
    assert comparison["cpu_decomposition"]["cpu_outside_fraction"] > 0.0

    (tmp_path / "probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    (tmp_path / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

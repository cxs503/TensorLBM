"""Tests of the AD micro-benchmark audit harness (theme-adapp-1231-1450-03).

These tests exercise the *audit tooling*, not the subject: the dependency-free schema
validator, the hardened gate (remediation demonstrator) and the corrected FD reference.
The subject files are never modified.  Runtime is a few seconds (one tiny L=8 / 2-step
rollout family).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-1231-1450-03_micro_bench_audit.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("micro_bench_audit_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = _load_tool()


def _control_record() -> dict:
    committed = audit.committed_result()
    return {
        **committed,
        "grad_is_none": False,
        "mults_used_fd": [],
        "wall_full_s": 1.0,
        "peak_rss_kb": 1.0,
    }


class TestValidator:
    def test_committed_result_validates_against_subject_schema(self):
        schema = json.loads(audit.SCHEMA_PATH.read_text(encoding="utf-8"))
        assert audit.validate_minimal(audit.committed_result(), schema) == []

    def test_subject_schema_accepts_extra_property_and_negative_time(self):
        """Characterises the gap the audit found: the declared schema is open and unbounded."""
        schema = json.loads(audit.SCHEMA_PATH.read_text(encoding="utf-8"))
        committed = audit.committed_result()
        assert audit.validate_minimal({**committed, "peak_rss_mb": 123.0}, schema) == []
        assert audit.validate_minimal({**committed, "total_s": -1.0}, schema) == []
        assert audit.validate_minimal({**committed, "n_steps": "10"}, schema) != []
        assert audit.validate_minimal({**committed, "verdict": "OK"}, schema) != []

    def test_strict_schema_rejects_all_four_invalid_documents(self):
        strict = audit.strict_schema()
        committed = audit.committed_result()
        invalid = {
            "extra_property_peak_rss_mb": {**committed, "peak_rss_mb": 123.0},
            "wrong_type_n_steps_string": {**committed, "n_steps": "10"},
            "negative_total_s": {**committed, "total_s": -1.0},
            "illegal_verdict_OK": {**committed, "verdict": "OK"},
        }
        for name, doc in invalid.items():
            assert audit.validate_minimal(doc, strict) != [], name

    def test_strict_schema_accepts_control_record(self):
        assert audit.validate_minimal(_control_record(), audit.strict_schema()) == []


class TestHardenedGate:
    def _gate(self, record, *, pinned=None, wall_s=1.0, peak_rss_kb=1.0):
        return audit.hardened_verdict(
            record, pinned=pinned, wall_s=wall_s, peak_rss_kb=peak_rss_kb
        )

    def test_control_passes(self):
        committed = audit.committed_result()
        pinned = {k: committed[k] for k in ("cd", "ad_grad", "fd_grad")}
        gate = self._gate(_control_record(), pinned=pinned)
        assert gate["verdict"] == "PASS", gate

    def test_common_mode_normalisation_is_rejected(self):
        """A x2 normalisation defect leaves rel_err untouched; the pinned checks must catch it."""
        committed = audit.committed_result()
        pinned = {k: committed[k] for k in ("cd", "ad_grad", "fd_grad")}
        record = _control_record()
        for key in ("cd", "ad_grad", "fd_grad"):
            record[key] = 2.0 * record[key]
        gate = self._gate(record, pinned=pinned)
        assert gate["verdict"] == "FAIL"
        assert set(gate["failed"]) == {"pinned_cd", "pinned_ad_grad", "pinned_fd_grad"}

    def test_zero_gradient_is_rejected(self):
        committed = audit.committed_result()
        pinned = {k: committed[k] for k in ("cd", "ad_grad", "fd_grad")}
        record = _control_record()
        record.update({"ad_grad": 0.0, "fd_grad": 0.0, "rel_err": 0.0, "grad_is_none": True})
        gate = self._gate(record, pinned=pinned)
        assert gate["verdict"] == "FAIL"
        assert "gradient_present_and_nonzero" in gate["failed"]

    def test_wall_over_limit_is_rejected(self):
        gate = self._gate(_control_record(), pinned=None, wall_s=audit.WALL_LIMIT_S + 0.1)
        assert gate["verdict"] == "FAIL"
        assert "wall_le_limit" in gate["failed"]

    def test_missing_peak_rss_is_rejected(self):
        gate = self._gate(_control_record(), pinned=None, peak_rss_kb=None)
        assert gate["verdict"] == "FAIL"
        assert "peak_rss_recorded" in gate["failed"]

    def test_extra_property_is_rejected(self):
        gate = self._gate({**_control_record(), "surprise": 1}, pinned=None)
        assert gate["verdict"] == "FAIL"
        assert "strict_schema" in gate["failed"]

    def test_pinned_none_skips_pinned_checks(self):
        gate = self._gate(_control_record(), pinned=None)
        assert gate["verdict"] == "PASS", gate
        assert gate["pinned_skipped"] is True
        assert not any(name.startswith("pinned_") for name in gate["checks"])


class TestCorrectedFdReference:
    """Tiny real rollout family (L=8, 2 steps): the subject FD helper vs the corrected one."""

    @pytest.fixture(scope="class")
    def bench(self):
        return audit.load_bench()

    def test_subject_fd_helper_drops_cfg_mults(self, bench):
        """Finding: ``_cd_for`` builds its geometry from the passed multipliers only."""
        cfg = bench.SuboffAdConfig(
            L=8.0,
            n_steps=2,
            re=1000.0,
            u_in=0.06,
            rho0=1.0,
            device="cpu",
            dtype="float64",
            checkpoint=True,
            mults={"nose_len_mult": 1.1},
        )
        dropped = bench._cd_for({audit.PARAM: 1.0}, cfg)
        kept = bench._cd_for({**cfg.mults, audit.PARAM: 1.0}, cfg)
        assert abs(dropped - kept) > 0.0
        assert abs(dropped - kept) / abs(kept) > 1e-6

    def test_hardened_run_keeps_mults_and_validates(self, bench):
        record = audit.hardened_run(bench, mults={"nose_len_mult": 1.1}, L=8.0, n_steps=2)
        record["wall_full_s"] = 1.0
        record["peak_rss_kb"] = 1.0
        assert record["mults_used_fd"] == ["nose_len_mult"]
        assert record["grad_is_none"] is False
        assert record["ad_grad"] != 0.0
        assert audit.validate_minimal(record, audit.strict_schema()) == []
        gate = audit.hardened_verdict(record, pinned=None, wall_s=1.0, peak_rss_kb=1.0)
        assert gate["verdict"] == "PASS", gate

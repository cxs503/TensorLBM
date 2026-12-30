"""Residual adversarial tests for the AD/FD evidence bundle validator."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "theme-adapp-1230-1826-59_strict_gate.py"
_spec = importlib.util.spec_from_file_location("ad_fd_residual_gate", GATE)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


@pytest.fixture(scope="session")
def h():
    return G.load_harness()


@pytest.fixture(scope="session")
def audit(h):
    return G.run_audit(h)


@pytest.fixture(scope="session")
def canonical(audit):
    return audit["canonical"]


@pytest.fixture(scope="session")
def mutations(canonical):
    return dict(G.mutation_cases(canonical))


def test_canonical_bundle_validates(h, canonical):
    assert G.validate_results(canonical, h) is True
    assert canonical["all_gated_pass"] is True
    assert len(canonical["cases"]) == 10


@pytest.mark.parametrize("name", G.MUTATION_NAMES)
def test_legacy_false_accept_and_strict_rejection(h, canonical, mutations, name):
    altered = mutations[name]
    h.validate_results(altered)
    with pytest.raises(ValueError):
        G.validate_results(altered, h)


@pytest.mark.parametrize(
    "name",
    (
        "canonical",
        "reordered_cases",
        "json_roundtrip",
        "real_2x2x2_rerun",
        "existing_4x4x4_bundle",
    ),
)
def test_legal_controls_accepted(h, audit, name):
    control = next(row for row in audit["legal_controls"] if row["name"] == name)
    assert control["accepted"] is True
    assert G.validate_results(control["results"], h) is True


def test_audit_summary(audit):
    summary = audit["summary"]
    assert audit["ok"] is True
    assert summary["mutations_total"] == 36
    assert summary["legacy_false_accepts"] == 36
    assert summary["strict_rejections"] == 36
    assert summary["legal_controls_total"] == 5
    assert summary["legal_controls_accepted"] == 5


def test_audit_binds_harness_source(audit):
    digest = audit["summary"]["harness_sha256"]
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)
    assert digest == hashlib.sha256(G.HARNESS.read_bytes()).hexdigest()


def test_strict_gate_rejects_non_mapping(h):
    with pytest.raises(ValueError, match="must be an object"):
        G.validate_results([], h)


def test_strict_gate_rejects_bool_top_level_tau(h, canonical):
    altered = copy.deepcopy(canonical)
    altered["tau"] = True
    with pytest.raises(ValueError, match="must be a number"):
        G.validate_results(altered, h)


def test_strict_gate_rejects_extra_fd_step_key(h, canonical):
    altered = copy.deepcopy(canonical)
    altered["fd_steps"]["float16"] = 1e-3
    with pytest.raises(ValueError, match="fd_steps keys mismatch"):
        G.validate_results(altered, h)

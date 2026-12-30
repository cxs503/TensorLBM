"""Regression tests for the X164 adversarial audit of X160."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x164_x160_evidence_gate_audit as x164  # noqa: E402


@pytest.fixture(scope="module")
def original():
    return x164.x160.load_json_strict(x164.REPO_ROOT / x164.x160.ARTIFACT_REL)


@pytest.fixture(scope="module")
def base(original):
    return x164.x160.normalized_control(original, x164.REPO_ROOT)


@pytest.fixture(scope="module")
def payload():
    return x164.build_payload()


def test_defect_is_reproduced(payload):
    assert payload["summary"] == {
        "n_invalid_probes": 12,
        "current_x160_check_evidence_rc": 1,
        "n_x160_false_accept": 10,
        "n_x160_ftt_ci_false_eligible": 1,
        "n_x160_dimension_diagnostic_defect": 1,
        "n_x164_strict_rejection": 12,
        "n_controls": 4,
        "n_x164_control_accept": 4,
        "defect_reproduced": True,
    }


@pytest.mark.parametrize("name", x164.INVALID_PROBES)
def test_predeclared_invalid_probe_is_rejected(payload, name):
    row = next(item for item in payload["mutations"] if item["probe"] == name)
    assert row["x164_rejected"] is True
    if row["category"] in {"evidence_provenance", "artifact_type", "protocol_ci"}:
        assert row["x160_accepted"] is True
    if name == "committed_prereg_hash_stale":
        assert row["x160_cli_rc"] == 1
        assert row["x160_accepted"] is False
    if name == "transposed_grid_flow_through":
        assert row["x160_defect_observed"] is True
        assert row["x164_flow_through_steps"] * 2 == pytest.approx(
            row["x160_flow_through_steps"]
        )


@pytest.mark.parametrize("name", x164.LEGAL_CONTROLS)
def test_legal_control_is_accepted(payload, name):
    row = next(item for item in payload["controls"] if item["control"] == name)
    assert row["x160_accepted"] is True
    assert row["x164_accepted"] is True


def test_committed_bundle_has_three_distinct_prereg_hashes(payload):
    row = payload["mutations"][0]
    assert row["recorded_prereg_sha256"] == "0bd504723657f5327b271455c07960f9d000f0053e0e65e9a7bee2d52db897ee"
    assert row["repository_prereg_sha256"] == x164.REPOSITORY_PREREG_SHA256
    assert row["registered_prereg_sha256"] == x164.REGISTERED_PREREG_SHA256
    assert len({row["recorded_prereg_sha256"], row["repository_prereg_sha256"], row["registered_prereg_sha256"]}) == 3


def test_existing_x160_cli_test_reproduces_one_failure():
    env = dict(os.environ)
    env["PYTHONPATH"] = "src:."
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tools/suboff_accuracy/x160_test_x158_strict_gate_audit.py::test_cli_check_evidence_returns_zero",
            "--disable-warnings",
        ],
        cwd=x164.REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "1 failed" in proc.stdout


def test_current_x160_evidence_is_rejected_by_strict_gate():
    assert x164.x160.check_evidence(x164.REPO_ROOT) is False
    assert x164.strict_check_evidence(
        x164.REPO_ROOT / x164.x160.EVIDENCE_REL,
        x164.REPO_ROOT / x164.x160.MARKDOWN_REL,
        x164.REPO_ROOT,
    ) is False


def test_correct_prereg_text_matches_registered_hash():
    import hashlib

    assert hashlib.sha256(x164._correct_prereg_text().encode("utf-8")).hexdigest() == x164.REGISTERED_PREREG_SHA256


def test_grid_shape_float_coercion_is_rejected(base):
    mutated = json.loads(json.dumps(base))
    mutated["benchmark_meta"]["grid_shape"] = [80.0, 40.0, 40.0]
    assert x164.x160.strict_validate_artifact(mutated, x164.REPO_ROOT) == []
    assert any("grid_shape" in error for error in x164.strict_validate_artifact(mutated, x164.REPO_ROOT))


def test_anchor_speed_int_coercion_is_rejected(base):
    mutated = json.loads(json.dumps(base))
    mutated["benchmark_meta"]["anchor_speed_kn"] = 16
    assert x164.x160.strict_validate_artifact(mutated, x164.REPO_ROOT) == []
    assert any("anchor_speed_kn" in error for error in x164.strict_validate_artifact(mutated, x164.REPO_ROOT))


def test_ftt_ci_probe_distinguishes_blocking_methods():
    artifact = x164._synthetic_protocol_artifact("sine")
    target = x164.x160.protocol_eligibility(artifact, x164.REPO_ROOT)
    strict = x164.strict_protocol_eligibility(artifact, x164.REPO_ROOT)
    assert target["eligible"] is True
    assert target["confidence95_half_width_pct"] < 1.0
    assert strict["eligible"] is False
    assert strict["ftt_block_ci95_pct"] > 1.0
    assert strict["n_ftt_blocks"] >= 8


def test_constant_protocol_control_is_accepted():
    artifact = x164._synthetic_protocol_artifact("constant")
    assert x164.x160.protocol_eligibility(artifact, x164.REPO_ROOT)["eligible"] is True
    assert x164.strict_protocol_eligibility(artifact, x164.REPO_ROOT)["eligible"] is True


def test_transposed_grid_uses_streamwise_x_dimension():
    artifact = x164._synthetic_protocol_artifact("constant", [40, 80, 40])
    target = x164.x160.protocol_eligibility(artifact, x164.REPO_ROOT)
    strict = x164.strict_protocol_eligibility(artifact, x164.REPO_ROOT)
    assert target["flow_through_steps"] == pytest.approx(133.33333333333334)
    assert strict["flow_through_steps"] == pytest.approx(66.66666666666667)
    assert strict["domain_dimension"] == "x"


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x164.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_strict_json_rejects_nonfinite_and_overflow(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        x164.load_json_strict(path)


@pytest.mark.parametrize(
    "value,expected",
    [("a" * 40, True), ("A" * 40, False), ("a" * 39, False), (None, False), ("g" * 40, False)],
)
def test_commit_contract(value, expected):
    actual = bool(x164.COMMIT_RE.fullmatch(value)) if isinstance(value, str) else False
    assert actual is expected


@pytest.mark.parametrize(
    "value,expected",
    [("a" * 64, True), ("A" * 64, False), ("a" * 63, False), (None, False), ("g" * 64, False)],
)
def test_sha256_contract(value, expected):
    actual = bool(x164.SHA256_RE.fullmatch(value)) if isinstance(value, str) else False
    assert actual is expected


def test_target_and_input_pins_match(payload):
    assert payload["target"]["commit"] == "46d2f32645798bdf5c74dde930e81534798ea7bc"
    assert payload["target"]["sha256"] == x164.TARGET_CODE_SHA256
    assert payload["target"]["matches_prereg"] is True
    assert payload["input"]["artifact_sha256"] == x164.PINNED_INPUT_SHA256[x164.x160.ARTIFACT_REL.as_posix()]
    assert payload["input"]["results_sha256"] == x164.PINNED_INPUT_SHA256[x164.x160.RESULTS_REL.as_posix()]
    assert payload["input"]["case_sha256"] == x164.PINNED_INPUT_SHA256[x164.x160.CASE_REL.as_posix()]


def test_scope_makes_no_physical_claim(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["physical_validation"] is False


def test_findings_are_severity_ranked(payload):
    assert [item["id"] for item in payload["findings"]] == [
        "X164-F1",
        "X164-F2",
        "X164-F3",
        "X164-F4",
    ]
    assert [item["severity"] for item in payload["findings"]] == [
        "high",
        "high",
        "medium",
        "high",
    ]


def test_evidence_files_exist_and_are_bounded():
    for rel in (x164.EVIDENCE_REL, x164.MARKDOWN_REL, x164.PREREG_REL):
        path = x164.REPO_ROOT / rel
        assert path.is_file()
        assert path.stat().st_size < 5_000_000


def test_cli_check_evidence_returns_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x164_x160_evidence_gate_audit.py", "--check-evidence"],
        cwd=x164.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["evidence_reproduces"] is True


def test_markdown_contains_key_numbers_and_limits(payload):
    text = x164.render_markdown(payload)
    assert "12/12" in text
    assert "4/4" in text
    assert "0.686045" in text
    assert "1.498211" in text
    assert "physical" in text
    assert "待独立复核" in text

"""Contract tests for the production common-GEMM route audit.

The committed evidence under ``docs/theme_siteadapt_1229_1943_42`` was produced by
``tools/theme_siteadapt_1229_1943_42_route_audit.py`` on the CPU runner; these
tests re-check it against the fail-closed verifier, mutate it to prove that the
verifier is not a rubber stamp, and re-run the audit tooling on a micro case.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from theme_siteadapt_1229_1943_42_route_verify import (  # noqa: E402
    normalize_published,
    verify,
)

EVIDENCE = REPO / "docs" / "theme_siteadapt_1229_1943_42" / "evidence.json"
HUNT = REPO / "docs" / "theme_siteadapt_1229_1943_42" / "fallback_hunt.json"
PUBLISHED = REPO / "docs" / "theme_siteadapt_1229_1722_25" / "result.json"
PUBLISHED_BASELINE = REPO / "docs" / "theme_siteadapt_1229_1722_25" / "baseline.json"
AUDIT_TOOL = REPO / "tools" / "theme_siteadapt_1229_1943_42_route_audit.py"
VERIFY_TOOL = REPO / "tools" / "theme_siteadapt_1229_1943_42_route_verify.py"
PROBE_CHILD = REPO / "tools" / "theme_siteadapt_1229_1943_42_route_probe_child.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hunt() -> dict:
    return json.loads(HUNT.read_text(encoding="utf-8"))


def _codes(record: dict, **kwargs) -> set[str]:
    return {violation["code"] for violation in verify(record, **kwargs)}


def _arm(record: dict, backend: str) -> dict:
    return next(arm for arm in record["arms"] if arm["backend_requested"] == backend)


def _probe_run(record: dict, backend: str) -> dict:
    return next(run for run in _arm(record, backend)["runs"] if run.get("mode") == "probe")


def test_committed_evidence_passes_contract(evidence: dict) -> None:
    assert verify(evidence) == []
    assert verify(evidence, require_source_match=True, root=REPO) == []


def test_published_evidence_fails_the_strict_contract() -> None:
    result = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    baseline = json.loads(PUBLISHED_BASELINE.read_text(encoding="utf-8"))
    codes = _codes(normalize_published(result, baseline))
    assert "executed_kernel_missing" in codes
    assert "timing_repetitions" in codes
    assert "duplicate_run_id" not in codes


def test_probe_counts_executed_kernel_per_product(evidence: dict) -> None:
    smallk = _probe_run(evidence, "smallk")
    calls = smallk["kernel_calls"]
    assert set(calls) == {"4x19@19x211680", "19x29@29x211680"}
    for record in calls.values():
        assert record["calls"] == record["used"] == 22
        assert record["fallback"] == 0
    torch_run = _probe_run(evidence, "torch")
    assert torch_run["kernel_calls"] == {}
    threads = evidence["config"]["threads"]
    for backend in ("torch", "smallk"):
        peak = _probe_run(evidence, backend)["threads_peak"]
        assert isinstance(peak, int) and 1 <= peak <= threads + 4


def test_arms_are_bitwise_identical_and_match_published(evidence: dict) -> None:
    comparison = evidence["comparison"]
    assert comparison["field_sha256_equal_all"] is True
    assert comparison["ct_sha256_equal_all"] is True
    assert comparison["ct_max_rel_diff"] == 0.0
    reconciliation = evidence["published_reconciliation"]
    assert reconciliation["published_result"]["claims_match_recomputation"] is True
    assert reconciliation["published_baseline"]["claims_match_recomputation"] is True
    for backend, rows in reconciliation["my_runs_vs_published"].items():
        assert rows, backend
        for row in rows:
            assert row["field_sha256_equal"] is True
            assert row["ct_sha256_equal"] is True
            assert row["ct_max_rel_diff_vs_published"] == 0.0


def test_semantics_records_fallbacks_and_autograd_asymmetry(evidence: dict) -> None:
    cases = {case["case"]: case for case in evidence["semantics"]}
    assert cases["out_shape_mismatch"]["error_type"] == "RuntimeError"
    assert cases["illegal_backend"]["error_type"] == "ValueError"
    assert cases["requires_grad_torch"]["outcome"] == "error"
    # the opt-in arm silently drops the autograd connection instead of raising
    autograd = cases["requires_grad_smallk"]
    assert autograd["outcome"] == "ok"
    assert autograd["kernel_used"] == 1
    assert autograd["detail"]["requires_grad"] is False
    assert autograd["detail"]["grad_fn"] is None
    for name in ("K_above_max", "R_above_max", "unsupported_dtype", "noncontiguous_out"):
        assert cases[name]["kernel_used"] == 0, name
        assert cases[name]["detail"]["bitwise_equal_torch"] is True, name
    assert cases["mode_float32_forward"]["kernel_used"] == 1
    production = cases["production_shapes_bitwise"]["detail"]
    assert set(production) == {
        "float32_4x19",
        "float32_19x29",
        "float64_4x19",
        "float64_19x29",
    }
    assert all(entry["bitwise_equal_torch"] for entry in production.values())


def test_fallback_hunt_found_no_silent_fallback(hunt: dict) -> None:
    assert hunt["schema"] == "theme-siteadapt-route-fallback-hunt/1"
    assert hunt["summary"]["n_runs"] == len(hunt["runs"]) >= 10
    assert hunt["summary"]["n_failed"] == 0
    assert hunt["summary"]["n_with_fallback"] == 0
    assert hunt["summary"]["n_without_kernel"] == 0
    for row in hunt["runs"]:
        assert row["kernel_totals"]["calls"] == 44
        assert row["kernel_totals"]["used"] == 44
        assert row["kernel_totals"]["fallback"] == 0


def test_micro_operator_timing_is_bitwise_and_consistent(evidence: dict) -> None:
    micro = evidence["operator_micro_timing"]
    assert micro["threads"] == evidence["config"]["threads"]
    for label in ("P_f", "M_packed"):
        entry = micro["products"][label]
        assert entry["bitwise_equal"] is True
        assert len(entry["torch"]["samples_ms"]) == len(entry["smallk"]["samples_ms"]) >= 5
        assert entry["ratio_median"] > 1.0


def _mutate(evidence: dict, fn) -> dict:
    record = copy.deepcopy(evidence)
    fn(record)
    return record


def _flip_field_digest(record: dict) -> None:
    run = _arm(record, "smallk")["runs"][0]
    digest = run["field"]["sha256"]
    run["field"]["sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]


def _perturb_ct_with_digest(record: dict) -> None:
    from theme_siteadapt_1229_1943_42_route_verify import ct_digest

    run = _arm(record, "torch")["runs"][0]
    run["ct"][3][1] = float(run["ct"][3][1]) * 1.01
    run["ct_sha256"] = ct_digest(run["ct"])


def _perturb_ct_without_digest(record: dict) -> None:
    run = _arm(record, "torch")["runs"][0]
    run["ct"][3][1] = float(run["ct"][3][1]) * 1.01


def _silent_fallback(record: dict) -> None:
    calls = _probe_run(record, "smallk")["kernel_calls"]
    calls["4x19@19x211680"]["used"] = 0
    calls["4x19@19x211680"]["fallback"] = calls["4x19@19x211680"]["calls"]


def _drop_product(record: dict) -> None:
    del _probe_run(record, "smallk")["kernel_calls"]["19x29@29x211680"]


def _contaminate_torch(record: dict) -> None:
    _probe_run(record, "torch")["kernel_calls"] = {
        "4x19@19x211680": {
            "product": "P_f",
            "R": 4,
            "K": 19,
            "calls": 22,
            "used": 22,
            "fallback": 0,
        }
    }


def _thread_oversubscription(record: dict) -> None:
    _probe_run(record, "smallk")["threads_peak"] = record["config"]["threads"] + 10


def _drop_thread_observation(record: dict) -> None:
    _probe_run(record, "smallk")["threads_peak"] = None


def _single_timing_run(record: dict) -> None:
    for backend in ("torch", "smallk"):
        arm = _arm(record, backend)
        timing = [run for run in arm["runs"] if run.get("mode") == "timing"][:1]
        probes = [run for run in arm["runs"] if run.get("mode") == "probe"]
        arm["runs"] = timing + probes


def _failed_run(record: dict) -> None:
    _arm(record, "smallk")["runs"][0]["returncode"] = 1


def _non_finite_ct(record: dict) -> None:
    _arm(record, "torch")["runs"][0]["ct"][0][1] = float("nan")


def _duplicate_run_id(record: dict) -> None:
    runs = _arm(record, "torch")["runs"]
    runs[1]["run_id"] = runs[0]["run_id"]


def _break_pair_claim(record: dict) -> None:
    record["comparison"]["timing"]["pairs"][0]["torch_ms"] += 1.0


def _break_micro_claim(record: dict) -> None:
    entry = record["operator_micro_timing"]["products"]["M_packed"]
    entry["smallk"]["median_ms"] = entry["smallk"]["median_ms"] * 0.5


def _break_source_digest(record: dict) -> None:
    record["source_sha256"]["src/tensorlbm/gemm_step.py"] = "0" * 64


def _claim_unsupported_speedup(record: dict) -> None:
    record["comparison"]["timing"]["speedup_supported"] = True


MUTATIONS = [
    ("field_digest", _flip_field_digest, "field_claim_mismatch"),
    ("ct_value_with_digest", _perturb_ct_with_digest, "ct_claim_mismatch"),
    ("ct_value_without_digest", _perturb_ct_without_digest, "ct_digest_mismatch"),
    ("silent_fallback", _silent_fallback, "executed_kernel_missing"),
    ("missing_product", _drop_product, "route_incomplete"),
    ("torch_arm_kernel", _contaminate_torch, "route_contaminated"),
    ("thread_oversubscription", _thread_oversubscription, "thread_contract"),
    ("no_thread_observation", _drop_thread_observation, "thread_observation_missing"),
    ("single_timing_run", _single_timing_run, "timing_repetitions"),
    ("failed_run", _failed_run, "run_failed"),
    ("non_finite_ct", _non_finite_ct, "non_finite"),
    ("duplicate_run_id", _duplicate_run_id, "duplicate_run_id"),
    ("pair_claim", _break_pair_claim, "pairing_claim_mismatch"),
    ("micro_claim", _break_micro_claim, "micro_timing_claim_mismatch"),
    ("unsupported_speedup", _claim_unsupported_speedup, "timing_claim_unsupported"),
]


@pytest.mark.parametrize("name,mutation,expected", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_mutations_are_rejected(evidence: dict, name: str, mutation, expected: str) -> None:
    record = _mutate(evidence, mutation)
    codes = _codes(record)
    assert expected in codes, f"{name}: expected {expected}, got {sorted(codes)}"


def test_source_digest_mutation_needs_the_strict_flag(evidence: dict) -> None:
    record = _mutate(evidence, _break_source_digest)
    assert "source_digest_mismatch" not in _codes(record)
    assert "source_digest_mismatch" in _codes(record, require_source_match=True, root=REPO)


def test_verifier_cli_exit_codes(tmp_path: Path, evidence: dict) -> None:
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(json.dumps(evidence), encoding="utf-8")
    bad.write_text(json.dumps(_mutate(evidence, _silent_fallback)), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    ok = subprocess.run(
        [sys.executable, str(VERIFY_TOOL), "--evidence", str(good), "--root", str(REPO)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    failed = subprocess.run(
        [sys.executable, str(VERIFY_TOOL), "--evidence", str(bad)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert failed.returncode == 1
    assert "executed_kernel_missing" in failed.stdout


def test_probe_child_wraps_the_kernel_entry_point(tmp_path: Path) -> None:
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('probe_child', {str(PROBE_CHILD)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "from tensorlbm.kernels import small_k_gemm as k\n"
        "import torch\n"
        "a = torch.randn(4, 19); x = torch.randn(19, 32); out = torch.empty(4, 32)\n"
        "used = k.small_k_mm_out(a, x, out)\n"
        "print('USED', int(bool(used)))\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO / "src"),
        ROUTE_AUDIT_PROBE_DIR=str(probe_dir),
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "USED" in proc.stdout
    probes = list(probe_dir.glob("probe_*.json"))
    assert probes, "the probe child wrote no evidence file"
    state = json.loads(probes[0].read_text(encoding="utf-8"))
    assert state["kernel"], "no executed-kernel record"
    assert state["threads_max"] >= 1


def test_audit_tool_micro_run(tmp_path: Path) -> None:
    out = tmp_path / "micro_evidence.json"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_TOOL),
            "--out",
            str(out),
            "--stage",
            "t",
            "--L",
            "8",
            "--steps",
            "2",
            "--warm",
            "1",
            "--threads",
            "2",
            "--reps",
            "1",
            "--micro-reps",
            "3",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    record = json.loads(out.read_text(encoding="utf-8"))
    if record["kernel_build_info"]["available"] is not True:
        pytest.skip("small-K kernel unavailable in this environment")
    assert verify(record, min_reps=1) == []
    assert record["comparison"]["field_sha256_equal_all"] is True

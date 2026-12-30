"""Regression tests for the sharded SUBOFF AD runtime request contract."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

import tensorlbm.suboff_ad_shard as shard
from tensorlbm.suboff_ad import SuboffAdConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "benchmarks/theme-adapp-1230-1806-45_runtime_request_audit.py"
SPEC = importlib.util.spec_from_file_location("runtime_request_audit", AUDIT_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(autouse=True)
def clear_distributed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)


def _cfg() -> SuboffAdConfig:
    return SuboffAdConfig(**AUDIT.BASE_CONFIG)


def _cfg_dict() -> dict:
    return dict(AUDIT.BASE_CONFIG)


def _sentinel(*args: object, **kwargs: object) -> None:
    raise AssertionError("startup path must not be reached")


def test_invalid_matrix_is_predeclared_and_unique() -> None:
    assert len(AUDIT.INVALID_CASES) == 18
    assert len({case["name"] for case in AUDIT.INVALID_CASES}) == 18
    assert {case["field"] for case in AUDIT.INVALID_CASES} == {
        "steps",
        "fwd_steps",
        "fd_rel",
        "fd_params",
    }


@pytest.mark.parametrize("case", AUDIT.INVALID_CASES, ids=[case["name"] for case in AUDIT.INVALID_CASES])
def test_run_rank_rejects_invalid_before_process_group(
    case: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shard.dist, "init_process_group", _sentinel)
    with pytest.raises(ValueError, match=case["field"]):
        shard.run_rank(_cfg(), 0, 2, threads=1, **case["kwargs"])


@pytest.mark.parametrize("value", [0, -1, 1.5, True, float("nan"), float("inf")])
def test_sharded_rollout_rejects_invalid_steps_before_geometry(
    value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shard, "SuboffAdGeometry", _sentinel)
    cfg = _cfg()
    plan = shard.plan_shards(cfg.grid.nz, 1)[0]
    with pytest.raises(ValueError, match="n_steps"):
        shard.sharded_rollout(cfg, plan, None, n_steps=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": True},
        {"fwd_steps": -1},
        {"fwd_steps": 1.5},
        {"fd_params": ("r_over_l",), "fd_rel": 0.0},
        {"fd_params": ("not_a_param",), "fd_rel": 1e-2},
        {"fd_params": None, "fd_rel": 1e-2},
    ],
)
def test_spawn_rejects_invalid_before_output_or_worker(
    kwargs: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shard, "_spawn_worker", _sentinel)
    out = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        shard.spawn_sharded(_cfg_dict(), 1, str(out), **kwargs)
    assert not out.exists()


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--steps", "0"),
        ("--steps", "1.5"),
        ("--fwd-steps", "-1"),
        ("--fwd-steps", "True"),
        ("--fd-rel", "0"),
        ("--fd-rel", "1e-2,"),
        ("--fd", "not_a_param"),
        ("--fd-rel", "nan"),
    ],
)
def test_launch_rejects_invalid_before_output_or_popen(
    extra_args: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shard.subprocess, "Popen", _sentinel)
    out = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        shard.launch_sharded(_cfg_dict(), 2, str(out), threads=1, extra_args=extra_args)
    assert not out.exists()


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--steps", "1"),
        ("--steps=2", "--fwd-steps=0"),
        ("--fd", "r_over_l", "--fd-rel", "1e-2,1e-3"),
        ("--fd", "", "--fd-rel", " 1e-2 "),
    ],
)
def test_launcher_accepts_legal_runtime_overrides(extra_args: tuple[str, ...]) -> None:
    shard._validate_launcher_extra_args(extra_args)


def test_duplicate_fd_params_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        shard._validate_fd_params(("r_over_l", "r_over_l"))


def test_fd_rel_parser_accepts_finite_positive_whitespace_list() -> None:
    assert shard._validate_fd_rel(" 1e-2 , 1e-3 ") == (1e-2, 1e-3)


@pytest.mark.parametrize("value", [True, False, None, 1 + 2j])
def test_fd_rel_rejects_non_real_types(value: object) -> None:
    with pytest.raises(ValueError, match="fd_rel"):
        shard._validate_fd_rel(value)


def test_before_evidence_records_startup_bypass() -> None:
    payload = json.loads((REPO_ROOT / "docs/theme-adapp-1230-1806-45/before.json").read_text())
    assert payload["summary"]["invalid_cases"] == 18
    assert payload["summary"]["guarded_startup_sentinels"] == 18
    assert payload["summary"]["guarded_pre_startup_value_errors"] == 0
    assert payload["summary"]["unguarded_returned"] == 5


def test_after_evidence_records_prestartup_rejections() -> None:
    payload = json.loads((REPO_ROOT / "docs/theme-adapp-1230-1806-45/after.json").read_text())
    assert payload["summary"]["invalid_cases"] == 18
    assert payload["summary"]["guarded_pre_startup_value_errors"] == 18
    assert payload["summary"]["guarded_startup_sentinels"] == 0
    assert payload["summary"]["unguarded_returned"] == 0


def test_legal_controls_are_bitwise_unchanged() -> None:
    before = json.loads((REPO_ROOT / "docs/theme-adapp-1230-1806-45/before.json").read_text())
    after = json.loads((REPO_ROOT / "docs/theme-adapp-1230-1806-45/after.json").read_text())
    assert before["legal_controls"] == after["legal_controls"]
    assert all(row["all_finite"] for row in after["legal_controls"])


@pytest.mark.parametrize("case", AUDIT.LEGAL_CASES, ids=[case["name"] for case in AUDIT.LEGAL_CASES])
def test_fresh_legal_control_matches_archived_bits(case: dict) -> None:
    archived = json.loads((REPO_ROOT / "docs/theme-adapp-1230-1806-45/after.json").read_text())
    expected = next(row for row in archived["legal_controls"] if row["name"] == case["name"])
    assert AUDIT._run_legal(case) == expected


def test_invalid_requests_do_not_mutate_distributed_environment() -> None:
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "2"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    before = {name: os.environ[name] for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
    with pytest.raises(ValueError, match="steps"):
        shard.run_rank(_cfg(), 0, 2, steps=0)
    assert {name: os.environ[name] for name in before} == before

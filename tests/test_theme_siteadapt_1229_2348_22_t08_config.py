from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUBJECT_PATH = ROOT / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.py"
PROBE_PATH = ROOT / "tools" / "theme_siteadapt_1229_2348_22_t08_config_probe.py"
ARCHIVE_PATH = ROOT / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TENSORLBM_SMALL_K_THREADS",
)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SUBJECT = _load("t08_config_contract_subject", SUBJECT_PATH)
PROBE = _load("t08_config_contract_probe", PROBE_PATH)


class BenchmarkEntered(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def restore_thread_environment():
    before = {name: os.environ.get(name) for name in THREAD_ENV}
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _snapshot() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in THREAD_ENV}


@pytest.mark.parametrize(
    ("name", "kwargs"),
    PROBE._invalid_cases(),
    ids=[case[0] for case in PROBE._invalid_cases()],
)
def test_invalid_configuration_fails_before_any_side_effect(monkeypatch, name, kwargs):
    for env_name in THREAD_ENV:
        monkeypatch.setenv(env_name, "37")
    before = _snapshot()
    calls: list[tuple[str, object]] = []

    def kernel_status():
        calls.append(("kernel_status", None))
        raise AssertionError("invalid configuration reached kernel status")

    def set_num_threads(threads):
        calls.append(("set_num_threads", threads))
        raise AssertionError("invalid configuration reached torch.set_num_threads")

    monkeypatch.setattr(SUBJECT, "_kernel_status", kernel_status)
    monkeypatch.setattr(SUBJECT.torch, "set_num_threads", set_num_threads)

    with pytest.raises(ValueError):
        SUBJECT.run_benchmark(**kwargs)

    assert calls == []
    assert _snapshot() == before


@pytest.mark.parametrize(
    ("name", "kwargs"),
    PROBE._valid_cases(),
    ids=[case[0] for case in PROBE._valid_cases()],
)
def test_valid_configuration_still_enters_benchmark(monkeypatch, name, kwargs):
    for env_name in THREAD_ENV:
        monkeypatch.setenv(env_name, "37")
    calls: list[tuple[str, object]] = []

    def kernel_status():
        calls.append(("kernel_status", None))
        raise BenchmarkEntered

    def set_num_threads(threads):
        calls.append(("set_num_threads", threads))

    monkeypatch.setattr(SUBJECT, "_kernel_status", kernel_status)
    monkeypatch.setattr(SUBJECT.torch, "set_num_threads", set_num_threads)

    with pytest.raises(BenchmarkEntered):
        SUBJECT.run_benchmark(**kwargs)

    assert calls == [("set_num_threads", kwargs["threads"]), ("kernel_status", None)]
    assert _snapshot() == {name: str(kwargs["threads"]) for name in THREAD_ENV}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("threads", True, "config.threads"),
        ("threads", 1.0, "config.threads"),
        ("threads", 0, "invalid thread"),
        ("repeats", True, "config.repeats"),
        ("repeats", 2, "invalid thread"),
        ("warmup", False, "config.warmup"),
        ("warmup", -1, "invalid thread"),
        ("seed", True, "config.seed"),
        ("seed", 1.0, "config.seed"),
        ("max_duration_s", True, "max_duration_s"),
        ("max_duration_s", float("nan"), "max_duration_s"),
        ("max_duration_s", float("inf"), "max_duration_s"),
        ("max_duration_s", 0, "max_duration_s"),
    ],
)
def test_report_validator_reuses_fail_fast_configuration_contract(field, value, message):
    report = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    report["config"][field] = value
    with pytest.raises(ValueError, match=message):
        SUBJECT.validate_report(report)


@pytest.mark.parametrize(
    "git_sha",
    ["", "a" * 39, "A" * 40, "g" * 40, 123, True],
)
def test_report_validator_rejects_invalid_git_sha(git_sha):
    report = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    report["git_sha"] = git_sha
    with pytest.raises(ValueError, match="git_sha"):
        SUBJECT.validate_report(report)


def test_report_validator_accepts_archived_valid_configuration():
    report = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    SUBJECT.validate_report(report)


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--threads", "0"], "invalid thread"),
        (["--threads", "1.0"], "invalid int value"),
        (["--repeats", "2"], "at least three repeats"),
        (["--warmup", "-1"], "invalid thread"),
        (["--seed", "not-an-int"], "invalid int value"),
        (["--max-duration", "nan"], "max_duration_s"),
        (["--max-duration", "inf"], "max_duration_s"),
        (["--git-sha", ""], "git_sha"),
        (["--git-sha", "A" * 40], "git_sha"),
    ],
)
def test_cli_rejects_invalid_configuration_without_writing_output(tmp_path, extra_args, message):
    output = tmp_path / "must-not-exist.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(SUBJECT_PATH),
            "--out",
            str(output),
            *extra_args,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    assert message in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not output.exists()


def test_probe_evidence_is_internally_consistent():
    before = json.loads(
        (ROOT / "docs" / "theme_siteadapt_1229_2348_22_t08_config" / "before.json").read_text(
            encoding="utf-8"
        )
    )
    after = json.loads(
        (ROOT / "docs" / "theme_siteadapt_1229_2348_22_t08_config" / "after.json").read_text(
            encoding="utf-8"
        )
    )
    assert before["summary"] == {
        "invalid_failed": 28,
        "invalid_passed": 10,
        "invalid_total": 38,
        "overall_pass": False,
        "valid_failed": 0,
        "valid_passed": 6,
        "valid_total": 6,
    }
    assert after["summary"] == {
        "invalid_failed": 0,
        "invalid_passed": 38,
        "invalid_total": 38,
        "overall_pass": True,
        "valid_failed": 0,
        "valid_passed": 6,
        "valid_total": 6,
    }
    assert all(row["passed"] for row in after["invalid_cases"])
    assert all(row["passed"] for row in after["valid_cases"])

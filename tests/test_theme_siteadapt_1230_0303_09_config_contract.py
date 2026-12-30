"""Regression tests for the SUBOFF fast-path configuration contract.

The CPU and distributed SUBOFF fast paths must reject invalid physical scalars, step
counts, placement enums and type errors at construction time (``ValueError``), and the
drivers must repeat the check before allocating shared memory, so a config mutated after
construction cannot reach the solver either.  Valid configurations keep their exact
derived numbers and the tiny L=4 solver run keeps its drag history.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-0303-09_config_contract_check.py"
SPEC = importlib.util.spec_from_file_location("config_contract_probe", TOOL_PATH)
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

from tensorlbm import suboff_fast_cpu as cpu  # noqa: E402
from tensorlbm import suboff_fast_dist as dist  # noqa: E402

BASES = {
    "cpu": dict(L=4.0, steps=1, P=1, threads=1, pin="none", init="uniform", log_every=1),
    "dist": dict(L=4.0, steps=1, n_nodes=1, p_local=1, node=0, threads=1, pin="none",
                 init="uniform", nstrip=2, log_every=1),
}
CLASSES = {"cpu": cpu.SuboffFastConfig, "dist": dist.SuboffFastDistConfig}

CPU_SMOKE_PINNED = {
    "uniform": float.fromhex("0x1.0aab8c0000000p+0"),
    "rest": float.fromhex("0x1.db84040000000p-1"),
}


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


@pytest.mark.parametrize(
    "arm,name,overrides",
    [(arm, name, overrides) for arm, name, overrides, _ in probe.INVALID_CASES],
    ids=[f"{arm}-{name}" for arm, name, _, _ in probe.INVALID_CASES],
)
def test_invalid_configs_rejected_with_value_error(arm: str, name: str, overrides: dict) -> None:
    kwargs = dict(BASES[arm])
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        CLASSES[arm](**kwargs)


def test_invalid_matrix_is_large_and_has_no_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(probe.INVALID_CASES) >= 30

    def forbidden(*args, **kwargs):
        raise AssertionError("resource allocation during rejected config construction")

    monkeypatch.setattr(cpu.shared_memory, "SharedMemory", forbidden)
    monkeypatch.setattr(cpu.multiprocessing, "get_context", forbidden)
    rows = probe._probe_invalid()
    assert len(rows) == len(probe.INVALID_CASES)
    bad = [row for row in rows if not (row["outcome"] == "raised" and row["value_error"])]
    assert bad == []


@pytest.mark.parametrize("field,value", probe.MUTATIONS, ids=lambda v: repr(v))
def test_mutated_cpu_config_rejected_before_shared_memory(
    field: str, value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cpu.SuboffFastConfig(**BASES["cpu"])
    setattr(cfg, field, value)

    def forbidden(*args, **kwargs):
        raise AssertionError("side effect before config validation")

    monkeypatch.setattr(cpu.shared_memory, "SharedMemory", forbidden)
    monkeypatch.setattr(cpu.multiprocessing, "get_context", forbidden)
    with pytest.raises(ValueError):
        cpu.run_suboff_fast(cfg)


@pytest.mark.parametrize(
    "field,value",
    [("L", -20.0), ("eps", -0.5), ("steps", -1), ("init", "typo"), ("n_nodes", 0),
     ("mode", "full"), ("max_wall", float("nan")), ("max_wall", True)],
    ids=lambda v: repr(v),
)
def test_mutated_dist_config_rejected_before_shared_memory(
    field: str, value: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch.distributed as torch_dist

    cfg = dist.SuboffFastDistConfig(**BASES["dist"])
    setattr(cfg, field, value)

    def forbidden(*args, **kwargs):
        raise AssertionError("side effect before config validation")

    monkeypatch.setattr(dist.shared_memory, "SharedMemory", forbidden)
    monkeypatch.setattr(dist.multiprocessing, "get_context", forbidden)
    monkeypatch.setattr(torch_dist, "init_process_group", forbidden)
    with pytest.raises(ValueError):
        dist.run_suboff_fast_dist(cfg, out_dir=str(tmp_path))


def test_valid_config_fingerprints_are_pinned() -> None:
    expected_cpu = [
        ("0x1.005e5f30e7ff6p-1", [8, 8, 24], 1),
        ("0x1.01d7dbf487fccp-1", [42, 42, 120], 2),
        ("0x1.058793dd97f63p-1", [126, 126, 360], 8),
        ("0x1.01d7dbf487fccp-1", [42, 42, 120], 1),
    ]
    for kwargs, (tau_hex, shape, P) in zip(probe.VALID_CPU, expected_cpu):
        cfg = cpu.SuboffFastConfig(**kwargs)
        fp = probe._fingerprint(cfg)
        assert fp["tau_hex"] == tau_hex
        assert fp["shape"] == shape
        assert fp["P"] == P

    expected_dist = [
        ("0x1.01d7dbf487fccp-1", [42, 42, 120], 2),
        ("0x1.01d7dbf487fccp-1", [42, 42, 120], 4),
        ("0x1.01d7dbf487fccp-1", [42, 42, 120], 2),
    ]
    for kwargs, (tau_hex, shape, P) in zip(probe.VALID_DIST, expected_dist):
        cfg = dist.SuboffFastDistConfig(**kwargs)
        fp = probe._fingerprint(cfg)
        assert fp["tau_hex"] == tau_hex
        assert fp["shape"] == shape
        assert fp["P"] == P


def test_valid_fingerprints_match_recorded_before_baseline() -> None:
    before = json.loads((ROOT / "docs" / "theme-siteadapt-1230-0303-09-before.json").read_text())
    after = json.loads((ROOT / "docs" / "theme-siteadapt-1230-0303-09-after.json").read_text())
    valid = probe._probe_valid()
    for arm in ("cpu", "dist"):
        assert len(valid[arm]) == len(before["valid"][arm]) == len(after["valid"][arm])
        for row_now, row_before, row_after in zip(valid[arm], before["valid"][arm],
                                                  after["valid"][arm]):
            fp = json.loads(json.dumps(row_now["fingerprint"], sort_keys=True))
            assert fp == row_before["fingerprint"]
            assert fp == row_after["fingerprint"]


@pytest.mark.parametrize(
    "args,message",
    [
        (["--L", "4", "--P", "1", "--steps", "-1"], "steps must be an integer >= 0"),
        (["--L", "4", "--P", "1", "--eps", "-0.5"], "eps must be a finite positive real scalar"),
        (["--L", "4", "--P", "1", "--re", "0"], "re must be a finite positive real scalar"),
        (["--L", "4", "--P", "1", "--init", "typo"], "invalid choice"),
        (["--L", "4", "--P", "1", "--max-wall", "nan"],
         "max_wall must be a finite non-negative real scalar"),
    ],
)
def test_cli_rejects_invalid_configuration_before_spawning(args: list[str], message: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tensorlbm.suboff_fast_cpu", *args],
        cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode != 0
    assert "SDONE" not in proc.stdout
    assert message in proc.stderr


@pytest.mark.parametrize("init", ["uniform", "rest"])
def test_tiny_solver_numerics_unchanged(init: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tensorlbm.suboff_fast_cpu", "--L", "4", "--P", "1",
         "--steps", "2", "--threads", "1", "--pin", "none", "--init", init,
         "--log-every", "1", "--tag", f"contract_{init}"],
        cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert proc.stdout.rstrip().endswith("SDONE")
    sres = [json.loads(line[5:]) for line in proc.stdout.splitlines() if line.startswith("SRES ")]
    assert len(sres) == 1
    rec = sres[0]
    assert "error" not in rec
    assert rec["finite"] is True
    pinned = CPU_SMOKE_PINNED[init]
    assert abs(float(rec["fx_last"]) - pinned) / abs(pinned) <= 1e-6

"""Fail-closed regression tests for the distributed AD launchers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import launch_sharded, main, run_rank, spawn_sharded

L = 12.0
STEPS = 2
THREADS = 1


def _cfg_dict(**overrides) -> dict:
    values = {
        "L": L,
        "n_steps": STEPS,
        "device": "cpu",
        "dtype": "float64",
        "solver": "gemm",
        "form": "split",
        "backward_precision": "float64",
        "checkpoint": False,
        "mults": {},
    }
    values.update(overrides)
    return values


def _stale(rank: int, world_size: int) -> dict:
    return {
        "rank": rank,
        "world_size": world_size,
        "loss": 999.0,
        "grads": {},
        "stale": True,
    }


def _write_stale(out_dir: Path, ranks: int, world_size: int = 2) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank in range(ranks):
        (out_dir / f"rank{rank}.json").write_text(
            json.dumps(_stale(rank, world_size)), encoding="utf-8"
        )


def _rel(actual: float | None, expected: float | None) -> float:
    if actual is None or expected is None:
        return 0.0 if actual is None and expected is None else float("inf")
    if actual == expected:
        return 0.0
    return abs(actual - expected) / max(abs(expected), 1e-300)


def _single_process_reference() -> dict:
    torch.set_num_threads(THREADS)
    cfg = SuboffAdConfig(**_cfg_dict())
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for name in DIFF_PARAM_NAMES:
        grad = getattr(geom.params, name).grad
        grads[name] = None if grad is None else float(grad)
    return {"loss": float(loss), "grads": grads}


def test_launch_rejects_single_stale_file_after_nonzero_exit(tmp_path: Path) -> None:
    out = tmp_path / "single-stale"
    _write_stale(out, ranks=1)
    keep = out / "keep.txt"
    keep.write_text("unrelated", encoding="utf-8")

    with pytest.raises(RuntimeError, match="return codes"):
        launch_sharded(
            _cfg_dict(dtype="not-a-dtype"),
            2,
            str(out),
            threads=THREADS,
            timeout_s=30,
        )

    assert not (out / "rank0.json").exists()
    assert keep.read_text(encoding="utf-8") == "unrelated"


def test_launch_rejects_complete_looking_stale_files_after_nonzero_exit(tmp_path: Path) -> None:
    out = tmp_path / "complete-stale"
    _write_stale(out, ranks=2)

    with pytest.raises(RuntimeError, match="return codes"):
        launch_sharded(
            _cfg_dict(dtype="not-a-dtype"),
            2,
            str(out),
            threads=THREADS,
            timeout_s=30,
        )

    assert not (out / "rank0.json").exists()
    assert not (out / "rank1.json").exists()


def test_launch_rejects_timeout_with_stale_file(tmp_path: Path) -> None:
    out = tmp_path / "timeout-stale"
    _write_stale(out, ranks=1)

    with pytest.raises(RuntimeError, match="timeout"):
        launch_sharded(
            _cfg_dict(L=120.0, n_steps=1),
            2,
            str(out),
            threads=THREADS,
            timeout_s=0.01,
        )

    assert not (out / "rank0.json").exists()


def test_launch_rejects_zero_world_size_without_reading_stale_file(tmp_path: Path) -> None:
    out = tmp_path / "zero-world"
    _write_stale(out, ranks=1, world_size=0)

    with pytest.raises(ValueError, match="world_size"):
        launch_sharded(_cfg_dict(), 0, str(out), threads=THREADS)

    assert json.loads((out / "rank0.json").read_text(encoding="utf-8"))["stale"] is True


def test_spawn_rejects_zero_world_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="world_size"):
        spawn_sharded(_cfg_dict(), 0, str(tmp_path / "spawn-zero"), threads=THREADS)


@pytest.mark.parametrize("rank,world_size", [(-1, 2), (2, 2)])
def test_run_rank_rejects_invalid_rank_before_process_group(
    rank: int, world_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)
    cfg = SuboffAdConfig(**_cfg_dict(n_steps=1))
    with pytest.raises(ValueError, match="rank"):
        run_rank(cfg, rank, world_size, threads=THREADS)


def test_spawn_replaces_stale_output_and_preserves_unrelated_files(tmp_path: Path) -> None:
    out = tmp_path / "spawn-success"
    _write_stale(out, ranks=1, world_size=1)
    keep = out / "keep.txt"
    keep.write_text("unrelated", encoding="utf-8")
    outside_world = out / "rank7.json"
    outside_world.write_text(json.dumps(_stale(7, 8)), encoding="utf-8")

    record = spawn_sharded(_cfg_dict(n_steps=1), 1, str(out), threads=THREADS)

    assert "stale" not in record
    assert record["world_size"] == 1
    assert torch.isfinite(torch.tensor(record["loss"]))
    assert keep.read_text(encoding="utf-8") == "unrelated"
    assert outside_world.exists()


def test_cli_removes_stale_summary_before_failed_launch(tmp_path: Path) -> None:
    out = tmp_path / "cli-stale-summary"
    out.mkdir()
    summary = out / "summary.json"
    summary.write_text(json.dumps({"stale": True, "loss": 999.0}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="return codes"):
        main(
            [
                "--L",
                str(L),
                "--steps",
                "1",
                "--dtype",
                "not-a-dtype",
                "--world-size",
                "2",
                "--threads",
                str(THREADS),
                "--out-dir",
                str(out),
                "--no-checkpoint",
            ]
        )

    assert not summary.exists()


def test_two_rank_fp64_gradient_matches_single_process_after_stale_cleanup(
    tmp_path: Path,
) -> None:
    out = tmp_path / "two-rank-success"
    _write_stale(out, ranks=2)

    record = launch_sharded(
        _cfg_dict(),
        2,
        str(out),
        threads=THREADS,
        timeout_s=90,
        extra_args=("--steps", str(STEPS)),
    )
    reference = _single_process_reference()

    assert record["return_codes"] == [0, 0]
    assert len(record["ranks"]) == 2
    assert all("stale" not in rank for rank in record["ranks"])
    assert _rel(float(record["loss"]), reference["loss"]) <= 1e-12
    for name in DIFF_PARAM_NAMES:
        assert _rel(record["grads"][name], reference["grads"][name]) <= 1e-12, name

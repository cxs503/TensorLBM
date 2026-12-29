"""Disk lifecycle and exact accounting tests for the differentiable LBM checkpoint path."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tensorlbm import diff3d

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def _relative(got: float, ref: float) -> float:
    return abs(got - ref) / max(abs(got), abs(ref), 1e-300)


@pytest.mark.parametrize("segment", [1, 2, 4, 8, 16, 40])
def test_gradient_and_exact_disk_accounting(tmp_path, segment):
    f0 = diff3d.abc_initial(6, amp=0.03, dtype=torch.float64)
    ref = diff3d.full_bptt_gradient(f0, 0.8, 40)
    result = diff3d.checkpointed_gradient(
        f0, 0.8, 40, segment=segment, ckpt_dir=str(tmp_path), cleanup=False
    )

    expected_count = math.ceil(40 / segment)
    names = result.extra["checkpoint_file_names"]
    sizes = [os.path.getsize(tmp_path / name) for name in names]
    plan = diff3d.checkpoint_disk_plan(6, 40, segment, dtype=torch.float64)

    assert result.checkpoints == expected_count == len(names)
    assert plan["checkpoint_count"] == expected_count
    assert result.extra["checkpoint_payload_bytes"] == plan["payload_bytes"]
    assert result.extra["checkpoint_write_bytes"] == sum(sizes)
    assert result.extra["checkpoint_read_bytes"] == sum(sizes)
    assert result.extra["checkpoint_peak_bytes"] == sum(sizes)
    assert result.extra["checkpoint_io_bytes"] == 2 * sum(sizes)
    assert result.extra["checkpoint_retained"] is True
    assert result.extra["checkpoint_cleanup_errors"] == []
    assert result.extra["checkpoint_write_seconds"] >= 0.0
    assert result.extra["checkpoint_read_seconds"] >= 0.0
    assert _relative(result.grad["tau"], ref.grad["tau"]) <= 1e-12


def test_cleanup_preserves_four_foreign_files(tmp_path):
    foreign = {
        "foreign.txt": b"keep-text",
        "ck_0000000.pt": b"keep-legacy-name",
        "ck_0000000_keep.pt": b"keep-prefix",
        "notes.md": b"keep-notes",
    }
    for name, payload in foreign.items():
        (tmp_path / name).write_bytes(payload)

    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)
    result = diff3d.checkpointed_gradient(
        f0, 0.8, 3, segment=2, ckpt_dir=str(tmp_path), cleanup=True
    )

    assert set(os.listdir(tmp_path)) == set(foreign)
    for name, payload in foreign.items():
        assert (tmp_path / name).read_bytes() == payload
    assert result.extra["checkpoint_retained"] is False
    assert result.extra["checkpoint_cleanup_errors"] == []


def test_retained_files_do_not_clobber_foreign_prefix(tmp_path):
    foreign = tmp_path / "ck_0000000.pt"
    foreign.write_bytes(b"foreign")
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)

    result = diff3d.checkpointed_gradient(
        f0, 0.8, 4, segment=2, ckpt_dir=str(tmp_path), cleanup=False
    )

    assert foreign.read_bytes() == b"foreign"
    assert set(result.extra["checkpoint_file_names"]).isdisjoint({foreign.name})
    assert len(list(tmp_path.iterdir())) == 1 + result.checkpoints


def test_loss_exception_cleans_only_created_files(tmp_path):
    foreign = tmp_path / "foreign.txt"
    foreign.write_bytes(b"keep")
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)

    def broken_loss(_field):
        raise RuntimeError("intentional loss failure")

    with pytest.raises(RuntimeError, match="intentional loss failure"):
        diff3d.checkpointed_gradient(
            f0, 0.8, 4, loss_fn=broken_loss, segment=2, ckpt_dir=str(tmp_path)
        )

    assert list(tmp_path.iterdir()) == [foreign]
    assert foreign.read_bytes() == b"keep"


def test_temporary_directory_removed_on_exception(tmp_path, monkeypatch):
    created = []
    real_mkdtemp = diff3d.tempfile.mkdtemp

    def tracked_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr(diff3d.tempfile, "mkdtemp", tracked_mkdtemp)
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)

    def broken_loss(_field):
        raise RuntimeError("intentional loss failure")

    with pytest.raises(RuntimeError, match="intentional loss failure"):
        diff3d.checkpointed_gradient(f0, 0.8, 4, loss_fn=broken_loss, segment=2)

    assert len(created) == 1
    assert not os.path.exists(created[0])


@pytest.mark.parametrize("segment,steps", [(0, 4), (2, 0)])
def test_invalid_limits_leave_foreign_files_untouched(tmp_path, segment, steps):
    foreign = tmp_path / "foreign.txt"
    foreign.write_bytes(b"keep")
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)

    with pytest.raises(ValueError):
        diff3d.checkpointed_gradient(
            f0, 0.8, steps, segment=segment, ckpt_dir=str(tmp_path)
        )

    assert list(tmp_path.iterdir()) == [foreign]


def test_cleanup_flag_is_strict(tmp_path):
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)
    with pytest.raises(TypeError, match="cleanup must be a bool"):
        diff3d.checkpointed_gradient(
            f0, 0.8, 2, segment=1, ckpt_dir=str(tmp_path), cleanup="yes"
        )
    assert list(tmp_path.iterdir()) == []


def test_concurrent_calls_use_disjoint_private_files(tmp_path):
    foreign = tmp_path / "foreign.txt"
    foreign.write_bytes(b"keep")
    f0 = diff3d.abc_initial(4, amp=0.02, dtype=torch.float64)

    def run():
        return diff3d.checkpointed_gradient(
            f0, 0.8, 4, segment=2, ckpt_dir=str(tmp_path), cleanup=False
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))

    first = set(results[0].extra["checkpoint_file_names"])
    second = set(results[1].extra["checkpoint_file_names"])
    assert first.isdisjoint(second)
    assert len(list(tmp_path.iterdir())) == 1 + len(first) + len(second)
    assert foreign.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0, "steps": 4, "segment": 2},
        {"n": 4, "steps": 0, "segment": 2},
        {"n": 4, "steps": 4, "segment": 0},
    ],
)
def test_disk_plan_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        diff3d.checkpoint_disk_plan(**kwargs)

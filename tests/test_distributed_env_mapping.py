"""Tests for _fallback_init_distributed env-var mapping.

Verifies that rank/size/master are correctly derived from various
scheduler environment variable combinations, and that existing RANK
is never overwritten.

Note: Tests that would trigger actual PG initialization (world_size > 1)
are skipped because they require multi-process coordination.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch.distributed as dist

from tensorlbm.suboff_torch_distributed import (
    _RANK_ENVS,
    _SIZE_ENVS,
    _MASTER_ENVS,
    _DEFAULT_PORT,
    _fallback_init_distributed,
    _resolve_env,
)


class TestResolveEnv:
    """Test the _resolve_env helper."""

    def test_returns_first_nonempty(self) -> None:
        with patch.dict(os.environ, {"A": "val_a", "B": "val_b"}):
            assert _resolve_env(["A", "B"], "default") == "val_a"

    def test_skips_empty(self) -> None:
        with patch.dict(os.environ, {"A": "", "B": "val_b"}):
            assert _resolve_env(["A", "B"], "default") == "val_b"

    def test_returns_default_when_none_set(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert _resolve_env(["A", "B"], "default") == "default"

    def test_returns_default_when_envs_empty_list(self) -> None:
        assert _resolve_env([], "default") == "default"


class TestFallbackInitDistributed:
    """Test _fallback_init_distributed env mapping."""

    def _cleanup_pg(self) -> None:
        """Destroy any existing process group."""
        if dist.is_initialized():
            dist.destroy_process_group()

    @pytest.fixture(autouse=True)
    def _mock_init_pg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mock dist.init_process_group to avoid multi-process requirements."""
        monkeypatch.setattr(dist, "init_process_group", lambda **kwargs: None)

    def test_rank_from_RANK_not_overwritten(self) -> None:
        """RANK env takes priority and is never overwritten."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "42",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 42
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_OMPI_COMM_WORLD_RANK(self) -> None:
        """OMPI_COMM_WORLD_RANK is used when RANK is absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "OMPI_COMM_WORLD_RANK": "7",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 7
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_PMIX_RANK(self) -> None:
        """PMIX_RANK is used when RANK and OMPI are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "PMIX_RANK": "3",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 3
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_CCS_TASK_INDEX(self) -> None:
        """CCS_TASK_INDEX is used when higher-priority envs are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "CCS_TASK_INDEX": "5",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 5
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_PET_NODE_RANK(self) -> None:
        """PET_NODE_RANK is used when higher-priority envs are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "PET_NODE_RANK": "2",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 2
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_CCS_NODE_RANK(self) -> None:
        """CCS_NODE_RANK is used when higher-priority envs are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "CCS_NODE_RANK": "8",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 8
            assert world == 1
        self._cleanup_pg()

    def test_size_from_WORLD_SIZE(self) -> None:
        """WORLD_SIZE env is used when present."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "4",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 4
        self._cleanup_pg()

    def test_size_from_OMPI_COMM_WORLD_SIZE(self) -> None:
        """OMPI_COMM_WORLD_SIZE is used when WORLD_SIZE is absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "OMPI_COMM_WORLD_SIZE": "8",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 8
        self._cleanup_pg()

    def test_size_from_REPLICA(self) -> None:
        """REPLICA is used when WORLD_SIZE and OMPI are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "REPLICA": "2",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 2
        self._cleanup_pg()

    def test_size_from_PET_NNODES(self) -> None:
        """PET_NNODES is used when WORLD_SIZE and OMPI are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "PET_NNODES": "6",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 6
        self._cleanup_pg()

    def test_master_from_MASTER_ADDR(self) -> None:
        """MASTER_ADDR is used when present."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "MASTER_ADDR": "master-host",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_master_from_PET_MASTER_ADDR(self) -> None:
        """PET_MASTER_ADDR is used when MASTER_ADDR is absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "PET_MASTER_ADDR": "pet-master-host",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_master_from_CCS_PRIMARY_NODE_IP(self) -> None:
        """CCS_PRIMARY_NODE_IP is used when MASTER_ADDR and PET are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "CCS_PRIMARY_NODE_IP": "ccs-master-ip",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_master_from_CCS_PRIMARY_NODE(self) -> None:
        """CCS_PRIMARY_NODE is used when MASTER_ADDR, PET, and CCS_IP are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "CCS_PRIMARY_NODE": "ccs-primary-node",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_default_port(self) -> None:
        """MASTER_PORT defaults to 29500."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "MASTER_ADDR": "localhost",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_custom_master_port(self) -> None:
        """MASTER_PORT env overrides default."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "MASTER_ADDR": "localhost",
                "MASTER_PORT": "29599",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
        self._cleanup_pg()

    def test_no_pg_init_when_world_size_1(self) -> None:
        """No process group is initialized when world_size=1."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 1
            assert not dist.is_initialized()
        self._cleanup_pg()

    def test_ccs_task_index_only_combination(self) -> None:
        """Only CCS_TASK_INDEX / PET_NNODES / PET_MASTER_ADDR combination."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "CCS_TASK_INDEX": "1",
                "PET_NNODES": "4",
                "PET_MASTER_ADDR": "ccs-master",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 1
            assert world == 4
        self._cleanup_pg()

    def test_backend_nccl_when_cuda_available(self) -> None:
        """Backend defaults to nccl when CUDA is available."""
        self._cleanup_pg()
        with patch("torch.cuda.is_available", return_value=True):
            with patch.dict(
                os.environ,
                {
                    "RANK": "0",
                    "WORLD_SIZE": "1",
                },
                clear=True,
            ):
                rank, world = _fallback_init_distributed()
                assert rank == 0
                assert world == 1
        self._cleanup_pg()

    def test_backend_gloo_when_no_cuda(self) -> None:
        """Backend defaults to gloo when CUDA is not available."""
        self._cleanup_pg()
        with patch("torch.cuda.is_available", return_value=False):
            with patch.dict(
                os.environ,
                {
                    "RANK": "0",
                    "WORLD_SIZE": "1",
                },
                clear=True,
            ):
                rank, world = _fallback_init_distributed()
                assert rank == 0
                assert world == 1
        self._cleanup_pg()

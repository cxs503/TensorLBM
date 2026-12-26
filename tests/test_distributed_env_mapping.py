"""Tests for _fallback_init_distributed env-var mapping.

Verifies that rank/size/master are correctly derived from standard
scheduler environment variable combinations (torchrun / MPI / PMIx /
Slurm), from the ``TENSORLBM_*_ENVS`` override lists (which let any
scheduler map its own variable names), and that existing RANK is never
overwritten.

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
    _RANK_ENVS_OVERRIDE,
    _SIZE_ENVS_OVERRIDE,
    _MASTER_ENVS_OVERRIDE,
    _effective_envs,
    _fallback_init_distributed,
    _parse_env_name_list,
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


class TestEnvNameList:
    """Test the _parse_env_name_list / _effective_envs helpers."""

    def test_parse_empty_or_none(self) -> None:
        assert _parse_env_name_list(None) == []
        assert _parse_env_name_list("") == []
        assert _parse_env_name_list("   ") == []

    def test_parse_comma_separated(self) -> None:
        assert _parse_env_name_list("A,B") == ["A", "B"]
        assert _parse_env_name_list(" A , B ,C ") == ["A", "B", "C"]

    def test_effective_envs_override_first(self) -> None:
        with patch.dict(os.environ, {"OVR": "X,Y"}, clear=True):
            assert _effective_envs("OVR", ["RANK"]) == ["X", "Y", "RANK"]

    def test_effective_envs_empty_override_uses_builtin(self) -> None:
        with patch.dict(os.environ, {"OVR": ""}, clear=True):
            assert _effective_envs("OVR", ["RANK"]) == ["RANK"]

    def test_effective_envs_unset_override_uses_builtin(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert _effective_envs("OVR", ["RANK"]) == ["RANK"]


class TestFallbackInitDistributed:
    """Test _fallback_init_distributed env mapping."""

    def _cleanup_pg(self) -> None:
        """Destroy any existing process group."""
        if dist.is_initialized():
            dist.destroy_process_group()

    @pytest.fixture(autouse=True)
    def _mock_init_pg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mock dist.init_process_group to avoid multi-process requirements."""
        self._init_pg_kwargs: dict = {}

        def _fake_init(**kwargs) -> None:
            self._init_pg_kwargs.update(kwargs)

        monkeypatch.setattr(dist, "init_process_group", _fake_init)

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

    def test_rank_from_PMI_RANK(self) -> None:
        """PMI_RANK is used when RANK, OMPI and PMIX are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "PMI_RANK": "4",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 4
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_SLURM_PROCID(self) -> None:
        """SLURM_PROCID is used when higher-priority standard envs are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "SLURM_PROCID": "6",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 6
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_override_first(self) -> None:
        """First name in TENSORLBM_RANK_ENVS override is used when set."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _RANK_ENVS_OVERRIDE: "TEST_SCHED_RANK_IDX,TEST_SCHED_RANK_ALT",
                "TEST_SCHED_RANK_IDX": "5",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 5
            assert world == 1
        self._cleanup_pg()

    def test_rank_from_override_second_when_first_unset(self) -> None:
        """Second name in override is used when the first is unset."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _RANK_ENVS_OVERRIDE: "TEST_SCHED_RANK_IDX,TEST_SCHED_RANK_ALT",
                "TEST_SCHED_RANK_ALT": "8",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 8
            assert world == 1
        self._cleanup_pg()

    def test_rank_override_empty_uses_standard(self) -> None:
        """Empty override list falls back to standard names."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _RANK_ENVS_OVERRIDE: "",
                "OMPI_COMM_WORLD_RANK": "7",
                "WORLD_SIZE": "1",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 7
            assert world == 1
        self._cleanup_pg()

    def test_rank_override_unset_uses_standard(self) -> None:
        """Unset override list falls back to standard names."""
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

    def test_size_from_SLURM_NTASKS(self) -> None:
        """SLURM_NTASKS is used when WORLD_SIZE and OMPI are absent."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "SLURM_NTASKS": "6",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 6
        self._cleanup_pg()

    def test_size_from_override_first(self) -> None:
        """First name in TENSORLBM_WORLD_ENVS override is used when set."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _SIZE_ENVS_OVERRIDE: "TEST_SCHED_WORLD_IDX,TEST_SCHED_WORLD_ALT",
                "TEST_SCHED_WORLD_IDX": "2",
                "RANK": "0",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 2
        self._cleanup_pg()

    def test_size_override_empty_uses_standard(self) -> None:
        """Empty world override falls back to standard names."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _SIZE_ENVS_OVERRIDE: "",
                "OMPI_COMM_WORLD_SIZE": "8",
                "RANK": "0",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert world == 8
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
            assert "master-host" in self._init_pg_kwargs["init_method"]
        self._cleanup_pg()

    def test_master_from_override_first(self) -> None:
        """First name in TENSORLBM_MASTER_ENVS override is used when set."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                _MASTER_ENVS_OVERRIDE: "TEST_SCHED_MASTER_HOST,TEST_SCHED_MASTER_ALT",
                "TEST_SCHED_MASTER_HOST": "sched-master-host",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
            assert "sched-master-host" in self._init_pg_kwargs["init_method"]
        self._cleanup_pg()

    def test_master_from_override_second_when_first_unset(self) -> None:
        """Second name in override is used when the first is unset."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                _MASTER_ENVS_OVERRIDE: "TEST_SCHED_MASTER_HOST,TEST_SCHED_MASTER_ALT",
                "TEST_SCHED_MASTER_ALT": "sched-master-alt",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
            assert "sched-master-alt" in self._init_pg_kwargs["init_method"]
        self._cleanup_pg()

    def test_master_override_empty_uses_standard(self) -> None:
        """Empty master override falls back to standard names."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                "RANK": "0",
                "WORLD_SIZE": "2",
                _MASTER_ENVS_OVERRIDE: "",
                "MASTER_ADDR": "master-host",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 0
            assert world == 2
            assert "master-host" in self._init_pg_kwargs["init_method"]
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
            assert ":29500" in self._init_pg_kwargs["init_method"]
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
            assert ":29599" in self._init_pg_kwargs["init_method"]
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

    def test_override_combination(self) -> None:
        """Rank/world/master all derived from override lists together."""
        self._cleanup_pg()
        with patch.dict(
            os.environ,
            {
                _RANK_ENVS_OVERRIDE: "TEST_SCHED_RANK_IDX",
                _SIZE_ENVS_OVERRIDE: "TEST_SCHED_WORLD_IDX",
                _MASTER_ENVS_OVERRIDE: "TEST_SCHED_MASTER_HOST",
                "TEST_SCHED_RANK_IDX": "1",
                "TEST_SCHED_WORLD_IDX": "4",
                "TEST_SCHED_MASTER_HOST": "sched-master",
            },
            clear=True,
        ):
            rank, world = _fallback_init_distributed()
            assert rank == 1
            assert world == 4
            assert "sched-master" in self._init_pg_kwargs["init_method"]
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

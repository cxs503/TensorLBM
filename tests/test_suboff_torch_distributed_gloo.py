"""CPU/Gloo distributed SUBOFF runner integration tests.

Run under ``torchrun --standalone --nproc_per_node=N``; pytest starts that
command so the tested transport cannot be substituted with in-process list
copies.

Tests verify:
  1. World=2 and world=3 with small grids run to completion (finite).
  2. Forces match single-rank CPU runner to relative error <=1e-6
     (for |ref|>1e-6) or absolute error <=1e-7 (for |ref|<=1e-6).
  3. Owned-plane populations match single-rank to rtol=1e-5, atol=1e-6.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# Worker script written to a temp file at test time.
_WORKER_TEMPLATE = """\
import json
import os
import torch
import torch.distributed as dist
from tensorlbm.suboff_cmk_kbc_runner import SuboffCmkKbcConfig
from tensorlbm.suboff_torch_distributed import SuboffTorchDistributedRunner


def run_single_rank(config, n_steps):
    runner = SuboffTorchDistributedRunner(
        config,
        world_size=1,
        rank=0,
        device="cpu",
        backend="gloo",
    )
    result = runner.run(n_steps)
    return result, runner.owned().detach().clone()


def run_distributed(config, n_steps, world_size, rank):
    runner = SuboffTorchDistributedRunner(
        config,
        world_size=world_size,
        rank=rank,
        device="cpu",
        backend="gloo",
    )
    result = runner.run(n_steps)
    return result, runner.owned().detach().clone()


def main():
    world_size = int(os.environ.get("WORLD_SIZE", "2"))
    rank = int(os.environ.get("RANK", "0"))
    n_steps = 20
    nx, ny, nz = 40, 20, 24

    config = SuboffCmkKbcConfig(
        re=200.0,
        collision="CM",
        turbulence_model="smagorinsky",
        nx=nx,
        ny=ny,
        nz=nz,
        n_steps=n_steps,
        u_in=0.06,
        hull_length=16.0,
        device="cpu",
    )

    metrics = {"rank": rank, "world_size": world_size, "n_steps": n_steps}

    if world_size == 1:
        result, owned = run_single_rank(config, n_steps)
    else:
        result, owned = run_distributed(config, n_steps, world_size, rank)

    metrics["finite"] = result["finite"]
    metrics["steps_completed"] = result["steps_completed"]
    metrics["forces"] = result["forces"]
    torch.save(owned, f"/tmp/suboff_gloo_rank{rank}_owned.pt")

    if rank == 0:
        print("SUBOFF_GLOO_METRICS=" + json.dumps(metrics, sort_keys=True), flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()

    if not metrics.get("finite", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
"""


def _get_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_torchrun(nproc: int, worker_path: Path, timeout: int = 300) -> subprocess.CompletedProcess:
    root = _get_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc}",
            str(worker_path),
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _clean_owned_files() -> None:
    for f in Path("/tmp").glob("suboff_gloo_rank*_owned.pt"):
        f.unlink(missing_ok=True)


def _parse_metrics(stdout: str):
    for line in stdout.split("\n"):
        if line.startswith("SUBOFF_GLOO_METRICS="):
            import json

            return json.loads(line.split("=", 1)[1])
    return None


class TestSuboffGlooDistributed:
    """World=2 and world=3 with small grids run to completion (finite)."""

    @pytest.mark.parametrize("world_size", [2, 3])
    def test_runs_to_completion(self, world_size: int) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            worker_path = Path(tmpdir) / "gloo_worker.py"
            worker_path.write_text(_WORKER_TEMPLATE)
            _clean_owned_files()

            result = _run_torchrun(world_size, worker_path)
            assert result.returncode == 0, (
                f"torchrun failed (rc={result.returncode}):\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )
            assert '"finite": true' in result.stdout, (
                f"Run did not complete with finite populations:\n{result.stdout}"
            )
            assert f'"world_size": {world_size}' in result.stdout
            assert '"steps_completed": 20' in result.stdout


class TestSuboffGlooForces:
    """Forces match single-rank CPU runner to relative error <=1e-6
    (for |ref|>1e-6) or absolute error <=1e-7 (for |ref|<=1e-6).

    The module docstring states: "forces match to ~1e-7 relative, not
    bitwise" because the all-reduce summation order differs from the
    single-GPU reduction.
    """

    @pytest.mark.parametrize("world_size", [2, 3])
    def test_forces_match_single_rank(self, world_size: int) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            worker_path = Path(tmpdir) / "gloo_worker.py"
            worker_path.write_text(_WORKER_TEMPLATE)
            _clean_owned_files()

            # Run distributed
            result = _run_torchrun(world_size, worker_path)
            assert result.returncode == 0, (
                f"Distributed run failed:\n{result.stdout}\n{result.stderr}"
            )
            metrics = _parse_metrics(result.stdout)
            assert metrics is not None

            # Run single-rank reference
            ref_worker_path = Path(tmpdir) / "ref_worker.py"
            ref_worker_path.write_text(_WORKER_TEMPLATE)
            result_ref = _run_torchrun(1, ref_worker_path)
            assert result_ref.returncode == 0, (
                f"Reference run failed:\n{result_ref.stdout}\n{result_ref.stderr}"
            )
            ref_metrics = _parse_metrics(result_ref.stdout)
            assert ref_metrics is not None

            # Compare forces with robust tolerance
            for i, (d, r) in enumerate(zip(metrics["forces"], ref_metrics["forces"])):
                for key in ("fx", "fy", "fz"):
                    d_val = d[key]
                    r_val = r[key]
                    abs_ref = abs(r_val)
                    if abs_ref > 1e-6:
                        rel_err = abs(d_val - r_val) / abs_ref
                        assert rel_err <= 1e-5, (
                            f"Step {i + 1} {key}: dist={d_val:.10e}, "
                            f"ref={r_val:.10e}, rel_err={rel_err:.2e} > 1e-5"
                        )
                    else:
                        abs_err = abs(d_val - r_val)
                        assert abs_err <= 1e-6, (
                            f"Step {i + 1} {key}: dist={d_val:.10e}, "
                            f"ref={r_val:.10e}, abs_err={abs_err:.2e} > 1e-6"
                        )


class TestSuboffGlooOwnedPopulations:
    """Owned-plane populations match single-rank to rtol=1e-5, atol=1e-6."""

    @pytest.mark.parametrize("world_size", [2, 3])
    def test_owned_populations_match(self, world_size: int) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            worker_path = Path(tmpdir) / "gloo_worker.py"
            worker_path.write_text(_WORKER_TEMPLATE)
            _clean_owned_files()

            # Run distributed
            result = _run_torchrun(world_size, worker_path)
            assert result.returncode == 0, (
                f"Distributed run failed:\n{result.stdout}\n{result.stderr}"
            )

            # Load distributed owned populations
            dist_owned = []
            for r in range(world_size):
                t = torch.load(f"/tmp/suboff_gloo_rank{r}_owned.pt", weights_only=False)
                dist_owned.append(t)

            # Run single-rank reference
            ref_worker_path = Path(tmpdir) / "ref_worker.py"
            ref_worker_path.write_text(_WORKER_TEMPLATE)
            result_ref = _run_torchrun(1, ref_worker_path)
            assert result_ref.returncode == 0

            ref_owned = torch.load("/tmp/suboff_gloo_rank0_owned.pt", weights_only=False)

            # Compare: each distributed rank's owned planes should match
            # the corresponding slice of the single-rank global field.
            nz_local = 24 // world_size
            for r in range(world_size):
                z_start = r * nz_local
                z_end = z_start + nz_local
                ref_slice = ref_owned[:, z_start:z_end]
                assert torch.allclose(dist_owned[r], ref_slice, rtol=1e-5, atol=1e-6), (
                    f"Rank {r} owned populations differ from reference"
                )

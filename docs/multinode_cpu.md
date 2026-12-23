# SUBOFF Distributed Runner — CPU/Gloo Multi-Node Guide

## Overview

`SuboffTorchDistributedRunner` in `tensorlbm.suboff_torch_distributed` now
supports both **CUDA/NCCL** and **CPU/Gloo** backends for multi-node SUBOFF
simulations.  The z-slab decomposition along the z-axis is identical; only
the communication backend and device placement differ.

## Backend Selection

| `backend` arg | Device | Communication |
|---|---|---|
| `"auto"` (default) | CUDA if available, else CPU | NCCL if CUDA, else gloo |
| `"nccl"` | `cuda:LOCAL_RANK` | NCCL (`batch_isend_irecv`) |
| `"gloo"` | `"cpu"` | gloo (individual `isend`/`irecv`) |

On CPU (`backend="gloo"`), `stream_impl` is forced to `"roll"` to avoid
large int64 broadcast index tensors that would waste host memory.

## Launch Methods

### Method 1: `torchrun` (recommended for development)

```bash
# 2 ranks on one node
torchrun --standalone --nproc_per_node=2 \
    -m tensorlbm.suboff_torch_distributed \
    --nx 96 --ny 48 --nz 48 --steps 200 --backend gloo

# 4 ranks across 2 nodes (MASTER_ADDR must be reachable)
torchrun --nnodes=2 --nproc_per_node=2 \
    --master-addr node0 --master-port 29500 \
    -m tensorlbm.suboff_torch_distributed \
    --nx 96 --ny 48 --nz 48 --steps 200 --backend gloo
```

### Method 2: Scheduler Direct Launch (production)

For Donau/Slurm/OpenMPI schedulers that launch one process per node:

```bash
# Slurm with srun (2 nodes, 2 tasks per node)
srun -N 2 -n 4 --ntasks-per-node=2 \
    python -m tensorlbm.suboff_torch_distributed \
    --nx 96 --ny 48 --nz 48 --steps 200 --backend gloo

# Donau with drun (2 nodes, 2 tasks per node)
drun -N 2 -nn 2 \
    python -m tensorlbm.suboff_torch_distributed \
    --nx 96 --ny 48 --nz 48 --steps 200 --backend gloo
```

### Environment Variable Mapping

When launched without `torchrun`, the runner maps scheduler env vars to
PyTorch distributed env vars in this priority order:

| PyTorch env | Scheduler fallback (in order) |
|---|---|
| `RANK` | `OMPI_COMM_WORLD_RANK` → `PMIX_RANK` → `CCS_TASK_INDEX` → `PET_NODE_RANK` → `CCS_NODE_RANK` |
| `WORLD_SIZE` | `OMPI_COMM_WORLD_SIZE` → `PMIX_SIZE` → `REPLICA` → `PET_NNODES` |
| `MASTER_ADDR` | `PET_MASTER_ADDR` → `CCS_PRIMARY_NODE_IP` → `CCS_PRIMARY_NODE` |
| `MASTER_PORT` | (defaults to `29500`) |

**Important:** `MASTER_PORT` must be the same on all ranks.  The caller
must ensure this (e.g., via a shared config file or scheduler variable).

## Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--nx` | 320 | Grid size in x |
| `--ny` | 160 | Grid size in y |
| `--nz` | 160 | Grid size in z (must be divisible by world_size) |
| `--steps` | 1000 | Number of LBM steps |
| `--backend` | auto | `"auto"`, `"nccl"`, or `"gloo"` |
| `--collision` | CM | `"CM"` or `"CUMULANT"` |
| `--turbulence` | smagorinsky | `"smagorinsky"`, `"wale"`, or `"vreman"` |
| `--re` | 2000000.0 | Reynolds number |
| `--u-in` | 0.06 | Inlet velocity |
| `--hull-length` | 192.0 | Hull length in grid units |
| `--mass-every` | 10 | Mass correction period |
| `--force-every` | 1 | Force output period |

## Output

Rank 0 prints per-step forces (fx, fy, fz) and the final MLUPS
(million lattice units per second, aggregated across all ranks).

## Performance Notes

- On CPU, halo exchange uses individual `isend`/`irecv` calls (matching
  `tensorlbm.multi_gpu.D3Q19GlooTransport`).  This is slightly slower than
  NCCL's `batch_isend_irecv` but functionally equivalent.
- TCP bandwidth on Donau is 0.11–0.15 GB/s per link; for L=240 (366M
  cells), the halo plane is ~19×nz×ny×nx×4 bytes ≈ 19×120×48×96×4 ≈ 42 MB
  per exchange, so halo time is dominated by network latency for small
  slabs.
- `stream_impl="roll"` on CPU avoids materialising ~8× f bytes of int64
  broadcast indices that `stream3d` (gather) would need.

## Testing

```bash
# Gloo distributed tests (world=2 and world=3)
pytest tests/test_suboff_torch_distributed_gloo.py -v

# Environment mapping tests (unit tests, no distributed PG needed)
pytest tests/test_distributed_env_mapping.py -v

# Full test suite (existing tests must still pass)
pytest -q
```

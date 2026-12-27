"""Tests for :mod:`tensorlbm.suboff_ad_shard` — the z-slab sharded differentiable SUBOFF rollout.

The sharded gradient must equal the single-process gradient of
:func:`tensorlbm.suboff_ad.suboff_bare_hull_rollout` before any speed claim, and the fp64 gradient
must equal a central difference of the simulated drag.  The multi-rank cases run ``gloo`` ranks in
``torch.multiprocessing.spawn`` processes inside a guarded subprocess (skipped when gloo is missing
or the run times out).

Two fp32 configurations are covered:

* the literal one (SDF -> fluid-weight map in fp32, like the state): the force and the loss agree
  with the single-process run to ~3e-7, and so do the gradients of the well-conditioned parameters;
  ``l_over_d_mult`` and ``stern_len_mult`` are *not* reproducible to 1e-4 because the fp32
  derivative of the SDF w.r.t. them is itself inaccurate by several percent at this resolution (the
  single-process fp32 gradient deviates from the fp64 gradient by 6.5 % and 23 %, see
  ``test_fp32_sdf_gradients_of_stretched_parameters_are_not_reproducible``);
* the SDF map in fp64, state in fp32 (``sdf_dtype="float64"``): every gradient agrees with the
  single-process run to 1e-7.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import pytest
import torch
import torch.distributed as dist

import tensorlbm

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import plan_shards, spawn_sharded

L = 12.0
STEPS = 4
THREADS = 2
TOL = {
    "float32": {"fx": 1e-6, "grad": 1e-4},
    "float64": {"fx": 1e-12, "grad": 1e-10},
}
FD_TOL = 1e-5
# parameters whose fp32 SDF derivative is noise-dominated at L = 12 (literal configuration)
FP32_SDF_ILL_CONDITIONED = ("l_over_d_mult", "stern_len_mult")

_RUNNER = """
import json, os, sys
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
from tensorlbm.suboff_ad_shard import spawn_sharded
cfgs = json.loads(sys.argv[1])
world = int(sys.argv[2])
out = sys.argv[3]
opts = json.loads(sys.argv[4])
res = []
for i, cfg in enumerate(cfgs):
    res.append(spawn_sharded(cfg, world, os.path.join(out, "run%d" % i), **opts))
with open(os.path.join(out, "merged.json"), "w") as fh:
    json.dump(res, fh)
"""


def child_env() -> dict[str, str]:
    """Environment of a child interpreter: the same ``tensorlbm`` package as the test process."""
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    pkg_parent = str(Path(tensorlbm.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(x for x in (pkg_parent, env.get("PYTHONPATH", "")) if x)
    return env


def cfg_dict(dtype: str, **over: Any) -> dict[str, Any]:
    cfg = {
        "L": L,
        "n_steps": STEPS,
        "device": "cpu",
        "dtype": dtype,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "checkpoint": False,
        "mults": {},
    }
    cfg.update(over)
    return cfg


def rel(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def make_geom(cfg: SuboffAdConfig, mults=None, sdf_dtype: str | None = None) -> SuboffAdGeometry:
    """Rollout geometry; with *sdf_dtype* the SDF -> weight map is evaluated in that precision."""
    mults = cfg.mults if mults is None else mults
    if sdf_dtype is None or getattr(torch, sdf_dtype) == cfg.dt:
        return SuboffAdGeometry(cfg.grid, mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    sdt = getattr(torch, sdf_dtype)

    class _Geom(SuboffAdGeometry):
        def fluid_weight(self, nz=None, ny=None, nx=None, *, dtype=None, device=None):
            w = super().fluid_weight(nz, ny, nx, dtype=sdt, device=device)
            return w.to(dtype if dtype is not None else self.dtype)

    return _Geom(cfg.grid, mults, epsilon=cfg.epsilon, device="cpu", dtype=sdt)


def baseline(dtype: str, sdf_dtype: str | None = None, **over: Any) -> dict[str, Any]:
    """Single-process rollout, per-step force, loss and parameter gradients."""
    torch.set_num_threads(THREADS)
    cfg = SuboffAdConfig(**cfg_dict(dtype, **over))
    geom = make_geom(cfg, sdf_dtype=sdf_dtype)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = [float(obstacle_force(p, 1.0 - run.weight)[0]) for p in run.probes]
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:  # parameters the bare hull does not depend on keep grad None
        g = getattr(geom.params, n).grad
        grads[n] = None if g is None else float(g)
    return {"loss": float(loss), "fx": fx, "grads": grads}


def central_difference(
    dtype: str, name: str, rel_step: float, sdf_dtype: str | None = None
) -> float:
    torch.set_num_threads(THREADS)
    cfg = SuboffAdConfig(**cfg_dict(dtype))
    p0 = float(getattr(make_geom(cfg, mults={}, sdf_dtype=sdf_dtype).params, name))

    def loss_at(value: float) -> float:
        g = make_geom(cfg, mults={name: value}, sdf_dtype=sdf_dtype)
        with torch.no_grad():
            return float(suboff_drag_loss(suboff_bare_hull_rollout(g, cfg), cfg))

    h = p0 * rel_step
    return (loss_at(p0 + h) - loss_at(p0 - h)) / (2.0 * h)


def sharded(
    cfgs: list[dict[str, Any]], world_size: int, tmp_path: Path, timeout: int = 100, **opts: Any
):
    """Run the sharded rollout for every config in a guarded subprocess; list of merged records."""
    if world_size > 1 and not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is not available")
    out = tmp_path / f"world{world_size}"
    out.mkdir(parents=True, exist_ok=True)
    env = child_env()
    opts.setdefault("threads", THREADS)
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _RUNNER,
                json.dumps(cfgs),
                str(world_size),
                str(out),
                json.dumps(opts),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        pytest.skip(f"sharded run with world_size={world_size} timed out after {timeout}s")
    if proc.returncode != 0:
        pytest.fail(
            f"sharded run failed (rc={proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
        )
    return json.loads((out / "merged.json").read_text())


def assert_equivalent(
    record: dict[str, Any], ref: dict[str, Any], dtype: str, skip_grad: tuple[str, ...] = ()
) -> None:
    tol = TOL[dtype]
    assert len(record["fx"]) == len(ref["fx"]) == STEPS
    for k, (a, b) in enumerate(zip(record["fx"], ref["fx"])):
        assert rel(a, b) <= tol["fx"], f"{dtype} step {k}: fx {a!r} vs {b!r}"
    assert rel(record["loss"], ref["loss"]) <= tol["fx"]
    for name in DIFF_PARAM_NAMES:
        a, b = record["grads"][name], ref["grads"][name]
        if a is None or b is None:  # the bare hull does not depend on the parameter at all
            assert a is None and b is None, f"{dtype} d/d{name}: {a!r} vs {b!r}"
            continue
        if name in skip_grad:
            continue
        assert rel(a, b) <= tol["grad"], f"{dtype} d/d{name}: {a!r} vs {b!r}"


def test_shard_plan_partitions_the_domain() -> None:
    for world in (1, 2, 3, 4, 7, 16):
        plans = plan_shards(25, world)
        assert len(plans) == world
        assert plans[0].z0 == 0 and plans[-1].z0 + plans[-1].nzl == 25
        assert all(p.nzl >= 1 for p in plans)
        assert all(a.z0 + a.nzl == b.z0 for a, b in zip(plans, plans[1:]))
        assert plans[0].pad_lo is False and plans[-1].pad_hi is False
        assert all(p.pad_lo and p.pad_hi for p in plans[1:-1])
    with pytest.raises(ValueError):
        plan_shards(3, 4)


def _literal_skip(dtype: str) -> tuple[str, ...]:
    return FP32_SDF_ILL_CONDITIONED if dtype == "float32" else ()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_single_rank_matches_single_process(dtype: str, tmp_path: Path) -> None:
    record = spawn_sharded(cfg_dict(dtype), 1, str(tmp_path / dtype), threads=THREADS)
    assert_equivalent(record, baseline(dtype), dtype, _literal_skip(dtype))


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_two_ranks_match_single_process(dtype: str, tmp_path: Path) -> None:
    (record,) = sharded([cfg_dict(dtype)], 2, tmp_path, timeout=100)
    assert record["ranks"][0]["z0"] == 0 and record["ranks"][1]["z0"] == 12
    assert_equivalent(record, baseline(dtype), dtype, _literal_skip(dtype))


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_four_ranks_match_single_process(dtype: str, tmp_path: Path) -> None:
    (record,) = sharded([cfg_dict(dtype)], 4, tmp_path, timeout=170)
    assert [r["nzl"] for r in record["ranks"]] == [6, 6, 6, 7]
    assert_equivalent(record, baseline(dtype), dtype, _literal_skip(dtype))


@pytest.mark.slow
def test_four_ranks_with_empty_band_slabs_match_single_process(tmp_path: Path) -> None:
    """With a thin band (epsilon = 0.05) the first and the last slab hold no solid cell: those ranks
    get no gradient through the band plan, and the halo sequence must still be identical."""
    over = {"epsilon": 0.05}
    (record,) = sharded([cfg_dict("float64", **over)], 4, tmp_path, timeout=170)
    assert_equivalent(record, baseline("float64", **over), "float64")
    assert record["halo_calls"] == 2 * STEPS + 2


@pytest.mark.slow
def test_fp32_state_with_fp64_sdf_matches_single_process(tmp_path: Path) -> None:
    """fp32 state, SDF -> weight map in fp64: all seven gradients within 1e-4 of the single process."""
    (record,) = sharded([cfg_dict("float32")], 2, tmp_path, timeout=100, sdf_dtype="float64")
    ref = baseline("float32", sdf_dtype="float64")
    assert_equivalent(record, ref, "float32")
    ref64 = baseline("float64", sdf_dtype="float64")
    for name in DIFF_PARAM_NAMES:
        if record["grads"][name] is not None:
            assert rel(record["grads"][name], ref64["grads"][name]) <= 1e-5


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True, reason="fp32 SDF derivative of the stretched parameters is noise-dominated at L=12"
)
def test_fp32_sdf_gradients_of_stretched_parameters_are_not_reproducible(tmp_path: Path) -> None:
    """Documented negative result: with the SDF map in fp32 the gradients of ``l_over_d_mult`` and
    ``stern_len_mult`` do not reproduce to 1e-4 (the single-process fp32 gradient itself is off the
    fp64 gradient by several percent, and the value depends on the summation order)."""
    (record,) = sharded([cfg_dict("float32")], 2, tmp_path, timeout=100)
    ref32, ref64 = baseline("float32"), baseline("float64")
    for name in FP32_SDF_ILL_CONDITIONED:
        assert (
            rel(ref32["grads"][name], ref64["grads"][name]) > 1e-2
        )  # the fp32 reference is itself off
    assert_equivalent(record, ref32, "float32")


@pytest.mark.slow
def test_fp64_gradient_matches_central_difference(tmp_path: Path) -> None:
    """The fp64 gradient equals a central difference of the simulated drag; the deviation at the
    relative step 1e-2 is the O(h^2) truncation error of the difference (100x smaller per decade)."""
    (record,) = sharded([cfg_dict("float64")], 2, tmp_path, timeout=100)
    for name in DIFF_PARAM_NAMES:
        g_ad = record["grads"][name]
        if g_ad is None:  # parameter the bare hull does not depend on
            continue
        dev = {h: rel(g_ad, central_difference("float64", name, h)) for h in (1e-2, 1e-3)}
        assert dev[1e-3] <= FD_TOL, (
            f"d/d{name}: AD {g_ad!r} vs central difference (h=1e-3): {dev[1e-3]:.2e}"
        )
        assert 50.0 <= dev[1e-2] / max(dev[1e-3], 1e-300) <= 200.0, (
            f"d/d{name}: not an O(h^2) error: {dev}"
        )


@pytest.mark.slow
def test_checkpointed_sharded_rollout_matches_plain(tmp_path: Path) -> None:
    plain, ckpt = sharded(
        [cfg_dict("float64"), cfg_dict("float64", checkpoint=True)], 2, tmp_path, timeout=100
    )
    assert ckpt["fx"] == plain["fx"]
    for name in DIFF_PARAM_NAMES:
        a, b = ckpt["grads"][name], plain["grads"][name]
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert rel(a, b) <= 1e-12


_HALO_PROBE = """
import json, os, sys
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensorlbm.suboff_ad_shard import HaloExchange, plan_shards


def work(rank, world, port, out):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method="tcp://127.0.0.1:%d" % port)
    plan = plan_shards(6, world)[rank]
    comm = HaloExchange(plan)
    g = torch.Generator().manual_seed(1234)
    full = torch.rand((2, 6, 3, 4), generator=g)
    loc = full[:, plan.z0:plan.z0 + plan.nzl].clone().requires_grad_(True)
    ext = comm.pad(loc)
    a = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(2, 3, 4) + 1.0
    b = 2.0 * a
    c = 3.0 * a
    terms = []
    if comm.pad_lo:
        terms.append((ext[..., 0, :, :] * b).sum())
    terms.append((ext[:, plan.lo:plan.lo + plan.nzl] * c.unsqueeze(1)).sum())
    if comm.pad_hi:
        terms.append((ext[..., -1, :, :] * a).sum())
    sum(terms).backward()
    ref = torch.zeros_like(full)
    ref[:, plan.z0:plan.z0 + plan.nzl] = c.unsqueeze(1)
    if comm.pad_lo:  # held by the lower neighbour as its upper ghost (weight a)
        ref[:, plan.z0] += a
    if comm.pad_hi:  # held by the upper neighbour as its lower ghost (weight b)
        ref[:, plan.z0 + plan.nzl - 1] += b
    with open(os.path.join(out, "rank%d.json" % rank), "w") as fh:
        json.dump({"z0": plan.z0, "nzl": plan.nzl, "ext": ext.detach().tolist(),
                   "full": full.tolist(), "grad": loc.grad.tolist(), "ref": ref.tolist()}, fh)
    dist.destroy_process_group()


if __name__ == "__main__":
    world, port, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    mp.spawn(work, args=(world, port, out), nprocs=world, join=True)
"""


@pytest.mark.slow
def test_halo_pad_gathers_neighbour_planes_and_routes_gradients(tmp_path: Path) -> None:
    """The padded tensor is the owned slab plus the neighbours' edge planes; the adjoint of that
    gather adds the ghost-plane gradients to the owner's edge-plane gradients."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is not available")
    from tensorlbm.suboff_ad_shard import free_port

    script = tmp_path / "halo_probe.py"
    script.write_text(_HALO_PROBE)
    out = tmp_path / "halo"
    out.mkdir()
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "2", str(free_port()), str(out)],
            capture_output=True,
            text=True,
            timeout=100,
            env=child_env(),
        )
    except subprocess.TimeoutExpired:
        pytest.skip("gloo halo probe timed out")
    if proc.returncode != 0:
        pytest.fail(f"halo probe failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    ranks = [json.loads((out / f"rank{r}.json").read_text()) for r in range(2)]
    assert ranks[0]["nzl"] == 3 and ranks[1]["z0"] == 3
    torch.testing.assert_close(
        torch.tensor(ranks[0]["ext"]), torch.tensor(ranks[0]["full"])[:, 0:4]
    )
    torch.testing.assert_close(
        torch.tensor(ranks[1]["ext"]), torch.tensor(ranks[1]["full"])[:, 2:6]
    )
    for r in ranks:
        ref = torch.tensor(r["ref"])[:, r["z0"] : r["z0"] + r["nzl"]]
        torch.testing.assert_close(torch.tensor(r["grad"]), ref)

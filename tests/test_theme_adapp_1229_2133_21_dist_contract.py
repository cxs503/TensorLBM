"""Contract tests for the environment-initialised gloo sharded SUBOFF AD step.

They bind three things:

* the closed-form halo ledger that the probe tool compares against the per-rank records;
* the committed probe evidence ``docs/theme_adapp_1229_2133_21/results.json`` (verdict, tolerances,
  the two float32 rows that exceed the archived 1e-6 force gate, and the reproduction of the
  archived two- and four-rank float64 rows);
* the live fail-closed contracts added for the cross-node launcher path: the sharded rollout
  supports only the GEMM step, and the per-rank entry point rejects an inconsistent
  ``LOCAL_WORLD_SIZE`` before creating a process group.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"
TOOL = TOOLS / "theme_adapp_1229_2133_21_dist_contract_probe.py"
EVIDENCE = REPO / "docs" / "theme_adapp_1229_2133_21" / "results.json"
ARCHIVED = REPO / "docs" / "evidence" / "ad_shard_dist" / "equivalence_container.json"
ENTRYPOINT = REPO / "examples" / "suboff_ad_shard_dist.py"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import theme_adapp_1229_2133_21_dist_contract_probe as probe  # noqa: E402

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import SuboffAdConfig  # noqa: E402
from tensorlbm.suboff_ad_shard import free_port, merge_results, plan_shards, run_rank  # noqa: E402

GRID = [25, 25, 72]
STEPS = 4
THREADS = 2


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(EVIDENCE.read_text())


def _rel(a, b) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def _child_env(rank: int, world_size: int, port: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        OMP_NUM_THREADS=str(THREADS),
        OPENBLAS_NUM_THREADS=str(THREADS),
        MKL_NUM_THREADS=str(THREADS),
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        PYTHONPATH=str(REPO / "src"),
    )
    return env


def _entry_args(local_ranks: int = 2, node_cpus: int = 4) -> list[str]:
    return [
        "--L",
        "12",
        "--steps",
        str(STEPS),
        "--dtype",
        "float64",
        "--sdf-dtype",
        "float64",
        "--form",
        "split",
        "--solver",
        "gemm",
        "--init",
        "rest",
        "--no-checkpoint",
        "--local-ranks",
        str(local_ranks),
        "--node-cpus",
        str(node_cpus),
    ]


# --------------------------------------------------------------------------- #
# halo ledger formula (pure)
# --------------------------------------------------------------------------- #
def test_halo_ledger_formula_fp64_two_and_four_ranks() -> None:
    two = probe.halo_ledger(GRID, 2, "float64", STEPS, False)
    assert [r["calls"] for r in two] == [2 * STEPS + 2] * 2
    assert [r["bytes"] for r in two] == [4435200, 4435200]
    four = probe.halo_ledger(GRID, 4, "float64", STEPS, False)
    assert [r["pad_sides"] for r in four] == [1, 2, 2, 1]
    assert [r["bytes"] for r in four] == [4435200, 8870400, 8870400, 4435200]


def test_halo_ledger_checkpoint_and_float32_scaling() -> None:
    ckpt = probe.halo_ledger(GRID, 2, "float64", STEPS, True)
    assert [r["calls"] for r in ckpt] == [3 * STEPS + 2] * 2
    assert ckpt[0]["bytes"] == 1800 * 8 * (4 + 38 * 3 * STEPS)
    assert ckpt[0]["bytes"] > probe.halo_ledger(GRID, 2, "float64", STEPS, False)[0]["bytes"]
    fp32 = probe.halo_ledger(GRID, 4, "float32", STEPS, False)
    fp64 = probe.halo_ledger(GRID, 4, "float64", STEPS, False)
    assert [r["bytes"] * 2 for r in fp32] == [r["bytes"] for r in fp64]


def test_halo_ledger_single_rank_has_no_exchange() -> None:
    one = probe.halo_ledger(GRID, 1, "float64", STEPS, False)
    assert len(one) == 1 and one[0]["calls"] == 0 and one[0]["bytes"] == 0


# --------------------------------------------------------------------------- #
# committed evidence
# --------------------------------------------------------------------------- #
def test_evidence_complete_matrix_passes(payload: dict) -> None:
    assert payload["schema"] == "ad-dist-env-contract/1"
    assert payload["summary"]["complete_matrix"] is True
    assert payload["summary"]["n_rows"] == len(probe.MATRIX) == len(payload["rows"])
    assert payload["summary"]["n_rows_fail"] == 0
    assert payload["verdict"] == "PASS"


def test_evidence_covers_world_sizes_and_config_axes(payload: dict) -> None:
    rows = payload["rows"]
    assert {r["world"] for r in rows} == {2, 4, 8, 16}
    assert {r["dtype"] for r in rows} == {"float64", "float32"}
    assert {"split", "packed"} <= {r["form"] for r in rows}
    assert {False, True} == {bool(r["ckpt"]) for r in rows}
    for r in rows:
        assert r["solver"] == "gemm"
        assert r["proc_ok"] is True and r["verdict"] == "PASS"


def test_evidence_float64_rows_hold_the_structural_gate(payload: dict) -> None:
    for row in payload["rows"]:
        if row["dtype"] != "float64":
            continue
        assert row["rel_loss"] <= 1e-12, row["id"]
        assert row["rel_fx_max"] <= 1e-12, row["id"]
        assert row["rel_grad_max"] <= 1e-10, row["id"]


def test_evidence_float32_rows_hold_the_calibrated_gate(payload: dict) -> None:
    floor = payload["fp32_noise_floor"]
    # the single-process float32 gap is larger than the archived 1e-6 force gate
    assert floor["single_fp32_vs_fp64_rel_fx_max"] > 1e-6
    assert floor["single_fp32_vs_fp64_rel_loss"] > 1e-6
    # the calibrated gate sits a few times above that representation floor
    gate = payload["tolerances"]["float32"]["fx"]
    assert 2.0 <= gate / floor["single_fp32_vs_fp64_rel_fx_max"] <= 20.0
    for row in payload["rows"]:
        if row["dtype"] != "float32":
            continue
        assert row["rel_loss"] <= gate, row["id"]
        assert row["rel_fx_max"] <= gate, row["id"]
        assert row["rel_grad_max"] <= 1e-4, row["id"]


def test_evidence_archived_fp32_gate_violators_are_exactly_the_packed_rows(payload: dict) -> None:
    violators = payload["summary"]["archived_fp32_fx_violations"]
    assert violators == ["fp32_w2_packed_ckpt", "fp32_w4_packed"]
    by_id = {r["id"]: r for r in payload["rows"]}
    for row_id in violators:
        row = by_id[row_id]
        assert row["form"] == "packed" and row["dtype"] == "float32"
        assert 1e-6 < row["rel_fx_max"] < 5e-6
        assert row["archived_fp32_fx_pass"] is False
    for row in payload["rows"]:
        if row["dtype"] == "float64":
            assert row["archived_fp32_fx_pass"] is None


def test_evidence_halo_ledger_matches_every_rank_of_every_row(payload: dict) -> None:
    assert payload["summary"]["halo_bytes_mismatch_rows"] == []
    assert payload["summary"]["halo_calls_mismatch_rows"] == []
    for row in payload["rows"]:
        expected = probe.halo_ledger(
            row["grid"], row["world"], row["dtype"], STEPS, bool(row["ckpt"])
        )
        per_rank = row["halo"]["per_rank"]
        assert len(per_rank) == row["world"], row["id"]
        for exp, obs in zip(expected, per_rank):
            assert obs["bytes_observed"] == exp["bytes"] == obs["bytes_expected"], row["id"]
            assert obs["calls_observed"] == exp["calls"] == obs["calls_expected"], row["id"]
            assert obs["bytes_match"] and obs["calls_match"]
        plans = plan_shards(row["grid"][0], row["world"])
        assert [(o["z0"], o["nzl"]) for o in per_rank] == [(p.z0, p.nzl) for p in plans]


def test_evidence_reproduces_archived_container_equivalence(payload: dict) -> None:
    archived = json.loads(ARCHIVED.read_text())
    by_world = {r["world_size"]: r for r in archived["rows"]}
    by_id = {r["id"]: r for r in payload["rows"]}
    for row_id, world in (("fp64_w2_split", 2), ("fp64_w4_split", 4)):
        row = by_id[row_id]
        assert _rel(row["rel_loss"], by_world[world]["rel_loss"]) <= 1e-12, row_id
        assert _rel(row["rel_fx_max"], by_world[world]["rel_fx_max"]) <= 1e-12, row_id
    assert by_id["fp64_w2_split"]["slab_plan_match"] is True


def test_evidence_invalid_contracts_all_pass(payload: dict) -> None:
    cases = payload["invalid_contracts"]
    assert payload["summary"]["n_invalid_contracts"] == len(cases) == 8
    assert payload["summary"]["n_invalid_pass"] == 8
    assert all(c["pass"] for c in cases)
    assert "entrypoint_solver_eager" in {c["name"] for c in cases}


# --------------------------------------------------------------------------- #
# live fail-closed contracts
# --------------------------------------------------------------------------- #
def test_sharded_rollout_rejects_eager_solver() -> None:
    cfg = probe.make_cfg("float64", "split", False, solver="eager")
    plan = plan_shards(cfg.grid.nz, 1)[0]
    with pytest.raises(ValueError, match="solver"):
        probe.sharded_rollout(cfg, plan, None, n_steps=1)


def test_env_solver_eager_fails_before_process_group() -> None:
    saved = {k: os.environ.get(k) for k in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
    os.environ.update(
        RANK="0", WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(free_port())
    )
    t0 = time.perf_counter()
    try:
        cfg = probe.make_cfg("float64", "split", False, solver="eager")
        with pytest.raises(ValueError, match="solver"):
            run_rank(cfg, 0, 2, steps=1, threads=THREADS)
        assert time.perf_counter() - t0 < 10.0
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_entrypoint_rejects_local_world_size_mismatch() -> None:
    env = _child_env(0, 2, free_port())
    env["LOCAL_WORLD_SIZE"] = "4"
    proc = subprocess.run(
        [sys.executable, str(ENTRYPOINT), *_entry_args()],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "LOCAL_WORLD_SIZE" in (proc.stderr or "")


def test_entrypoint_eager_two_ranks_fail_fast_without_rendezvous_hang() -> None:
    port = free_port()
    procs = [
        subprocess.Popen(
            [sys.executable, str(ENTRYPOINT), *_entry_args(), "--solver", "eager"],
            cwd=str(REPO),
            env=_child_env(rank, 2, port),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    t0 = time.perf_counter()
    rcs = []
    try:
        for proc in procs:
            proc.communicate(timeout=40)
            rcs.append(proc.returncode)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert rcs == [1, 1] or all(rc != 0 for rc in rcs)
    assert time.perf_counter() - t0 < 20.0


def test_run_rank_records_the_solver_contract() -> None:
    saved = {
        k: os.environ.pop(k)
        for k in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        if k in os.environ
    }
    try:
        record = run_rank(
            SuboffAdConfig(
                L=12.0,
                n_steps=2,
                device="cpu",
                dtype="float64",
                init="rest",
                solver="gemm",
                form="split",
                checkpoint=False,
                mults={},
            ),
            0,
            1,
            steps=2,
            threads=THREADS,
        )
    finally:
        os.environ.update(saved)
    assert record["solver"] == "gemm"


def _run_two_ranks(out_dir: Path, extra: list[str]) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(ENTRYPOINT),
                "--L",
                "12",
                "--steps",
                str(STEPS),
                "--out-dir",
                str(out_dir),
                "--local-ranks",
                "2",
                "--node-cpus",
                "4",
                *extra,
            ],
            cwd=str(REPO),
            env=_child_env(rank, 2, port),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    failures = []
    for rank, proc in enumerate(procs):
        stdout, stderr = proc.communicate(timeout=120)
        if proc.returncode != 0:
            failures.append(f"rank {rank} rc={proc.returncode}\n{(stderr or '')[-800:]}")
    assert not failures, "\n".join(failures)
    return [json.loads((out_dir / f"rank{r}.json").read_text()) for r in range(2)]


def _single_reference(dtype: str, sdf: str, form: str, ckpt: bool) -> dict:
    saved = {
        k: os.environ.pop(k)
        for k in ("RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        if k in os.environ
    }
    try:
        return run_rank(
            probe.make_cfg(dtype, form, ckpt), 0, 1, steps=STEPS, threads=THREADS, sdf_dtype=sdf
        )
    finally:
        os.environ.update(saved)


def test_live_two_rank_float32_packed_checkpoint_gate_and_ledger(tmp_path: Path) -> None:
    records = _run_two_ranks(
        tmp_path / "fp32_packed",
        [
            "--dtype",
            "float32",
            "--sdf-dtype",
            "float64",
            "--form",
            "packed",
            "--solver",
            "gemm",
            "--init",
            "rest",
        ],
    )
    merged = merge_results(records)
    ref = _single_reference("float32", "float64", "packed", True)
    tol = probe.TOL_FP32
    assert _rel(merged["loss"], ref["loss"]) <= tol["fx"]
    for a, b in zip(merged["fx"], ref["fx"]):
        assert _rel(a, b) <= tol["fx"]
    for name in DIFF_PARAM_NAMES:
        assert _rel(merged["grads"][name], ref["grads"][name]) <= tol["grad"]
    assert [r["halo_calls"] for r in records] == [3 * STEPS + 2] * 2
    assert [r["halo_bytes"] for r in records] == [
        r["bytes"] for r in probe.halo_ledger(merged["grid"], 2, "float32", STEPS, True)
    ]
    assert all(r["solver"] == "gemm" for r in records)


def test_live_sixteen_rank_float64_matches_single_process(tmp_path: Path) -> None:
    out_dir = tmp_path / "fp64_w16"
    out_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    procs = []
    for rank in range(16):
        env = _child_env(rank, 16, port)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(ENTRYPOINT),
                    "--L",
                    "12",
                    "--steps",
                    str(STEPS),
                    "--dtype",
                    "float64",
                    "--sdf-dtype",
                    "float64",
                    "--form",
                    "split",
                    "--solver",
                    "gemm",
                    "--init",
                    "rest",
                    "--no-checkpoint",
                    "--out-dir",
                    str(out_dir),
                    "--local-ranks",
                    "16",
                    "--node-cpus",
                    "32",
                ],
                cwd=str(REPO),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    failures = []
    try:
        for rank, proc in enumerate(procs):
            stdout, stderr = proc.communicate(timeout=120)
            if proc.returncode != 0:
                failures.append(f"rank {rank} rc={proc.returncode}\n{(stderr or '')[-600:]}")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert not failures, "\n".join(failures)
    records = [json.loads((out_dir / f"rank{r}.json").read_text()) for r in range(16)]
    merged = merge_results(records)
    ref = _single_reference("float64", "float64", "split", False)
    assert _rel(merged["loss"], ref["loss"]) <= 1e-12
    for a, b in zip(merged["fx"], ref["fx"]):
        assert _rel(a, b) <= 1e-12
    for name in DIFF_PARAM_NAMES:
        assert _rel(merged["grads"][name], ref["grads"][name]) <= 1e-10
    assert [r["nzl"] for r in records] == [p.nzl for p in plan_shards(merged["grid"][0], 16)]
    expected = probe.halo_ledger(merged["grid"], 16, "float64", STEPS, False)
    assert [r["halo_bytes"] for r in records] == [r["bytes"] for r in expected]
    assert [r["halo_calls"] for r in records] == [r["calls"] for r in expected]
    assert all(r["solver"] == "gemm" for r in records)

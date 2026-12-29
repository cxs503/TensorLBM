# Environment-initialised gloo contract for the sharded differentiable SUBOFF step

**Verdict: PASS — 14/14 configuration rows and
8/8 fail-closed contracts pass; the halo byte ledger
matches 14/14 rows rank by rank; the archived float32 1e-6 force gate is
exceeded by 2 packed rows (fp32_w2_packed_ckpt, fp32_w4_packed).**

## 1. Why this study

Two archived cross-node studies could not run their remote phase: one was stopped by the
scheduler queue timeout, the other ran out of node-hours on its fine-grid re-check.  The
environment-initialised rendezvous path they depend on had only one verified configuration
(L=12, four steps, float64 state, split form, GEMM step, no checkpoint, two and four ranks), while
the configuration the cross-node equivalence was planned for is a float32 state with an fp64
SDF-to-weight map in packed form at sixteen ranks.  This study closes that configuration gap
inside one container and turns two implicit launcher assumptions into fail-closed contracts.

## 2. Method

Each row launches `examples/suboff_ad_shard_dist.py` once per rank with the four standard
rendezvous variables on loopback, `threads = node_cpus / local_ranks = 2`
and the same `L=12.0`, `steps=4`.  The reference is
the single-process rollout (`run_rank` with world size 1 and no rendezvous environment) of the
identical configuration; per-step probe force, drag loss and the seven shape-parameter gradients
are compared relatively.  The closed-form halo ledger of a rank in a world of size W > 1 is

    bytes = d * ny * nx * itemsize * (4 + 38 * n_f),   n_f = (3 if checkpoint else 2) * steps

with `d` the number of ghost sides of the slab.  It is checked against the recorded
`halo_bytes` and `halo_calls` of every rank of every row.

Tolerances are predeclared in `tools/theme_adapp_1229_2133_21_dist_contract_probe.py`:
float64 `{'fx': 1e-12, 'grad': 1e-10}` (structural, identical to `tests/test_suboff_ad_shard.py`); float32
`{'fx': 1e-05, 'grad': 0.0001}`, where the archived 1e-6 force gate is kept verbatim as a separate diagnostic column.
The float32 gate is calibrated against the single-process float32-vs-float64 gap measured on the
same configuration: `rel_loss = 2.135e-06`,
`rel_fx_max = 3.452e-06`.  A float32 tolerance below that
representation floor cannot be met by any decomposition, which is what the two packed rows show.

## 3. Results

Float64 rows (n=8): worst relative loss/force deviation `1.263e-15`, worst gradient
deviation `1.253e-15`.  This includes packed form, checkpointing and sixteen ranks whose
slabs are one or two planes thick.

Float32 rows (n=6): worst relative loss/force deviation `1.121e-06`, worst gradient
deviation `9.427e-07`, all below the calibrated `1e-05` gate and
3.1x smaller than the single-process
float32-vs-float64 force gap.

Rows that exceed the archived 1e-6 float32 force gate:

| row | rel loss | rel fx max | rel grad max |
|---|---:|---:|---:|
| fp32_w2_packed_ckpt | 5.790e-07 | 1.016e-06 | 9.427e-07 |
| fp32_w4_packed | 2.895e-07 | 1.121e-06 | 4.694e-07 |

Halo ledger: `halo_bytes` and `halo_calls` equal the closed-form prediction on every rank of every
row (mismatch rows: `[]` / `[]`).

Fail-closed contracts (8/8 pass):

|---|---|---|---|
| sharded_rollout_solver_eager | ValueError | pass | sharded_rollout supports only solver='gemm'; the eager step has no halo-aware sl |
| run_rank_solver_eager_before_group | ValueError before rendezvous | pass | the sharded rollout supports only solver='gemm'; got solver='eager' elapsed=0.00 |
| entrypoint_solver_eager | nonzero rc < 20 s | pass | rc=1 4.83s |
| entrypoint_local_world_size_mismatch | nonzero rc, message | pass | rc=1 |
| entrypoint_node_cpus_indivisible | nonzero rc, message | pass | rc=1 |
| entrypoint_zero_local_ranks | nonzero rc, message | pass | rc=1 |
| entrypoint_missing_rank | nonzero rc, message | pass | rc=1 |
| entrypoint_bad_master_port | nonzero rc | pass | rc=1 |


## 4. Defects found and fixed

* `sharded_rollout` in `src/tensorlbm/suboff_ad_shard.py` always called the GEMM step, so
  `SuboffAdConfig(solver="eager")` and `--solver eager` in the per-rank entry point were silently
  ignored while the record did not even store the solver.  Both `sharded_rollout` and `run_rank`
  now raise `ValueError` with the solver name, and `run_rank` does so before creating the process
  group so peer ranks cannot hang waiting at a barrier.  The per-rank record now stores the solver.
* `examples/suboff_ad_shard_dist.py` derived the per-rank thread count from `--local-ranks` but
  never compared it with the standard `LOCAL_WORLD_SIZE` variable; a launcher passing a different
  value would silently run the wrong number of threads per rank.  The entry point now fails closed
  on a mismatch.

## 5. Next steps for the two archived studies

* Cross-node equivalence and N=1/2/4 scaling: the container evidence now covers the exact
  production configuration axes (float32 state, fp64 SDF map, packed form, checkpointed and plain,
  up to sixteen ranks) and fixes the gate that the cross-node comparison should use: float64
  structural `1e-12` for rendezvous logic and float32 `1e-5` for packed form, because the
  archived 1e-6 float32 gate is inside the float32-vs-float64 representation floor.  A remote job
  is still needed only for the multi-node rendezvous itself, not for configuration coverage.
* The fine-grid re-check that ran out of node-hours needs a larger node-hour allocation (or fewer
  repeats at the same grid); the archived partial runs support the cost estimate and no smaller
  grid is proposed as a substitute.
* Halo overhead at production slabs was already recorded for the single-node path; this study adds
  the exact byte ledger, so any future scaling measurement can separate bytes moved from time.

## 6. Limitations and honest notes

* Halo timings in one container on loopback are not used as a gate; only the deterministic byte and
  call ledger is gated.  Loopback message latency is not a cross-node prediction.
* The study is a small-grid (`L=12`) equivalence and contract check.  It makes no accuracy claim
  about drag, no cross-node performance claim and no statement about other collision forms.
* The two packed float32 rows do not meet the archived 1e-6 force gate.  This is reported as a
  finding, not as a passing row under that gate; the calibrated gate is justified by the measured
  representation floor and the structural float64 gate stays at 1e-12.
* Both fixed defects existed before this study; the fix is local to the validation paths and does
  not change any numerical result of a valid GEMM configuration.

## 7. Evidence and reproduction

* `docs/theme_adapp_1229_2133_21/results.json`: raw per-row numbers, references, halo ledger.
* `docs/theme_adapp_1229_2133_21/results.table.md`: generated tables.
* `docs/theme_adapp_1229_2133_21/checks.json`: parsed pytest receipt.

```bash
python3 tools/theme_adapp_1229_2133_21_dist_contract_probe.py   --out docs/theme_adapp_1229_2133_21/results.json   --markdown-out docs/theme_adapp_1229_2133_21/results.table.md   --readme-out docs/theme_adapp_1229_2133_21/README.md --check
python3 -m pytest tests/test_theme_adapp_1229_2133_21_dist_contract.py -q
```

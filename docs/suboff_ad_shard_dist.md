# Cross-node z-slab differentiable SUBOFF step

**Headline: BLOCKED — the final remote jobs never started before the queue/timeout window; P0 is complete and P1–P3 remain unmeasured.**

## 1. Scope and predeclared decision

This work extends the existing autograd-aware z-slab decomposition from a
single-node loopback rendezvous to a standard four-variable TCP/gloo rendezvous.
The numerical path, slab planner, halo pairing, loss and gradients are unchanged.
The decision is accepted only when:

1. the environment-initialised path matches the single-process rollout for
   `L=12`, four steps and fp64 with relative error at most `1e-12`;
2. the remote `L=120`, fp32-state, 16-rank comparison matches between one node
   with 16 ranks and two nodes with eight ranks at relative error at most
   `1e-6` for loss, every force sample and every shape gradient;
3. the `L=120`, W=4 packed, ten-step window is measured at N=1/2/4 with the
   rank-maximum timings and the three-column accounting defined below; and
4. the `L=240`, W=1 split, two-node by 16-rank, ten-step window either completes
   with per-rank RSS and numerical records or is reported as an OOM
   `HONEST-FAIL` without reducing the grid.

Performance comparisons are made only within the same recorded memory batch.
Historical values are displayed side by side but are not used as equality
references because they come from different runs and node allocations.

## 2. Implementation

`run_rank` now recognises `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`.
When all four are present it validates them against its arguments and joins
`tcp://<MASTER_ADDR>:<MASTER_PORT>` directly. When they are absent the original
spawn/loopback path is unchanged. A one-rank environment rendezvous is also
destroyed correctly.

`examples/suboff_ad_shard_dist.py` is the per-rank entry point. It reads the
standard variables, derives `threads = node_cpus / local_ranks`, calls the same
`run_rank`, and writes `rank<RANK>.json`. The repository shell skeleton contains
no scheduler-specific names. Site-specific rank mapping and launch mechanics
stay outside the repository.

The remote launcher prepared for the measurements starts one rank process per
domain, maps the launcher task index to standard `RANK`, and exports the same
rendezvous to every rank. Each node records total memory and populated NUMA
domains before the run. The collector takes rank maxima for `ad_fwd_s`,
`ad_bwd_s`, `ad_s` and `halo_s`, and computes `halo_fraction = halo_s / ad_s`.

## 3. Container equivalence

| ranks | slab sizes | rel loss | max rel force | max rel gradient | AD window s | halo fraction | result |
|---:|---|---:|---:|---:|---:|---:|---|
| 2 | 12+13 | 2.733e-16 | 1.263e-15 | 5.398e-16 | 0.324236 | 4.936% | PASS |
| 4 | 6+6+6+7 | 5.466e-16 | 1.083e-15 | 3.599e-16 | 0.346232 | 18.106% | PASS |

The raw machine-readable record is
`docs/evidence/ad_shard_dist/equivalence_container.json`. The pytest invocation
is `python3 -m pytest tests/test_suboff_ad_shard_tcp.py -q`.

## 4. Remote equivalence

Not measured. `asd1_eq1n_r6` and `asd1_eq2n_r6` both remained pending under a
scheduler queue limit and were terminated after the 5400 s job timeout plus
581 s safety window. Neither job produced an output file or a rank record, so
no equality claim is made. See `docs/evidence/ad_shard_dist/remote_status.json`.

The machine-readable blockage record is
`docs/evidence/ad_shard_dist/remote_status.json`.

## 5. N=1/2/4 scaling and accounting

For a job `j` and same-batch one-node baseline `b`:

- `allocated_domain_s = allocated_domains * ad_s`;
- `busy_domain_s = world_size * ad_s`;
- `utilization = busy_domain_s / allocated_domain_s`;
- `speedup = ad_s(b) / ad_s(j)`;
- `effective_efficiency = speedup / (world_size(j) / world_size(b))`;
- `useful_domain_s = world_size(b) * ad_s(b)`;
- `waste_domain_s = allocated_domain_s - useful_domain_s`.

`ad_step_s = ad_s / steps` is reported alongside the ten-step window time.
Negative waste denotes a net gain relative to the baseline work.

Not measured. The N=1/2/4 ladder depends on a working cross-node rendezvous;
the final two-node job never started. No efficiency is inferred from the
one-node intermediate runs.

No scaling measurement file was produced; the blockage is recorded in
`docs/evidence/ad_shard_dist/remote_status.json`.

## 6. First L=240 multi-node AD window

Not measured. The L=240 job was not submitted after the cross-node equivalence
job failed to start. The grid was not reduced and no OOM claim is made.

No L=240 measurement file was produced; see
`docs/evidence/ad_shard_dist/remote_status.json`.

## 7. Optional halo hook

No halo hook was enabled and no remote measurement was accepted. The default path remains
unchanged; the optional A/B experiment is marked not done rather than inferred
from the historical percentage arithmetic.

## 8. Negative results and limitations

- The historical fp32-SDF stretched-parameter gradients are not stable equality
  references. The planned remote equivalence keeps the state fp32 but evaluates the
  SDF-to-weight map in fp64, matching the stable arm in the prior evidence.
- Early launch attempts exposed repository-staging and rendezvous issues. They
  are recorded in the job ledger and are not presented as measurements.
- A manual per-node launcher and a per-node elastic launcher both hung before
  producing a complete 16-rank record. The accepted launcher uses the
  scheduler task index as the global rank and was first verified with a
  two-rank cross-node probe that produced one distinct file per rank.
- The final one-node and two-node jobs never started; the queue timeout is a
  resource blockage, not a numerical failure.
- Different memory batches are not compared for parallel efficiency.
- The work is CPU/gloo only; no accelerator or shared-memory transport claim is
  made.

## 9. Machine-time ledger

| job | nodes | CPUs/node | waited s | wall s | rc | note |
|---|---:|---:|---:|---:|---:|---|
| asd1_drunprobe | 2 | 2 | 31.0 | 57.0 | 255 | launcher syntax diagnostic |
| asd1_drunprobe2 | 2 | 2 | 181.2 | 208.0 | 0 | launcher rank diagnostic |
| asd1_drunprobe3 | 2 | 2 | 271.3 | 297.7 | 0 | shared-filesystem diagnostic |
| asd1_envprobe | 2 | 2 | 31.2 | 57.6 | 0 | environment diagnostic |
| asd1_eq1n | 1 | 592 | 32.1 | 68.6 | 1 | staging input missing |
| asd1_eq1n_r2 | 1 | 592 | 92.4 | 127.8 | 1 | archive excluded from staged inputs |
| asd1_eq1n_r3 | 1 | 592 | 31.0 | 55.4 | 2 | archive path unavailable in staged work tree |
| asd1_eq1n_r4 | 1 | 592 | 91.1 | 174.1 | 0 | intermediate one-node literal-fp32-SDF measurement |
| asd1_eq1n_r5 | 1 | 592 | 241.4 | 326.1 | 0 | intermediate one-node fp64-SDF measurement |
| asd1_eq1n_r6 | 1 | 592 | — | — | — | scheduler queue timeout before execution |
| asd1_eq2n | 2 | 592 | — | — | — | cancelled after staging failure |
| asd1_eq2n_r2 | 2 | 592 | — | — | — | cancelled after staging failure |
| asd1_eq2n_r3 | 2 | 592 | 31.0 | 59.7 | 2 | archive path unavailable in staged work tree |
| asd1_eq2n_r4 | 2 | 592 | — | — | — | cancelled after rendezvous hang; runtime not reported |
| asd1_eq2n_r5 | 2 | 592 | — | — | — | cancelled after rendezvous hang; runtime not reported |
| asd1_eq2n_r6 | 2 | 592 | — | — | — | scheduler queue timeout before execution |
| asd1_queueprobe | 2 | 2 | — | — | — | cancelled queue diagnostic; runtime not reported |

Known node-hours: **0.147944**; jobs with unreported cancelled runtime: **7**. The known total is below the 8 node-hour budget.

The sanitized ledger is `docs/evidence/ad_shard_dist/jobs.json`. Queue wait and
run wall time are separate; node-hours use run wall time only.

## 10. Reproduction

From the repository root, a local two-rank fp64 smoke test is:

```bash
python3 -m pytest tests/test_suboff_ad_shard_tcp.py -q
```

A generic per-rank launch uses only standard variables:

```bash
export MASTER_ADDR=<rendezvous-host>
export MASTER_PORT=<port>
export WORLD_SIZE=<world-size>
export LOCAL_WORLD_SIZE=<ranks-on-this-node>
RANK=<global-rank> python3 examples/suboff_ad_shard_dist.py \
  --L 120 --steps 10 --fwd-steps 3 --dtype float32 --form packed \
  --sdf-dtype float64 --no-checkpoint --out-dir out \
  --local-ranks "$LOCAL_WORLD_SIZE" --node-cpus <allocated-cpus>
```

Start one such process per global rank. The collector accepts either a
directory containing `ad_shard_dist_out` or the rank-record directory itself:

```bash
python3 tools/ad_shard_dist_collect.py --job run=<record-directory> --output summary.json
```
No scheduler-specific variable or site path is part of the repository interface.

## 11. Completion status

| item | status | evidence |
|---|---|---|
| P0 environment path, entry point, TCP test | 已实测 | `equivalence_container.json`, `checks.json` |
| P1 remote equivalence | 阻塞 | `remote_status.json` |
| P2 N=1/2/4 scaling | 未做 | depends on P1 |
| P3 L=240 multi-node AD | 未做 | depends on P1 |
| P4 halo hook A/B | 未做 | optional, default off |
| P5 report and site self-check | 已实测 | this document, `checks.json` |

Overall completion: **部分实测**. Headline: **BLOCKED — the final remote jobs
never started before the queue/timeout window; P0 is complete and P1–P3 remain
unmeasured.**

Independent review: pending.

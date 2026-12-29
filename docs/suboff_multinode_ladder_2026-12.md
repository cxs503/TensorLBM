# BLOCKED — the 1/2/4-node jobs never left the scheduler queue; no cluster SRES or performance measurement was produced.

Source commit: `6e79beb0945a`. Independent review: **pending**.

## 1. Case and acceptance contract

Production SUBOFF fast path at `L=240`, `P=16` (16 NUMA-domain processes per node), rest initialization. The geometry, physics, precision and solver source are unchanged. The intended acceptance gates were: valid `SRES`, `rc=0`, finite fields, at least 40 timed steps per rung, first 10 timed intervals excluded, batch self-detection, and a 2000-step 4-node run when capacity permits. None of the cluster gates could be evaluated because no job started.

## 2. Method and experimental design

- **Decision:** accept the repaired one-rank-per-node launcher only after scheduler-side execution and a batch-consistent 1/2/4-node strong-scaling ladder.
- **Alternatives:** the previous 16-ranks-per-node scheduler launch versus one scheduler rank per node with 16 inner NUMA-domain processes.
- **Hypothesis:** the repaired launch path removes the placement failure and steady step time decreases from 1 to 4 nodes.
- **Metrics:** steady mean/median/min step time, parallel efficiency, 2000-step arrival time, halo/reduction/compute profile, and force consistency against the campaign 1-node run.
- **Baseline:** campaign 1-node steady mean for its detected batch; carried-over same-batch references only for other batches. A >10% campaign-versus-reference difference would switch the reference to the campaign result.
- **Variables/confounders:** node count is intended to vary; batch, queue wait, scheduler placement, warm-up, NUMA binding and thread count are recorded. No node pinning or batch re-pinning is used.
- **Repetition:** one run per rung; 40 timed steps for 1/2 nodes and 2000 for 4 nodes. This is a launch/scaling gate, not a statistical performance study.
- **Environment:** arm64 CPU, 16 local processes per node, 37 threads per process, gloo inter-node transport. Site-specific launch details remain outside the repository.
- **Stopping rule:** stop if the queue remains unavailable or the node-hour budget is exhausted; report blocked evidence without inventing measurements.

### 2.1 Container smoke (completed)

The production solver was run at `L=12` with 2 warm + 12 timed steps for world sizes 1 and 2. A second pass exercised `suboff_multinode_ladder.sh` with a container-only two-rank stand-in launcher, validating the outer/inner one-rank path, timestamp filter and SRES batch stamping. Both passes were finite and completed all 12 steps.

| world size | ranks | steps done | finite | rc |
|---:|---:|---:|---|---:|
| 1 | 1 | [12] | True | 0 |
| 2 | 2 | [12, 12] | True | 0 |

Maximum absolute force-component difference between world sizes 1 and 2: `[1.6999999998823512e-06, 9.5367432e-07, 1.4305114800000002e-06]`; tolerance `1e-5`; **pass**. The launcher-path comparison also passed with the same maximum absolute difference.

## 3. Cluster results

All three submissions remained pending until the asynchronous wait budget expired and were cancelled before solver execution. The remote state was pending with a generic resource-limit reason; no site, node, account or queue identifiers are retained here. No `SRES`, timestamped `FX` log, batch probe or performance record was produced.

| job | nodes | cores/node | wait budget s | rc | SRES | batch | outcome |
|---|---:|---:|---:|---:|---|---|---|
| `mnsc3_1n` | 1 | 592 | 5983.4 | — | no | unknown | queue_timeout_no_measurement |
| `mnsc3_2n` | 2 | 592 | 5975.2 | — | no | unknown | queue_timeout_no_measurement |
| `mnsc3_4n` | 4 | 592 | 5983.2 | — | no | unknown | queue_timeout_no_measurement |

Requested wait-budget accounting: **11.6296 node-hours**. Actual allocated compute: **0.0000 node-hours** because no job started. The wait-budget total exceeds the 8 node-hour budget if queue wait is charged, so no retry was made.

## 4. Figures

No result figure is provided because no cluster measurement exists. A scaling or efficiency plot would be fabricated. The only quantitative visual evidence is the container smoke JSON; it is not a performance result.

## 5. Notes, limitations and scope

- The repaired launcher is **container-verified only**; cluster validation remains **blocked**.
- Batch is unknown for every cluster rung; no fast/slow grouping or efficiency curve can be formed.
- No steady step time, parallel efficiency or 2000-step arrival time is reported.
- The 8-node rung and overlap A/B arm were not run.
- The carried-over 1-node references (244.847 ms fast, 628.251 ms slow) were not used to invent campaign efficiencies.
- One run per rung would still be insufficient for a statistical performance distribution even if the queue had been available.
- The executor does not self-approve. **Independent review pending.**

## 6. Error judgment

| quantity | reference | error | <3%? |
|---|---|---|---|
| container world-size force consistency | world-size-1 run | max abs 1.7e-06 | yes |
| cluster step time / efficiency | none produced | not applicable | not evaluable |
| physical SUBOFF accuracy | no experimental reference used | not applicable | not evaluable |

The <3% answer applies only to the container distributed-force consistency check. It does not establish cluster launcher correctness, performance, or physical model validation.

## 7. Completion level

| item | level | evidence |
|---|---|---|
| container L=12 world-size 1/2 smoke | 已实测 | `smoke_container_l12_w1_w2.json` |
| launcher outer/inner container path | 仅容器验证 | `smoke_container_l12_w1_w2.json` |
| 1-node cluster rung | 阻塞 | `attempt_mnsc3_1n_queue_timeout.json` |
| 2-node cluster rung | 阻塞 | `attempt_mnsc3_2n_queue_timeout.json` |
| 4-node cluster rung / 2000 steps | 阻塞 | `attempt_mnsc3_4n_queue_timeout.json` |
| 8-node rung | 未做 | no submission |
| overlap A/B | 未做 | no submission |

## 8. Reproduction and evidence

```bash
# Container smoke
python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m tensorlbm.suboff_fast_dist --mode fullnode --L 12 --n-nodes 1 \
  --p-local 1 --steps 12 --warm 2 --log-every 1 --init rest \
  --pin none --threads 1 --tag smoke_w1 --fx-file fx_w1.txt --out-dir .
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tensorlbm.suboff_fast_dist --mode fullnode --L 12 --n-nodes 2 \
  --p-local 1 --steps 12 --warm 2 --log-every 1 --init rest \
  --pin none --threads 1 --tag smoke_w2 --fx-file fx_w2.txt --out-dir .
```

Cluster rungs use the repository launcher with one scheduler rank per node and 16 inner processes; site-specific submission details are intentionally omitted. Evidence files are `smoke_container_l12_w1_w2.json`, `submission_ledger.json`, three `attempt_mnsc3_*_queue_timeout.json` files, and `ladder_summary.json`. Every number in this report is injected from those JSON files.

## 9. Adversarial self-review and disposition

- **High-severity finding:** the entire cluster ladder is unmeasured because all jobs timed out pending; the launcher hypothesis is neither confirmed nor falsified.
- **Medium-severity finding:** the outer local path in `launch_fullnode.sh` uses `wait` followed by `rc=0`, so child failures can be masked. Future runs must gate on `SRES`, finite fields, completed steps and force consistency in addition to `rc`.
- **Medium-severity finding:** `analyse_ladder.py` labels a 2000-step steady estimate as measured; future summaries must separate the steady estimate from the observed timestamp span.
- **Checks not run:** cluster 1/2/4-node measurements, 8-node rung, overlap A/B arm, full repository test suite.
- **Overstated claims:** none; no cluster performance, efficiency, batch or 2000-step arrival claim is made.
- **Disposition: BLOCKED.** Rerun when scheduler capacity is available, then obtain independent review.

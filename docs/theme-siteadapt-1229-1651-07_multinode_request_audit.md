# Multi-node request-shape audit and two-node retry

## Scope

This work audits the request shape and outcome records of the existing
multi-node fast path, adds a reusable JSON auditor, and performs a tiny
one-rank/two-rank container smoke.  A single two-node whole-node retry was
submitted without node pinning.  No production performance or scaling claim is
made.

## Method

1. Merge raw job records by `job_id` and reject conflicting duplicates.
2. Classify each record as `queue_timeout`, `placement_failure`, `measured`,
   `execution_failure`, or `unknown` using only fields present in the record.
3. Recompute node-hours from `nodes * wall_s / 3600`, falling back to the wait
   budget when no wall time exists.
4. Compare requested CPU counts with observed allocations only when the record
   also contains a memory observation.
5. Assess explicit request scenarios separately from observed facts.
6. Run the production distributed solver at `L=12` for
   `4` timed steps with one and two ranks, then compare
   the force histories.

The auditor intentionally does not infer that a queue timeout proves an invalid
request.  It also does not infer missing scheduler rank counts.

## Existing-job audit

The audit merged 6 unique jobs from eight raw
JSON inputs.

| Classification | Count |
|---|---:|
| execution_failure | 1 |
| measured | 1 |
| placement_failure | 1 |
| queue_timeout | 3 |

Queue-timeout jobs: mnsc3_1n, mnsc3_2n, mnsc3_4n.
Placement-failure jobs: mnsc2_1n.

| Requested CPUs/node | Observed CPUs/node | Ratio |
|---:|---:|---:|
| 592 | 256 | 2.3125 |
| 592 | 296 | 2.0000 |

The three queue timeouts all requested 592 CPUs per node.  The prior placement failure is a different record: its error reports a
rank-count mismatch.  The auditor therefore keeps the two failure modes
separate.

## Container smoke

| Run | rc | SRES ranks | FX rows | Finite | Steps complete |
|---|---:|---:|---:|---|---|
| one_rank | 0 | 1/1 | 4/4 | true | true |
| two_rank | 0 | 2/2 | 4/4 | true | true |

Maximum relative `fx` deviation: `7.10480078435e-07`
against a tolerance of `1.0e-05`.  Overall smoke passed:
`true`.

## Two-node retry

| Field | Value |
|---|---|
| Nodes | 2 |
| CPUs/node | 592 |
| Memory GB/node | 300 |
| Scheduler ranks/node | 1 |
| Local processes/node | 1 |
| Threads/process | 1 |
| Exclusive | true |
| Timeout s | 1800 |
| Last scheduler state | PENDING |
| Outcome | cancelled_pending_no_measurement |
| Waited s | None |
| Waited lower bound s | 1886.0 |
| Wall s | None |
| rc | None |
| SRES present | false |
| Steps done | 0 |

The retry remained pending and was cancelled before producing solver output.
The missing completion report is recorded as null rather than converted into a
fabricated timing or return code.

## Reproduction

```bash
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme-siteadapt-1229-1651-07_multinode_request_audit.py \
  tests/test_theme-siteadapt-1229-1651-07_multinode_smoke.py

python3 tools/theme-siteadapt-1229-1651-07_multinode_request_audit.py \
  --input docs/evidence/suboff_multinode_ladder_2026-12/ladder_summary.json \
  --input docs/evidence/suboff_multinode_ladder_2026-12/submission_ledger.json \
  --input docs/evidence/suboff_multinode_ladder_2026-12/attempt_mnsc3_1n_queue_timeout.json \
  --input docs/evidence/suboff_multinode_ladder_2026-12/attempt_mnsc3_2n_queue_timeout.json \
  --input docs/evidence/suboff_multinode_ladder_2026-12/attempt_mnsc3_4n_queue_timeout.json \
  --input docs/evidence/suboff_multinode_scaling_2026-12/attempt_1n_mnsc2_1n.json \
  --input docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json \
  --input docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json \
  --full-node-cpus 592 \
  --out docs/evidence/theme-siteadapt-1229-1651-07/multinode_request_audit.json

PYTHONPATH=src:. python3 benchmarks/theme-siteadapt-1229-1651-07_multinode_smoke.py \
  --out docs/evidence/theme-siteadapt-1229-1651-07/container_smoke.json
```

## Limitations and disposition

- The remote two-node measurement is blocked; no step time, scaling, batch, or
  efficiency result exists for this attempt.
- The CPU comparison is descriptive.  Whole-node and partial-node allocations
  are not interchangeable performance baselines.
- The container smoke validates the local launch and numerical equivalence path,
  not inter-node transport.
- Completion level: audit and container smoke are measured; remote retry is
  blocked.  Independent review is pending.

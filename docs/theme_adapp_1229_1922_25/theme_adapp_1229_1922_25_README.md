# Odd-rank distributed AD gradient and checkpoint consistency

## Goal and repository boundary

This verification closes a solver-local gap in the differentiable SUBOFF path: real
multi-process gloo rollouts at 3, 5, and 7 ranks had not been checked against the direct
single-process autograd result, either with or without activation checkpointing.  The work
adds no numerical method and changes no existing test assertion; it adds a reproducible
probe, regression tests, and raw evidence.

The public contract exercised is `tensorlbm.suboff_ad_shard.launch_sharded`: one process per
rank, z-slab halo exchange, global force reduction, and parameter-gradient reduction.  The
reference is the non-distributed `suboff_bare_hull_rollout` plus `suboff_drag_loss`.

## Predeclared acceptance

* Configuration: `L=12`, 2 steps, FP64 state and SDF map, split GEMM form, one thread per
  rank, real gloo child processes.
* Cases: 3/5/7 ranks x plain/checkpoint, six cases total.
* Every rank must exit with code 0.  Slabs must cover `z=0..24` exactly once.
* Loss, both force samples, and all seven geometry gradients must match the direct
  single-process reference with relative error `<=1e-12`.
* Halo calls per rank must be `2*steps+2 = 6` without checkpointing and
  `3*steps+2 = 8` with checkpointing, because recomputation repeats the forward halo.
* The 3-rank plain case must also report central differences at relative step `1e-3` for
  all four active shape parameters; at least one direction must satisfy `<=1e-6`.

## Method

The probe first computes the direct single-process loss, force history, and gradients.  It
then launches each distributed case in fresh interpreters through the production launcher.
The validator independently recomputes every relative error from the raw reference and rank
records, checks the slab partition and communication counts, and fails closed on malformed
or inconsistent evidence.  Checkpointed and plain runs are compared to the same reference;
no tolerance is relaxed for either mode.

## Results

All 6 cases passed.  Every rank return code was zero.  The largest relative
errors over the six cases were:

| quantity | maximum relative error | limit | result |
|---|---:|---:|---|
| loss | 4.154654e-16 | 1e-12 | PASS |
| force history | 3.608551e-16 | 1e-12 | PASS |
| geometry gradients | 1.249182e-15 | 1e-12 | PASS |

| ranks | mode | slab sizes | return codes | rel loss | max rel force | max rel grad | AD/FD rel | halo calls/rank | result |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 3 | plain | [8, 8, 9] | [0, 0, 0] | 2.077e-16 | 2.199e-16 | 5.937e-16 | 8.586e-07 (2/4) | 6 | PASS |
| 3 | checkpoint | [8, 8, 9] | [0, 0, 0] | 2.077e-16 | 2.199e-16 | 5.937e-16 | n/a | 8 | PASS |
| 5 | plain | [5, 5, 5, 5, 5] | [0, 0, 0, 0, 0] | 2.077e-16 | 2.199e-16 | 8.923e-16 | n/a | 6 | PASS |
| 5 | checkpoint | [5, 5, 5, 5, 5] | [0, 0, 0, 0, 0] | 2.077e-16 | 2.199e-16 | 8.923e-16 | n/a | 8 | PASS |
| 7 | plain | [3, 4, 3, 4, 3, 4, 4] | [0, 0, 0, 0, 0, 0, 0] | 4.155e-16 | 3.609e-16 | 1.249e-15 | n/a | 6 | PASS |
| 7 | checkpoint | [3, 4, 3, 4, 3, 4, 4] | [0, 0, 0, 0, 0, 0, 0] | 4.155e-16 | 3.609e-16 | 1.249e-15 | n/a | 8 | PASS |

### Finite-difference cross-check

All four active parameters are reported to avoid selecting only the most favorable direction.
Two directions meet the predeclared `1e-6` limit; the two misses are retained as negative
evidence and do not affect the distributed-vs-single-process equivalence gate.

| parameter | AD gradient | central difference | relative error | 1e-6 gate |
|---|---:|---:|---:|---|
| r_over_l | -318.5315153663804 | -318.5318468498501 | 1.040661e-06 | MISS |
| l_over_d_mult | -17.95071032729192 | -17.95072818464405 | 9.947992e-07 | PASS |
| nose_len_mult | -0.710960765080526 | -0.7109601546382294 | 8.586160e-07 | PASS |
| stern_len_mult | -1.91903643298917 | -1.919046824884418 | 5.415163e-06 | MISS |

## Interpretation and limits

* Odd rank counts do not introduce a gradient or checkpointing defect at this scale.  The
  largest gradient discrepancy is 1.249182e-15, below the `1e-12` gate.
* Checkpointing changes the expected halo count from 6 to 8 but preserves the numerical
  result.  This is consistent with one extra forward halo per recomputed step.
* The finite-difference misses show that a single `1e-3` difference is not a universal
  high-accuracy oracle for every shape direction.  They are not hidden or used to relax the
  distributed equivalence tolerance.
* Scope is a small single-host loopback test.  Multi-node transport, larger grids, other
  collision forms, mixed precision, and performance scaling are not claimed.
* No physical field map is included: the measured quantities are software gradient and
  communication invariants, not a new physical flow solution.  The comparison table is the
  appropriate evidence for this backend verification task.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_1922_25_odd_rank_probe.py \
  --out docs/theme_adapp_1229_1922_25/theme_adapp_1229_1922_25_results.json \
  --markdown-out docs/theme_adapp_1229_1922_25/theme_adapp_1229_1922_25_results.table.md
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1229_1922_25_odd_rank_ad.py -q
```

The committed pytest run reported `10 passed`; the live 3-rank case is marked `slow` and
is included in that run.  The raw log records two optional-backend warnings.  The evidence JSON contains the raw per-rank records and
the validator's empty error list.

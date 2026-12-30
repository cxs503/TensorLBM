# Strict evidence audit for segment-checked differentiable LBM rollouts

## 1. Case and contract

The audited implementation is the segment-based gradient-checkpoint prototype in `examples/theme-adapp-1229-1538-45_ckpt_segment.py`. It checkpoints full K-step segments of a differentiable D3Q19 rollout and optionally returns post-stream probes from `probe_start`. The contract is that checkpoint replay must use each segment's own start index and that gradient evidence must compare full vectors, not only norms.

The numerical reference is the same discrete objective evaluated with plain autograd (`K=0`). This is an internal numerical control, not an experimental or engineering reference. The case uses a periodic `(19,3,4,5)` float64 population, 7 steps, and an objective containing the final state plus all requested probes.

## 2. Method

1. Capture each checkpoint segment with a forwarding shim and replay it after the rollout; compare the number of probes returned by each segment with the expected `[0,0,2]` for `K=2`, `probe_start=4`.
2. Evaluate 12 checkpoint cases: `K in {1,2,3,4}` crossed with `probe_start in {0,1,4}`. Compare loss, full initial-state gradient (relative L2), and scalar viscosity gradient against `K=0`.
3. Apply six predeclared norm-preserving mutations to a reference gradient: global sign, cyclic shift, adjacent swap, quarter-turn, reversal, and Householder reflection. Compare the historical norm-only gate with the strict full-vector gate.
4. Bind `results.json` to the implementation SHA-256 and reject semantic mutations of the evidence.

## 3. Results

### 3.1 Segment replay closure

| Phase | Expected probe counts | Observed probe counts | Early-segment drift |
|---|---|---|:---:|
| pre-fix | `[0, 0, 2]` | `[2, 2, 2]` | 3 |
| post-fix | `[0, 0, 2]` | `[0, 0, 2]` | 0 |

The pre-fix functions all replayed with the final loop value of `seg_start`; binding `seg_start` as a default argument removes the drift. This finding concerns replay semantics. The measured gradients below were already identical in the tested periodic case, so no gradient-error claim is made for this closure defect.

### 3.2 Norm-preserving mutation audit

| Mutation | Norm relative error | Old norm-only accepted | Strict full-vector accepted |
|---|---:|:---:|:---:|
| global-sign | 0.000e+00 | true | false |
| cyclic-shift | 1.403e-16 | true | false |
| adjacent-swap | 0.000e+00 | true | false |
| quarter-turn | 0.000e+00 | true | false |
| reverse | 1.403e-16 | true | false |
| householder | 0.000e+00 | true | false |

Old gate false accepts: **6/6**. Strict gate false accepts: **0/6**.

### 3.3 Full-gradient matrix

| K | probe_start | probes | loss rel. error | grad(f0) rel. L2 | grad(tau) rel. error |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 7 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 2 | 0 | 7 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 3 | 0 | 7 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 4 | 0 | 7 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1 | 1 | 6 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 2 | 1 | 6 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 3 | 1 | 6 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 4 | 1 | 6 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 1 | 4 | 3 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 2 | 4 | 3 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 3 | 4 | 3 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| 4 | 4 | 3 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

Maximum full-vector initial-state gradient relative L2 error: **0.000e+00** over 12 cases.

## 4. Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_adapp_1230_2032_49_ckpt_evidence.py
PYTHONPATH=src python3 benchmarks/theme_adapp_1230_2032_49_ckpt_evidence.py --check
PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1230_2032_49_ckpt_evidence.py -q
```

Raw evidence: `docs/evidence/theme_adapp_1230_2032_49/baseline.json` and `docs/evidence/theme_adapp_1230_2032_49/results.json`.

## 5. Limitations and interpretation

- The reference is an internal plain-autograd control; no experimental uncertainty or engineering acceptance threshold is available.
- The grid is deliberately small and periodic. No SUBOFF resistance accuracy, memory saving, or throughput claim is made.
- The closure defect is proven by captured replay counts. It was not shown to change gradients in the tested periodic operator.
- No figure is included because the complete evidence consists of scalar error tables and replay counts; a field plot would not add information.
- This is implementation evidence pending independent review, not an engineering validation.

## 6. Error judgment

All 12 full-vector comparisons have relative error `0.0` against the internal `K=0` control, below the predeclared `1e-12` gate. The six wrong-direction mutations have relative L2 error above that gate and are rejected. Because the reference is internal, the question "is the error below 3% versus an engineering reference?" is **not applicable**; no such reference was used.

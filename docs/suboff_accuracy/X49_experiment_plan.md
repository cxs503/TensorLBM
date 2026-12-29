# X49 experiment plan and result

## Decision

Should the archived LBM-SUBOFF-BENCH candidate verdict include the shared protocol
stationarity gate S1, and can the candidate be regenerated from raw artifacts
without changing any published C_T?

## Alternatives

- **A0 — numerical-only baseline:** retain the published M1 decision without S1.
- **A1 — fail-closed S1 (selected):** require every declared primary anchor to pass
  warmup, sampling-window, split-half/trend, and flow-through-block CI95 checks.
- **A2 — drop nonstationary anchors:** rejected because the frozen case forbids
  dropping or reselecting anchors after inspecting outputs.

## Hypothesis

Adding S1 will not change the current overall FAIL, all four archived runs will be
classified as not stationary, and independently recomputed post-warmup C_T values
will reproduce the published results.

## Metrics and unit of analysis

- Unit: one declared solver run; primary anchors are the decision units.
- C_T: post-warmup control-volume mean from raw `ct_time_series`.
- M1: `100 * (C_T_sim - C_T_ref) / C_T_ref`.
- Stationarity: warmup flow-throughs, window fraction, split-half drift, trend,
  full-flow-through block count, and block-based 95% confidence interval.
- Reproducibility: maximum relative difference and deterministic payload SHA-256.

## Baseline and control

- Published `results.json` and `verdict.json` are the numerical baseline.
- The existing X46 stationarity evidence is the stationarity control.
- The four raw solver artifacts are the only force-history inputs.

## Predeclared thresholds and stopping rule

- C_T relative difference versus published results: <= 1e-12.
- Stationarity-field relative difference versus X46: <= 1e-12.
- Numerical M1: <= 5% at >= 2 of 3 primary anchors.
- S1: all 3 primary anchors stationary; each requires warmup >= 2 flow-throughs,
  window >= 20%, split-half drift <= 2%, trend <= 1%, and CI95 <= 1% with >= 8
  full flow-through blocks.
- Any missing artifact, nonfinite value, step gap, or source mismatch stops the
  build with a nonzero exit code; no threshold is retuned after inspection.

## Variables and confounders

- Controlled: frozen case, raw artifacts, reference transcription, WSA, density,
  and published baseline.
- Changed: only the adjudication logic adds S1 and records the effective warmup
  boundary explicitly.
- Confounders: top-level `warmup_steps=0` conflicts with `window_start_steps=600`;
  the latter is used and the conflict is reported. G1/G2 are inherited rather than
  recomputed, so this experiment does not test those gates.

## Repetition rationale

This is a deterministic census of all four archived runs, not a statistical
sample. Two independent builds are compared to verify payload determinism.

## Environment and commands

Reviewed code identity: `cdc1e7c1686b837c8ac1caa49abd9b3ba0b2518e`.

```bash
python tools/suboff_accuracy/x49_bench_update.py
python tools/suboff_accuracy/x49_bench_update.py --check
PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x49_test_bench_update.py
```

No solver step or remote computation is used.

## Analysis

The analysis compares every recomputed field to its bound source, takes maxima of
relative differences, counts stationary and numerical-pass rows, and hashes the
canonical payloads. No outliers are excluded.

## Result

- 4/4 post-warmup C_T values reproduce the published primary values with maximum
  relative difference **0.0**.
- 4/4 stationarity records reproduce X46 with maximum relative difference **0.0**.
- 0/4 archived runs are stationary; 0/3 primary anchors are stationary.
- Numerical M1 passes: 0/3.
- Overall without S1: **FAIL**. Overall with S1: **FAIL**.
- The four warmup metadata conflicts are exposed and resolved to step 600.

The predeclared hypothesis is confirmed for the frozen artifacts. This supports
adding S1 as a fail-closed reporting gate; it does not support any physical
accuracy claim for the archived runs.

## Safety and resource limits

The tool reads repository files and writes only new X49 candidate artifacts under
`docs/suboff_accuracy/`. It does not modify published benchmark files, invoke a
solver, or consume remote compute.

## Interpretation limits

G1/G2 are inherited, no new field solution is produced, and the result is scoped to
the four archived artifacts. A future production integration should recompute or
explicitly revalidate G1/G2 and define how new runs obtain stationarity controls.

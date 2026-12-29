# X53 adversarial review

## Reviewed artifacts

- `tools/suboff_accuracy/x53_stationarity_audit.py`
- `tools/suboff_accuracy/x53_test_stationarity_audit.py`
- `docs/suboff_accuracy/X53_stationarity_audit.json`
- `docs/suboff_accuracy/X53_stationarity_audit.md`

Review type: executor self-review. It is not an independent review and does not establish physical CFD accuracy.

## Scope and checks performed

- Read the frozen stationarity contract and the X06/X46 implementations.
- Reconstructed the X06 execution path for warm-up, sampling, split-half drift, trend, block construction, interval calculation, and final boolean.
- Ran six deterministic synthetic cases: three preregistered X06 counterexamples, one positive control, and two negative controls.
- Recomputed all four archived benchmark series with X46 and X53 and compared eight fields per run.
- Ran the explicit X53 pytest file: 36 passed, 1 third-party deprecation warning.
- Ran the evidence builder and checker: `CHECK PASS`.
- Ran the strict site-information scan on every new repository file: all returned `[]`.

## Severity-ranked findings

### 1. High — X06 fails open when complete FTT blocks are unavailable

Evidence: `zero_ftt_blocks_equal_block_fallback` has 80 post-warm-up samples and a 100-step FTT, hence zero complete FTT blocks. X06 substitutes eight equal-duration blocks, obtains CI95 = 0.003%, and returns `stationary=true`. X53 returns `stationary=false` with reason `fewer_than_8_ftt_blocks`.

Reproduction: `PYTHONPATH=. python3 tools/suboff_accuracy/x53_stationarity_audit.py --selftest`.

Affected scope: any caller that treats the X06 boolean as protocol compliance rather than a diagnostic.

### 2. High — X06 omits the 20% sampling-window precondition

Evidence: `sample_window_below_20pct` retains 150 of 1000 steps after warm-up. X06 returns `stationary=true`; X53 reports `window_fraction=0.15` and rejects the series.

Affected scope: short post-warm-up windows can be accepted even though the frozen protocol forbids them.

### 3. High — X06 mixes seconds and steps in FTT block construction

Evidence: `nonunit_dt_ftt_block_aliasing` uses FTT = 10 s and dt = 2 s/step, so the protocol block length is 5 steps. X06 divides 80 steps by 10 and forms eight 10-step blocks, averaging opposite five-step blocks to zero and returning `stationary=true`. X53 forms sixteen 5-step FTT blocks, obtains CI95 = 2.751109170256007%, and returns `stationary=false`.

Affected scope: callers using a non-unit physical time step can receive a false positive.

### 4. Medium — equal-duration fallback changes the declared estimator

The X06 fallback is not merely a missing-data note: it changes the confidence-interval estimator from FTT-block means to equal-duration block means. The frozen protocol requires FTT blocks and says to report未定常 when the interval cannot be formed.

### 5. Low — legacy scalar types complicate JSON evidence

X06 returns NumPy scalar booleans and floats. X53 normalizes them before serialization. This is an integration defect, not a stationarity-contract defect.

### 6. Note — X46 is fail-closed for the archived benchmark directory

X46 already checks the window fraction, requires FTT blocks, and rejects all four archived series. X53 agrees with X46 on all four runs and all compared fields; the maximum numeric relative difference is 0.0.

## Checks not run

- No solver steps, field solution, C_T computation, or remote job.
- No full-repository pytest collection.
- No external or independent human/model review.
- No experimental validation of the stationarity estimator itself.

## Overstated claims

No physical-accuracy claim is made. The benchmark result is implementation agreement on archived series, not new validation evidence. The synthetic positive control establishes only that the implemented contract can pass a constructed stationary series.

## Disposition and remediation

- X53 tool and evidence: approve with notes, pending independent review.
- X06: request changes before reuse as a protocol-compliance gate. A separate authorized change should add the 20% window check, require at least eight complete FTT blocks without equal-block fallback, and convert FTT seconds to steps before partitioning.
- Until that change is merged, callers should use X53 or X46 for fail-closed decisions.

# X245 — X207 fast-path GEMM evidence and routing audit

## 1. Case and question

The target is the X207 claim that shape support proves the production worker used the small-K kernel rather than a torch fallback. The audited micro-case is the production bare-hull fast path at L=20, 50 measured steps, Re=1000, u_in=0.06, eps=0.5, P=1 and two threads per worker. This is an operator/evidence audit, not a main-anchor resistance prediction.

## 2. Method

1. Re-run the X207 raw torch and small-k arms and independently recompute force, final-population and C_T equivalence.
2. Reuse the checked-in worker provenance probe to capture dispatcher and native-kernel events in fresh spawned workers.
3. Classify the actual route from raw events: `torch`, `smallk`, `smallk+torch`, `smallk_with_failures` or `torch_fallback`.
4. Apply 12 predeclared single-concept mutations to the X207 raw-record faithfulness gate and require the X245 strict gate to reject all of them while retaining six legal controls.
5. Bind source hashes, raw event counts, numerical metrics and mutation summaries in one fail-closed JSON bundle.

## 3. Results

| Quantity | Observed | Interpretation |
|---|---:|---|
| Force-history max relative difference | 0.000e+00 | numerical equivalence retained |
| Final-population max relative difference | 0.000e+00 | numerical equivalence retained |
| Last C_T relative difference | 0.000e+00 | normalization-equivalent; not a physical accuracy claim |
| small-k dispatcher attempts | 100 | two collision products per step |
| Native kernel launches | 50 | packed product enters the native kernel |
| Torch fallback dispatches | 50 | shape support does not imply native execution |
| Actual small-k route | `smallk+torch` | mixed route, not pure small-K |
| X207 old-gate false accepts | 12/12 | raw-record gate fails open |
| X245 strict rejections | 12/12 | all predeclared mutations rejected |
| Legal controls accepted | 6/6 | canonical semantics retained |

The instrumented events show the `(4,19)` product falling back while the `(19,29)` packed product enters the native kernel. The existing X207 artifact contains no dispatcher/native/fallback counts. Its `_install_smallk_counter` function is defined but never called, and `_SMALLK_COUNTER` is absent from the artifact. Therefore the statement that the worker used small-K “rather than torch fallback” is overstated; the correct route is `smallk+torch`.

## 4. Severity-ranked findings

- **HIGH — routing claim not supported by the artifact.** Shape support is checked in the parent process, but the worker dispatcher may reject a product for storage aliasing. Raw worker events show 50 native launches and 50 fallbacks. Remediation: require a per-worker routing witness and report the mixed route.
- **HIGH — dead instrumentation.** `_install_smallk_counter` is never invoked and the counter is not serialized. Remediation: remove the dead witness or replace it with shared/raw-event evidence that survives spawned workers.
- **HIGH — raw-record gate false accepts.** The old gate checks only the first arm's geometry and force plus positive timing; it accepts all 12 predeclared second-arm, parity, finite-value, step-grid, state and normalization mutations. Remediation: adopt the X245 strict raw-record contract.
- **MEDIUM — case and state binding incomplete.** The old gate does not bind L/Re/u_in/step count, force-step alignment, final populations, backend labels or normalization parity. Remediation: validate both arms before computing equivalence.

## 5. Error judgment and limitations

The numerical equivalence metrics are zero in this micro-case and below the predeclared `1e-6` threshold; they are also below 3%. This answers only whether the two dispatch configurations agree here. It does not answer main-anchor C_T accuracy, stationarity, grid convergence or engineering acceptance. Both arms are **未定常** by the frozen stationarity protocol because warmup is zero and the run is far shorter than five flow-throughs. The previously committed provenance JSON was not reused because its subject hash no longer matches the current sources; X245 generated fresh raw events with the same probe implementation. No field cloud is included because this is an evidence/routing audit; the relevant comparison is the dispatch/native/fallback accounting and force-history equivalence.

## 6. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x245_x207_fastpath_evidence_audit.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x245_x207_fastpath_evidence_audit.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x245_test_x207_fastpath_evidence_audit.py
```

Disposition: **REQUEST_CHANGES_TO_X207_ROUTING_CLAIM**. The numerical equivalence result may be retained only with the mixed-route qualification. Status: implementation complete, pending independent verification.

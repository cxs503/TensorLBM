# Strict provenance audit: full-SUBOFF BF16 long-horizon evidence

## 1. Case and reference qualification

The audited artifact is the archived FP64-forward SUBOFF bare-hull AD chain at L=8, Re=1000, with FP64, FP32, and BF16 backward arms at 40/80/160/320 steps. The FP64 AD chain is the numerical reference; central finite difference at 40 and 160 steps is an independent derivative check. Neither reference is towing-tank data, and no SUBOFF C_T accuracy or engineering-usability claim is made.

## 2. Method

The audit independently recomputes every gradient relative-L2 value, FD gradient, summary metric, and gate with NumPy float64 norms. It then validates a bundle that pins the archived payload file, canonical payload object, 13 checker/solver/test source files, 5 sidecars, the one-thread contract, and the audit environment. 12 predeclared mutations compare the old payload-only checker with the strict bundle gate.

## 3. Results

- Old checker false accepts: 12/12.
- Strict gate false accepts: 0/12.
- Legal controls accepted: 4/4.
- Independent recomputation maximum absolute difference: 8.882e-16 across 88 comparisons.

| mutation | old accept | strict accept | strict rejection reason |
|---|:---:|:---:|---|
| all_threads_2 | True | False | strict evidence contract requires exactly one intra-op thread |
| all_threads_8 | True | False | strict evidence contract requires exactly one intra-op thread |
| tool_source_rollforward | True | False | archived checker source hash mismatch |
| solver_source_drift | True | False | source provenance map mismatch |
| evidence_hash_drift | True | False | payload file hash is not pinned |
| verification_hash_drift | True | False | sidecar provenance map mismatch |
| repeat_gradient_coordinated | True | False | payload object hash mismatch |
| fd_loss_coordinated | True | False | payload object hash mismatch |
| forward_loss_coordinated | True | False | payload object hash mismatch |
| duplicate_pass_key | True | False | duplicate JSON key: pass |
| audit_environment_drift | True | False | audit environment does not match its pinned sidecar |
| overstated_acceptance | True | False | engineering acceptance must remain false |

### Archived numerical deviations

| quantity | value | reference qualification | <3%? |
|---|---:|---|:---:|
| max FP32 gradient rel L2 | 1.687626e-07 | vs archived FP64 AD | yes |
| max BF16 gradient rel L2 | 2.192499e-02 | vs archived FP64 AD | yes |
| max FP64 AD vs central FD rel L2 | 3.831729e-07 | discrete directional derivative check | yes |
| max BF16 per-parameter rel error | 1.846162e-01 | vs archived FP64 AD | no |

The worst per-parameter value is `nose_len_mult` at 320 steps. The vector-level BF16 envelope is below 3%, but the 18.46% per-parameter deviation exceeds the 15% unacceptable-error threshold for unconstrained parameter optimization.

## 4. Figure

![BF16 error curves and mutation acceptance](theme-adapp-1230-1335-01_audit.png)

The left panel replots the archived real error curves; the right panel shows the old and strict mutation acceptance counts. No new flow field was computed in this evidence audit, so a field cloud map is not applicable.

## 5. Notes and limitations

- The original run did not record Python, Torch, or NumPy versions. The bundled environment is the audit environment only.
- The old checker's `source_sha256` covers only itself; the strict bundle pins the direct numerical dependency chain.
- The audit did not rerun the solver, compare against experiments, study mesh convergence, or perform independent-model verification.
- The same executor performed this audit; independent review remains pending.

## 6. Disposition

All predeclared audit criteria met: `True`. Disposition: `request_changes_for_provenance_use; strict_bundle_gate_accepts_the_archived_vector_envelope_with_notes`. This is an evidence-integrity result, not an engineering acceptance result.

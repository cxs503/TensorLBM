# T10 residual provenance audit: 20/40-step BF16 gradient evidence

## 1. Case introduction and reference qualification

The audited artifact is the archived FP64-forward SUBOFF bare-hull AD chain at L=12 (25x25x72 cells), Re=1000, u_in=0.06, with FP64, FP32, and BF16 backward arms at 20 and 40 steps. The FP64 AD gradient is the numerical reference. The central finite-difference gradients are a discrete derivative check, but the 16 plus/minus perturbed losses were not archived. No towing-tank C_T reference is part of this audit.

## 2. Method

The cumulative gate first runs the arithmetic-only strict verifier, then independently recomputes all six relative-L2 values and eight gates with a separate `math.hypot` implementation. It binds the exact payload file, canonical payload object, 17 numerical/checker/test source files, and the audit-environment sidecar. Twelve predeclared mutations compare the old payload-only acceptance path with the cumulative gate; four serialization/map-order controls test semantic invariance.

## 3. Results

- Old strict-gate semantic false accepts: 8/8.
- Old strict-gate total false accepts including metadata blind spots: 12/12.
- Cumulative-gate mutation rejections: 12/12.
- Legal controls accepted: 4/4.
- Independent recomputation maximum absolute difference: 1.323e-23 across 6 comparisons.
- Canonical engineering eligibility: `false`.

| mutation | class | old accept | cumulative accept | cumulative rejection reason |
|---|---|:---:|:---:|---|
| all_gradient_scale | semantic | true | false | EvidenceError: payload object hash mismatch |
| all_loss_offset | semantic | true | false | EvidenceError: payload object hash mismatch |
| fd_gradient_scale | semantic | true | false | EvidenceError: payload object hash mismatch |
| gradient_translation | semantic | true | false | EvidenceError: payload object hash mismatch |
| bf16_gradient_rounding | semantic | true | false | EvidenceError: payload object hash mismatch |
| fp32_gradient_rounding | semantic | true | false | EvidenceError: payload object hash mismatch |
| fd_gradient_rounding | semantic | true | false | EvidenceError: payload object hash mismatch |
| loss_tolerance_drift | semantic | true | false | EvidenceError: payload object hash mismatch |
| source_hash_drift | metadata | true | false | EvidenceError: source provenance map mismatch |
| payload_object_hash_drift | metadata | true | false | EvidenceError: payload object hash is not pinned |
| fd_raw_losses_overclaim | metadata | true | false | EvidenceError: FD raw-loss completeness declaration mismatch |
| engineering_acceptance_overclaim | metadata | true | false | EvidenceError: engineering acceptance must remain false |

### Archived numerical deviations

| quantity | value | reference qualification | <3%? |
|---|---:|---|:---:|
| max FP32 gradient rel L2 | 1.166191e-07 | archived FP64 AD | yes |
| max BF16 gradient rel L2 | 4.237443e-03 | archived FP64 AD | yes |
| max FP64 AD vs final FD rel L2 | 6.685404e-07 | final FD gradients only; raw losses withheld | arithmetic yes; provenance incomplete |
| SUBOFF C_T vs experiment | not run | no experimental reference in this audit | not assessable |

## 4. Figure

![Archived T10 error curves and mutation acceptance](audit.png)

The left panel replots the archived real FP32/BF16 relative-L2 errors against the FP64 AD reference. The right panel shows old and cumulative mutation acceptance counts. No new flow field was computed, so a field cloud map is not applicable to this evidence-integrity audit.

## 5. Notes and limitations

- This audit was executed by the same executor and is not independent-model engineering verification. Source hashes bind code identity, not the original unrecorded software environment.
- The original T10 rollout did not record language or library versions; the bundled environment is the audit environment only.
- The 16 FD perturbed losses are withheld, so FD derivative provenance cannot be independently reconstructed from the archived artifact.
- No solver rerun, experimental comparison, mesh-convergence study, or independent-model engineering verification was performed.
- This audit does not replace professional review or sign-off for safety-related marine engineering.

## 6. Disposition

All predeclared audit criteria met: `true`. Disposition: `request_changes_for_provenance_use; cumulative_gate_accepts_the_pinned_arithmetic_bundle_but_keeps_engineering_eligibility_closed`. The pinned arithmetic bundle is accepted for evidence integrity only; engineering eligibility remains closed pending raw FD losses and independent verification.

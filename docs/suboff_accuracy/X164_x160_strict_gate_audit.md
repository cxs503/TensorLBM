# X164 — adversarial audit of the X160 strict gate for X158

## 1. Case and contract

The target is the committed X160 audit gate for the X158 S0-A5 artifact. The frozen contract requires a lane/target-qualified preregistration, reproducible evidence, and stationarity computed on the declared post-warmup window. No solver is run.

## 2. Method

The audit reconstructs the X160 execution path, reproduces its committed evidence check, applies five single-field preregistration mutations in temporary archives, regenerates evidence through the real X160 writer, and compares X160 with the X164 semantic gate. A separate artifact probe keeps warmup=600 but supplies full-series stationarity. Legal controls vary only ordering, harmless metadata, or the corrected sampling window.

## 3. Results

- X160 `--check-evidence`: rc **1**; prereg hash match **false**.
- X160 false accepts: **6/6**.
- X164 strict rejections: **6/6**.
- X164 legal controls accepted: **4/4**.

| mutation | X160 accepted | X164 rejected | X164 first error |
|---|---:|---:|---|
| `prereg_wrong_lane` | true | true | preregistration lane must be X160 |
| `prereg_wrong_kind_target` | true | true | preregistration kind must be audit |
| `prereg_empty_hypothesis` | true | true | preregistration hypothesis must explicitly concern X158 |
| `prereg_missing_prediction_fields` | true | true | preregistration predicted_sign must be non-empty text |
| `prereg_non_utc_created_at` | true | true | preregistration created_at must be UTC |
| `warmup_600_full_series_stationarity` | true | true | result.drag_stationarity.sample_count must be the recomputed integer |

| legal control | X164 accepted |
|---|---:|
| `repaired_prereg_regenerated_evidence` | true |
| `prereg_key_reorder` | true |
| `prereg_extra_metadata` | true |
| `window_repaired_artifact_metadata` | true |

The stationarity probe declares warmup `600` but supplies `1200` samples from a `1200`-sample series.

## 4. Severity-ranked findings

### X164-F1 — high

X160 committed evidence is stale: --check-evidence returns rc=1 because the recorded preregistration hash differs from the current file.

Remediation: Regenerate evidence only after freezing and semantically validating the preregistration.

### X164-F2 — high

X160 binds only the preregistration file hash. After evidence regeneration, wrong lane, wrong audit target, empty hypothesis, missing prediction fields, and non-UTC timestamps are all accepted.

Remediation: Validate lane, kind, target, target commit, prediction fields, manifests, thresholds, and UTC time before reproduction.

### X164-F3 — high

X160 validates stationarity against the full 1200-sample series while accepting warmup_steps=600. The declared post-warmup window has 600 samples, so the accepted summary is not the summary of the declared sampling window.

Remediation: Recompute and compare stationarity on rows[max(window_start,warmup):] and require at least 20% of the series.

## 5. Limitations and checks not run

- No solver step, new force history, remote job, GPU job, grid study, or experimental-anchor comparison was performed.
- No concurrency, permission, rollback, resource-exhaustion, full-repository, different-model, or human review was performed.
- The audit proves evidence-gate defects only; it does not establish physical C_T accuracy or engineering acceptance.

## 6. Error judgment and disposition

No experimental C_T baseline is used. The answer to whether physical error is below 3% is not evaluated; this audit tests evidence-contract rejection and legal-control acceptance only.

**REQUEST_CHANGES to X160 preregistration semantics and stationarity-window binding before reuse in SP1; pending independent review. Status: 待独立复核.**

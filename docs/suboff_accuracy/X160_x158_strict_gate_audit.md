# X160 — adversarial audit of the X158 strict artifact and evidence gate

## Scope and independence

Target: `tools/suboff_accuracy/x158_x156_repair_audit.py` at `36cef0380f6886be3e9cc5ceec9d889445ac4bd5`.
The review reconstructs the X158 validation path from source and mutates one evidence-contract field at a time. The executor shares the author's model family; independence is limited to separate implementation and raw-artifact replay.

No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.

## Predeclared mutations

- X158 false accepts: `13/13`.
- X160 strict rejections: `13/13`.
- Legal controls accepted: `4/4`.

| mutation | X158 accepted | X160 rejected | first X160 error |
|---|---:|---:|---|
| `window_start_negative` | true | true | benchmark_meta.window_start_steps must be an integer within the series |
| `window_start_bool` | true | true | benchmark_meta.window_start_steps must be an integer within the series |
| `window_start_float` | true | true | benchmark_meta.window_start_steps must be an integer within the series |
| `window_start_after_last` | true | true | benchmark_meta.window_start_steps must be an integer within the series |
| `missing_window_start` | true | true | benchmark_meta.window_start_steps must be an integer within the series |
| `warmup_window_conflict` | true | true | benchmark_meta.warmup_steps conflicts with window_start_steps |
| `missing_meta_total_steps` | true | true | benchmark_meta.total_steps is required and must match the merged series |
| `missing_meta_n_series_samples` | true | true | benchmark_meta.n_series_samples is required and must match the merged series |
| `wrong_re_anchor` | true | true | benchmark_meta.re_anchor does not match the qualified results row |
| `wrong_config_reynolds` | true | true | configuration.reynolds does not match the qualified anchor Reynolds number |
| `effective_sample_count_float_to_int` | true | true | result.drag_stationarity.effective_sample_count must be the recomputed float |
| `results_anchor_mismatch` | true | true | results.json S0-A5 anchor does not match case.json A5 |
| `no_git_source_commit` | true | true | null source_commit |

## Legal controls

| control | X160 accepted |
|---|---:|
| `normalized_reference_qualified_control` | true |
| `harmless_top_level_metadata` | true |
| `harmless_series_row_metadata` | true |
| `harmless_configuration_metadata` | true |

## Protocol diagnostics

- Eligible under the frozen stationarity preconditions: `false`.
- Warmup: `600` steps = `0.45` flow-through times.
- Sampling fraction: `0.5`; complete flow-through blocks: `0`.
- Half-mean drift: `90.8226%`; trend: `170.204%`; CI95 half width: `62.0501%`.
These diagnostics are not used to claim physical acceptance.

## Severity-ranked findings

### X160-F1 — high

X158 does not validate window_start_steps type/range/presence or warmup consistency; five window mutations and one conflict mutation are false-accepted.

Remediation: Require strict integer window_start_steps within the series and require benchmark/configuration warmup metadata to agree.

### X160-F2 — high

X158 does not bind the results row anchor to case.json and does not bind meta/configuration Reynolds numbers to the qualified anchor; three coherent identity mutations are false-accepted.

Remediation: Cross-bind case anchor, results anchor/source/role, meta anchor fields, and configuration Reynolds numbers before accepting the summary.

### X160-F3 — medium

X158 treats optional count metadata as optional and accepts int/float coercion for effective_sample_count; three type/presence mutations are false-accepted.

Remediation: Require count metadata and enforce strict JSON types for every recomputed stationarity field.

### X160-F4 — high

X158 evidence reproduction accepts null source_commit values in a no-Git archive, so the evidence check can pass without commit provenance.

Remediation: Require 40-character hexadecimal source commits and 64-character SHA-256 digests before comparing evidence.

## Error judgment

No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are predeclared mutation rejection, legal-control acceptance, and strict evidence provenance.

## Limitations and checks not run

- No solver step, new force history, remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.
- No physical C_T accuracy or engineering acceptance is claimed; protocol_eligibility is diagnostic only.
- No different-model or human independent review was performed.

## Overstated claims

- The 13 mutations are a predeclared adversarial sample, not a proof that all possible evidence attacks are covered.
- A strict evidence gate does not establish physical accuracy or engineering acceptance.

## Disposition

**Request changes** to the X158 warmup, identity, type, and provenance contracts. Status: **待独立复核**.

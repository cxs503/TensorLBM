# T14 residual evidence semantic audit

- Baseline ref: `54f53b9c2367e33ffbb484c454bcc42dc54a628e`
- Current commit: `e27dd35bc203c30ba3be10c60a174cb045d7364d`
- Baseline false passes: 16/16
- Current rejected: 16/16
- Canonical controls: 6/6
- Provenance pin: `True`
- Audit ok: `True`

## Severity-ranked findings

| severity | mutation | baseline | current | expected code present |
|---|---|---|---|---|
| HIGH | checks_ok_coherent_tamper | accepted | rejected | True |
| HIGH | cherry_pick_counted_round | accepted | rejected | True |
| HIGH | hide_ineligible_round | accepted | rejected | True |
| HIGH | per_class_count_coherent_tamper | accepted | rejected | True |
| HIGH | steady_aggregate_tamper | accepted | rejected | True |
| HIGH | waste_component_coherent_tamper | accepted | rejected | True |
| MEDIUM | float_rc | accepted | rejected | True |
| MEDIUM | forge_excluded_count | accepted | rejected | True |
| MEDIUM | forge_excluded_list | accepted | rejected | True |
| MEDIUM | future_batch_timestamp | accepted | rejected | True |
| MEDIUM | idle_slot_out_of_range | accepted | rejected | True |
| MEDIUM | naive_generated_timestamp | accepted | rejected | True |
| MEDIUM | node_affinity_tamper | accepted | rejected | True |
| MEDIUM | plan_count_tamper | accepted | rejected | True |
| MEDIUM | speedup_identity_tamper | accepted | rejected | True |
| MEDIUM | steady_round_out_of_range | accepted | rejected | True |

## Scope and limitations

- The baseline is loaded from the exact Git ref; the current gate is loaded from the working tree and bound by SHA-256.
- All mutations are applied to deep copies of real archived evidence; a crash is never counted as a rejection.
- The audit does not rerun the remote workload or claim independent engineering acceptance.
- Disposition: request changes for the baseline contract; the current strict gate remediates all predeclared cases. Independent review remains pending.

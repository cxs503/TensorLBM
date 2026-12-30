# X233 — residual reference source-binding audit of X228

## Scope

Static audit of the X228 reference-value/source contract. No solver was run.

## Results

- X228 false accepts: **12/12**.
- X233 rejections: **12/12**.
- X233 legal controls accepted: **11/11**.
- Production speed-free source: X228 accepted=`True`, X233 rejected=`True`.
- Prior X228 mutations rejected: **12/12**.

| Mutation | X228 accepted | X233 accepted | X233 reason |
|---|---:|---:|---|
| bare_wrong_speed_10kn | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_missing_speed | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_multiple_speeds | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_wrong_speed_unit | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_wrong_resistance | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_contradictory_aff8_hyphen | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_contradictory_configuration_hyphen | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_wrong_wetted_area | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_production_speed_free_source | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| bare_value_source_swapped | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| full_wrong_speed | True | False | reference_source is not the canonical source for the matched Table 14 anchor |
| full_contradictory_aff1 | True | False | reference_source is not the canonical source for the matched Table 14 anchor |

## Legal controls

| Control | Family | X233 accepted |
|---|---|---:|
| bare_table14_5.92kn | bare_table14 | True |
| bare_table14_10kn | bare_table14 | True |
| bare_table14_11.84kn | bare_table14 | True |
| bare_table14_13.92kn | bare_table14 | True |
| bare_table14_16kn | bare_table14 | True |
| bare_table14_17.99kn | bare_table14 | True |
| bare_diagnostic_zero_1 | bare_diagnostic | True |
| bare_diagnostic_zero_2 | bare_diagnostic | True |
| full_locked_default | full | True |
| full_table14_5.93kn | full | True |
| full_table14_10kn | full | True |

## Findings

- X228 accepts source speed/unit/resistance/wetted-area claims that are not bound to the matched C_T anchor.
- X228 accepts contradictory AFF-8/configuration-8 provenance when hyphenated markers bypass its lexical denylist.
- The production driver's current speed-free source is accepted by X228 but cannot bind C_T to a Table 14 speed.
- X233 requires the canonical anchor-derived source string and preserves all X228 legal controls.

## Limitations

- Static contract audit only; no solver step or physical C_T accuracy is evaluated.
- The strict gate is intentionally canonical and rejects the current speed-free production provenance.
- Same executor implemented and tested the audit; independent review is pending.

Disposition: **REQUEST_CHANGES_TO_X228_SOURCE_BINDING_BEFORE_REUSE**.

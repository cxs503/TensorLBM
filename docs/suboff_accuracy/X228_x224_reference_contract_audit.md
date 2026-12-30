# X228 — residual X224 bare-hull reference/source contract audit

## Scope

X224 rejects the inherited AFF-8 value for a bare hull, but its validator
does not bind positive `ct_reference` values to the Table 14
configuration-1 registry and does not validate `reference_source`.
X228 recomputes the registry from dimensional Table 14 rows and applies
a fail-closed value/source contract. No solver step or remote job is used.

## Result

- X224 false accepts: **10/12**.
- X228 mutation rejections: **12/12**.
- X228 legal-control accepts: **11/11** (6 Table 14 AFF-1, 2 diagnostic, 3 FULL).

## Mutation matrix

| case | X224 | X228 | rejection evidence |
|---|---:|---:|---|
| arbitrary_positive_0p001 | accept | reject | positive bare-hull C_T is not an exact Table 14 configuration-1 value |
| arbitrary_positive_1p0 | accept | reject | positive bare-hull C_T is not an exact Table 14 configuration-1 value |
| near_aff8_outside_x224_band | accept | reject | positive bare-hull C_T is not an exact Table 14 configuration-1 value |
| bool_true_reference | accept | reject | ct_reference must be a real number, not bool |
| zero_with_default_aff8_source | accept | reject | zero reference requires explicit diagnostic/disabled provenance |
| exact_aff1_with_default_aff8_source | accept | reject | positive bare-hull source must identify Table 14 configuration 1/AFF-1 |
| exact_aff1_with_empty_source | accept | reject | reference_source must be a non-empty string |
| exact_aff1_with_aff8_source | accept | reject | positive bare-hull source must identify Table 14 configuration 1/AFF-1 |
| exact_aff1_with_nonstring_source | accept | reject | reference_source must be a non-empty string |
| exact_aff1_with_ambiguous_source | accept | reject | bare-hull source contains AFF-8/configuration-8 provenance |
| nan_reference | reject | reject | X224 base configuration validation rejected the configuration; ct_reference must be finite and non-negative |
| negative_reference | reject | reject | X224 base configuration validation rejected the configuration; ct_reference must be finite and non-negative |

## Reference qualification

Positive bare-hull references must exactly equal a C_T recomputed
from the in-repo Liu & Huang (1998) Table 14 configuration-1 rows:

| speed (kn) | C_T |
|---:|---:|
| 5.92 | 0.0031420662705313055 |
| 10 | 0.0030515568154928377 |
| 11.84 | 0.0029919732879286941 |
| 13.92 | 0.0029358009426130047 |
| 16 | 0.002839277854784621 |
| 17.99 | 0.0027134246929704847 |

The source must identify Table 14 configuration 1/AFF-1 and must
not contain AFF-8/configuration-8 provenance. Zero is accepted only
with explicit diagnostic/disabled provenance. FULL controls retain
the locked AFF-8 default or exact Table 14 configuration-8 values.

## Limitations

- This is a static contract audit, not a resistance validation.
- No physical field, stationarity, grid convergence, or engineering
  acceptance claim is made.
- The executor does not self-approve; independent review is pending.

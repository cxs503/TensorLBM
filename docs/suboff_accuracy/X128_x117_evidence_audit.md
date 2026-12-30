# X128 — adversarial audit of X117 evidence comparators

Generated UTC: 2026-12-30T01:19:00.374742+00:00

## Scope and method

Static adversarial audit of X117 evidence comparators; 0 solver steps, 0 remote jobs, no C_T accuracy claim

Copy the real payload, mutate one leaf or inject one duplicate key, then compare X117 check_payload/json.loads or leaf compare_metrics against the X128 recursive type-sensitive comparator and strict loader

The strict comparator treats booleans, nulls, strings, numbers, objects, and arrays as distinct JSON kinds. Integer and floating-point values may compare numerically when finite and within the frozen tolerance. The strict loader rejects duplicate keys and non-finite constants.

## Results

| metric | value |
|---|---:|
| mutations | 19 |
| X117 false accepts | 14 |
| X117 rejections | 5 |
| preregistered predicted false accepts | 15 |
| magnitude delta | -1 |
| X128 strict rejections | 19 |
| X128 strict false accepts | 0 |
| legal controls passed | 8/8 |
| real-payload strict mismatches | 0 |
| core acceptance | True |

## Mutation evidence

| mutation | class | old entrypoint | old accepted | strict rejected | expectation matched |
|---|---|---|---|:---:|:---:|
| summary_zero_int_to_false | bool_number | check_payload | True | True | True |
| summary_zero_float_to_false | bool_number | check_payload | True | True | True |
| summary_true_to_int | bool_number | check_payload | True | True | True |
| summary_true_to_float | bool_number | check_payload | True | True | True |
| stationary_false_to_int | bool_number | check_payload | True | True | True |
| stationary_false_to_float | bool_number | check_payload | True | True | True |
| nested_list_true_to_int | nested_bool_number | check_payload | True | True | True |
| nested_list_false_to_int | nested_bool_number | check_payload | True | True | True |
| nested_dict_true_to_int | nested_bool_number | check_payload | True | True | True |
| numeric_to_string_same | numeric_string | compare_metrics | True | True | True |
| numeric_ratio_to_string_same | numeric_string | compare_metrics | True | True | True |
| tiny_float_to_false | bool_number_abs_tol | compare_metrics | False | True | True |
| duplicate_same_key | duplicate_key | json_loads_check_payload | True | True | True |
| duplicate_shadow_key | duplicate_key | json_loads_check_payload | True | True | True |
| duplicate_nested_key | duplicate_key | json_loads_check_payload | True | True | True |
| extra_key_negative_control | extra_key | check_payload | False | True | True |
| missing_key_negative_control | missing_key | check_payload | False | True | True |
| null_to_false_negative_control | null_bool | check_payload | False | True | True |
| list_to_dict_negative_control | container_type | check_payload | False | True | True |

## Severity-ranked findings

- **MEDIUM** — Python equality accepts bool/number substitutions: Nested bool-to-int and int/float-to-bool mutations pass X117 check_payload because Python compares True == 1 and False == 0.
- **MEDIUM** — Leaf compare_metrics accepts numeric strings: Exact numeric strings are converted with float() and pass the legacy leaf comparator.
- **LOW** — Default JSON loading accepts duplicate keys: Same-key and shadowed duplicate-key documents parse to the expected final value and pass X117 check_payload.
- **INFO** — One predeclared magnitude prediction was not reproduced: The tiny-float-to-False leaf mutation is rejected because X117 compare_metrics also applies its final max_relative gate; observed old false accepts are 14 rather than 15.

## Checks and limitations

- X128 reimplements the strict comparator without calling X117 metric code; X117 is imported only to reproduce legacy acceptance. This is an independent implementation, not an external reviewer signature.
- The audit changes no X117 source or test assertion.
- The strict gate is a reference implementation and repair proposal; caller migration requires separate review.
- Not run: No flow-solver step or field output.
- Not run: No remote or GPU job.
- Not run: No stationarity or experimental C_T assessment.
- Not run: No external reviewer sign-off.
- Not run: No concurrent-writer or filesystem fault injection.

## Disposition

Request changes to X117 evidence comparison before treating --check as a type-sensitive reproducibility gate. The real X117 payload passes the X128 strict gate; physical drag accuracy remains untested.

Status: pending independent review.

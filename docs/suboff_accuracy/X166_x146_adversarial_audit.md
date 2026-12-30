# X166 — adversarial audit of X146 inlet-profile sensitivity evidence

## Scope and reviewed artifacts

- Reviewed run-code commit: `37471c7e4ac3e3d47ca923177dac6c0a02f28b3f`.
- Reviewed evidence commit: `231b2fdd07234c53eb0f68cfb57a1f9930924e47`.
- Target: 10 archived runs, 600 post-warmup C_T samples, 4 profile comparisons, and 2 baseline repeats.
- No solver step, remote job, GPU job, or new physical C_T result was produced.

## Independent method

The audit recomputes means, absolute forces, stationarity fields, profile comparisons, repeat identities, and adjudication directly from the archived JSON without calling the X146 validator. It then applies 18 predeclared single-defect mutations to both the X146 validator and the X166 strict validator. Finally, it compares the X146 trend metric with the X59 protocol implementation on the same post-warmup sequences.

## Results

| quantity | independent result |
|---|---:|
| runs recomputed | 10/10 |
| profile comparisons recomputed | 4/4 |
| baseline repeats bitwise identical | 2/2 |
| max run-mean absolute delta | 0 |
| max absolute-force delta | 0 |
| max stationarity-field absolute delta | 0 |
| max comparison absolute delta | 0 |
| X146 false accepts | 18/18 |
| X166 strict rejections | 18/18 |
| X166 legal-control accepts | 3/3 |
| max X146/X59 trend relative difference | 10.3620599398% |
| stationarity classification changes | 0/10 |

### Mutation results

| mutation | X146 accepted | X166 accepted |
|---|---:|:|
| run_id | true | false |
| Re | true | false |
| resolved_Re | true | false |
| Ma | true | false |
| collision | true | false |
| wall_treatment | true | false |
| reference_area | true | false |
| denominator_force | true | false |
| ct_normalization | true | false |
| source_commit | true | false |
| date | true | false |
| timing | true | false |
| field_midplane | true | false |
| prereg_metadata | true | false |
| adjudication_interpretation | true | false |
| top_level_extra | true | false |
| baseline_extra | true | false |
| stationarity_extra | true | false |

### Trend comparison

| run | X146 trend % | X59 trend % | relative difference | classification changed |
|---|---:|---:|---:|---:|
| x146_L20_production | 7.80432939175 | 7.425180133 | 5.1062634436% | false |
| x146_L20_uniform | 4.4537976065 | 4.28801905946 | 3.8660869914% | false |
| x146_L20_parabolic | 20.9254071038 | 23.3443641049 | 10.3620599398% | false |
| x146_L20_power7 | 0.850094743768 | 0.844156812037 | 0.703415721603% | false |
| x146_L20_production_repeat | 7.80432939175 | 7.425180133 | 5.1062634436% | false |
| x146_L30_production | 19.3997776034 | 21.1273977806 | 8.17715553549% | false |
| x146_L30_uniform | 19.2015021376 | 20.9064450689 | 8.15510683743% | false |
| x146_L30_parabolic | 52.6249644688 | 51.1403090395 | 2.90310218526% | false |
| x146_L30_power7 | 27.8018302482 | 29.5103283613 | 5.78949204551% | false |
| x146_L30_production_repeat | 19.3997776034 | 21.1273977806 | 8.17715553549% | false |

## Severity-ranked findings

### X166-F1 — HIGH — X146 evidence gate is fail-open for all 18 predeclared mutations

Evidence: `1c6497a37ca4c00642bbe44e341c31f7d68742f2923d5641e74874cfe78c07b3`

### X166-F2 — MEDIUM — Absolute force normalization and reference area are not bound to C_T

Evidence: `55f44323e7cd7e0de2335650ae42d29b8ca578999e02b21b6ab76a18c30c877e`

### X166-F3 — MEDIUM — Run provenance, physical configuration, field data and prereg semantics are not bound

Evidence: `49650f46665fd046cbfcd926d6a299d73416c301b0c060b7d63e7f706b571c80`

### X166-F4 — MEDIUM — X146 trend normalization differs from the X59 protocol implementation

Evidence: `41019179eb717d08cc9552718e75e69ebfb448a7b4ad7cda3bde498ea6d77865`

## Interpretation and limitations

- The X146 numerical means, forces, comparisons, and repeat identities reproduce from the archived JSON.
- The X146 evidence validator is not sufficient as a tamper-evident gate: all 18 predeclared mutations were accepted.
- The X146 trend metric uses the second-half mean as its scale, while X59 uses the full post-warmup mean. The maximum discrepancy is 10.362%, but all 10 runs remain non-stationary for structural reasons.
- The 77.782779% maximum micro-scale profile difference remains a transient diagnostic, not a main-anchor drag error bound.
- No experimental C_T comparison is made; the answer to “within 3%?” is not evaluated.
- Engineering acceptance remains pending independent verification.

## Disposition

**Request changes** to the X146 evidence gate and stationarity metric. The archived numerical comparisons are internally reproducible, but the evidence gate must bind all fields and the trend implementation should match the frozen protocol before downstream error-budget use.

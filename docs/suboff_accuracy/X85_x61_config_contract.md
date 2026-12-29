# X85 - adversarial audit of the X61 configuration gate

Generated 2026-12-29T19:22:28.610520+00:00 by `tools/suboff_accuracy/x85_x61_config_contract.py`.
Every number below is produced by that script; nothing is transcribed by hand.

## 1. Scope and baseline

The audit challenges whether X61 is fail-closed for the full `SuboffConfig` contract used by X01, not only for the three hull-form axes. It executes only an L=30 bare-hull mask.

| baseline | X61 validate | X85 validate |
|---|---|---|
| default | accept | accept |
| l_over_d_1p2 | reject | reject |
| nose_1p2 | reject | reject |
| stern_1p2 | reject | reject |

Saved X61 evidence reproduced: **True**.

## 2. Predeclared mutation results

| mutation | field | value | X61 validate | X01 result | X85 validate |
|---|---|---:|---|---|---|
| zero_radius | r_over_l | `0.0` | accept | crash:ZeroDivisionError | reject |
| negative_radius | r_over_l | `-0.1` | accept | return:A_proj_ratio=-0.02201381987768816 | reject |
| nan_radius | r_over_l | `NaN` | accept | crash:ValueError | reject |
| positive_inf_radius | r_over_l | `+Inf` | accept | crash:OverflowError | reject |
| negative_inf_radius | r_over_l | `-Inf` | accept | crash:ValueError | reject |
| string_radius | r_over_l | `'0.058343057176196034'` | accept | crash:TypeError | reject |
| none_radius | r_over_l | `None` | accept | crash:TypeError | reject |
| bool_radius | r_over_l | `True` | accept | return:A_proj_ratio=0.19006752401684696 | reject |
| string_l_over_d | l_over_d_mult | `'1.0'` | accept | crash:TypeError | reject |
| bool_l_over_d | l_over_d_mult | `True` | accept | return:A_proj_ratio=0.9686285921750252 | reject |
| string_nose | nose_len_mult | `'1.0'` | accept | crash:TypeError | reject |
| string_stern | stern_len_mult | `'1.0'` | accept | crash:TypeError | reject |
| missing_radius | None | `None` | accept | crash:AttributeError | reject |

## 3. Key numerical evidence

- Mutation classes: **13**.
- X61 false passes: **13/13**.
- X01 crashes among those configurations: **10**; returns: **3**.
- X85 rejections: **13/13**; unexpected crashes: **0**.
- Zero radius X01 error: **ZeroDivisionError**.
- Negative radius X01 area-projection ratio: **-0.02201381987768816**.
- String radius X01 error: **TypeError**.
- Non-finite radius X01 errors: **{'nan_radius': 'ValueError', 'positive_inf_radius': 'OverflowError', 'negative_inf_radius': 'ValueError'}**.

## 4. Severity-ranked findings

1. **High - radius domain is not checked.** X61 accepts zero, negative, NaN, and infinite `r_over_l`; X01 either crashes or returns a negative area-projection ratio. The mother-hull axis checks do not imply a complete configuration contract.
2. **High - strict typing is bypassed.** X61 coerces the three axes with `float(...)` and does not inspect `r_over_l`; numeric strings and booleans are accepted. X01 then crashes on strings or silently treats booleans as one.
3. **Medium - the validator is not total.** A configuration missing `r_over_l` is accepted by X61 because the attribute is never read, while X01 crashes later. A fail-closed gate should return a rejection rather than defer an avoidable crash.
4. **Medium - claim scope is overstated.** X61's saved evidence supports its three-axis variant finding, but not the broader statement that the delivered validator fails closed on every X01 configuration.

## 5. Disposition and limits

**Request changes before X61 is used as a standalone X01 configuration gate.** X85 supplies a read-only strict wrapper that rejects all predeclared invalid classes with zero unexpected crashes.

No solver step, force, C_T, stationarity analysis, remote job, grid-convergence study, or physical-accuracy assessment was performed. The negative-radius and boolean cases are contract counterexamples, not candidate hull geometries. Independent review is pending.

## 6. Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x85_x61_config_contract.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x85_test_x61_config_contract.py
```

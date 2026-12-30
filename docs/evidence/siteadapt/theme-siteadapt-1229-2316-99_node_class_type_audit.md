# Node-class numeric type contract audit

## Scope

The subject is the generic node classifier used to label benchmark evidence. The audit challenges boolean, floating-point, non-finite, decimal, fractional, string, null, and boundary inputs through both `classify_node` and `node_class_record`. CLI threshold parsing is checked as a separate control.

## Results

| metric | before | after |
|---|---:|---:|
| invalid API cases | 25 | 25 |
| `classify_node` false accepts | 15 | 0 |
| `node_class_record` false accepts | 7 | 0 |
| valid integer controls passed | 7 | 7 |
| invalid CLI thresholds fail closed | 6 | 6 |

## Reproduced false accepts

- `mem_bool_true`
- `mem_bool_false`
- `mem_float_integral`
- `mem_float_fraction`
- `mem_nan`
- `mem_pos_inf`
- `mem_decimal`
- `mem_fraction`
- `threshold_bool_true`
- `threshold_float_integral`
- `threshold_float_fraction`
- `threshold_nan`
- `threshold_pos_inf`
- `threshold_decimal`
- `threshold_fraction`

## Interpretation

The vulnerable implementation compared values before establishing their type, so booleans and non-finite floats could silently produce a batch label. The fixed implementation rejects non-integer types with `TypeError` and invalid integer ranges with `ValueError`; valid integer boundaries are unchanged.

Disposition: pending independent review.

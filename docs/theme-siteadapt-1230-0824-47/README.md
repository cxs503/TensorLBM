# T08 strict raw-JSON evidence gate

**DONE — T08 strict evidence gate rejects 16/16 legacy false accepts; 4/4 legal controls accepted**

## 1. Case introduction

The T08 CPU GEMM microbenchmark is the performance evidence source for the SUBOFF production fast path. The committed clean archive contains 18 route/shape rows: 12 available and 6 unavailable. Its configuration is threads=1, repeats=7, warmup=2, seed=20261229, max_duration_s=10.0.

This task does not change the numerical benchmark. It hardens the evidence boundary that decides whether a T08 report is admissible for cross-run regression comparison.

## 2. Method

The new wrapper loads the legacy T08 gate and preserves its numerical checks and regression thresholds. Before invoking those checks it:

1. caps raw input at 8 MiB;
2. decodes strict UTF-8;
3. rejects duplicate JSON object keys at every depth;
4. rejects non-finite constants and overflow-exponent floats;
5. requires exact JSON integer types for the three summary counts;
6. requires exact integer shape components and boolean availability in every control-table row;
7. fails closed if the legacy validator raises on malformed types.

The predeclared battery contains 16 raw-JSON mutations: 11 duplicate-key variants and 5 type-coercion variants. Four legal controls cover the clean archive, indentation, key reordering, and integral JSON numbers in ratio fields.

## 3. Results

| Metric | Observed | Required |
|---|---:|---:|
| Legacy false accepts | 16 | 16 |
| Strict mutation rejections | 16 | 16 |
| Strict legal-control acceptances | 4 | 4 |
| Unexpected outcomes | 0 | 0 |

### Mutation evidence

| Mutation | Class | Legacy | Strict |
|---|---|---|---|
| dup_top_schema_version | duplicate_key | ACCEPT | REJECT |
| dup_top_kind | duplicate_key | ACCEPT | REJECT |
| dup_top_summary | duplicate_key | ACCEPT | REJECT |
| dup_top_config | duplicate_key | ACCEPT | REJECT |
| dup_top_rows | duplicate_key | ACCEPT | REJECT |
| dup_top_control_table | duplicate_key | ACCEPT | REJECT |
| dup_nested_summary_row_count | duplicate_key | ACCEPT | REJECT |
| dup_nested_config_threads | duplicate_key | ACCEPT | REJECT |
| dup_nested_row_available | duplicate_key | ACCEPT | REJECT |
| dup_nested_control_available | duplicate_key | ACCEPT | REJECT |
| dup_nested_control_ratio | duplicate_key | ACCEPT | REJECT |
| summary_row_count_float | type_coercion | ACCEPT | REJECT |
| summary_available_count_float | type_coercion | ACCEPT | REJECT |
| summary_unavailable_count_float | type_coercion | ACCEPT | REJECT |
| control_shape_float | type_coercion | ACCEPT | REJECT |
| control_available_int | type_coercion | ACCEPT | REJECT |

### Legal controls

| Control | Legacy | Strict |
|---|---|---|
| clean_archive | ACCEPT | ACCEPT |
| indented_json | ACCEPT | ACCEPT |
| reordered_keys | ACCEPT | ACCEPT |
| integral_ratio_numbers | ACCEPT | ACCEPT |

The clean self-comparison remains `PASS` with PASS status. Machine-readable source: `results.json`; disposition: `verdict.json`.

## 4. Figures

No field cloud map or physical convergence curve is produced because this is a pure evidence-integrity task: the manipulated quantities are JSON structure and types, not physical fields. The relevant comparison is the mutation/control table above, generated directly from `results.json`.

## 5. Notes and limitations

- The mutation generator is intentionally bound to the committed clean archive and its stable formatting; it is an evidence replay, not a general-purpose JSON fuzzer.
- The strict wrapper does not replace or weaken the legacy numerical gate; valid reports still use the legacy evaluator.
- The GitHub open-PR query was unavailable because this runtime had no API token. Deduplication used the local `origin/main`, recent commits, and the claims ledger.
- Independent review is pending; the author does not self-certify engineering availability.

## 6. Error judgment

There is no physical experiment or reference value in this task, so a physical error percentage and the `<3%` criterion are not applicable. The applicable exact criteria are evidence-integrity criteria: 16/16 invalid mutations rejected, 4/4 legal controls accepted, and 0 unexpected outcomes.

## Reproduction

```bash
python3 tools/theme-siteadapt-1230-0824-47_t08_strict_evidence_gate.py --check
PYTHONPATH=$PWD/src pytest -q tests/test_theme-siteadapt-1230-0824-47_t08_strict_evidence_gate.py
```

See `commands.txt` for the full command/exit-code record and `pytest.txt` / `pytest_related.txt` for raw test output.

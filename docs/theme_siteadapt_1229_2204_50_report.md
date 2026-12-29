# Strict production MemTotal contract evidence

Task: `theme-siteadapt-1229-2204-50`

Baseline commit: `7b0bc683dff`

Verdict: **PASS**

## 1. Case introduction

Node-class labels are used to separate performance measurements. A malformed memory probe must therefore fail closed instead of producing a plausible label. The physical geometry and field parameters are not applicable to this parser task.

## 2. Method

The pre-change tool is loaded from the recorded baseline commit. The fixed tool is loaded from the worktree. Both are exercised through the Python API and a fresh CLI subprocess against the same 14 malformed and 6 valid meminfo documents. The lenient `parse_meminfo` helper is unchanged; only the production `mem_total_kb` path is strict.

## 3. Results

| metric | observed | required |
|---|---:|---:|
| baseline malformed API accepts | 9 | >=7 reproduced |
| baseline malformed CLI accepts | 9 | >=7 reproduced |
| fixed malformed API ValueErrors | 14 | 14 |
| fixed malformed CLI fail-closed | 14 | 14 |
| fixed valid API passes | 6 | 6 |
| fixed valid CLI passes | 6 | 6 |
| unexpected exceptions | 0 | 0 |
| pytest passed | 146 | 146 |
| pytest failed | 0 | 0 |
| pytest skipped | 0 | 0 |

Test command:

`python -m pytest -q tests/test_theme_siteadapt_1229_2204_50_node_class_strict.py tests/test_siteadapt_node_class.py tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py tests/test_t05_node_batch_detect.py tests/test_theme_siteadapt_1229_1640_96_node_batch.py --disable-warnings`

Raw log: `docs/theme_siteadapt_1229_2204_50_pytest.txt`; exit code: 0.

### Malformed inputs

| case | baseline API | fixed API | baseline CLI rc | fixed CLI rc | fixed stdout empty |
|---|---|---:|---:|---:|---|
| `duplicate` | True | ValueError | 0 | 1 | True |
| `zero` | True | ValueError | 0 | 1 | True |
| `negative` | False | ValueError | 1 | 1 | True |
| `non_integer` | False | ValueError | 1 | 1 | True |
| `unit_missing` | True | ValueError | 0 | 1 | True |
| `wrong_unit` | True | ValueError | 0 | 1 | True |
| `extra_token` | True | ValueError | 0 | 1 | True |
| `plus_sign` | True | ValueError | 0 | 1 | True |
| `leading_whitespace` | True | ValueError | 0 | 1 | True |
| `missing_value` | False | ValueError | 1 | 1 | True |
| `missing_key` | False | ValueError | 1 | 1 | True |
| `non_numeric` | False | ValueError | 1 | 1 | True |
| `indented_duplicate` | True | ValueError | 0 | 1 | True |
| `nul_suffix` | True | ValueError | 0 | 1 | True |

### Valid controls

| case | expected kB | expected class | fixed API | fixed CLI |
|---|---:|---|---|---|
| `fast` | 525000000 | fast | True | True |
| `slow` | 592000000 | slow | True | True |
| `threshold` | 560000000 | slow | True | True |
| `below_threshold` | 559999999 | fast | True | True |
| `tab_separated` | 525000000 | fast | True | True |
| `crlf` | 592000000 | slow | True | True |

## 4. Figures

No field plot is produced because this task validates a text-parser contract, not a physical field. The tables above are the complete graphical evidence.

## 5. Notes and limits

The audit proves deterministic parser behavior only. It does not validate the empirical choice of memory threshold or reproduce fleet performance. CLI failures currently surface as a Python `ValueError` traceback on stderr; stdout remains empty.

## 6. Error judgment

There is no physical reference value, so a percentage-error criterion is not applicable. The relevant contract mismatch count is 0/14 for API rejection and 0/14 for CLI rejection. Independent review is pending.

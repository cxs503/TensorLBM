# Strict opt-in contracts for legacy node classifiers

Task: `theme-siteadapt-1229-2327-13`

Baseline commit: `d523e8a68`

Verdict: **PASS**

## 1. Case introduction

Node-class labels separate performance measurements. Two legacy classifiers previously accepted malformed or ambiguous memory probes. The physical geometry and field parameters are not applicable to this parser task.

## 2. Method

The pre-change tools are loaded from the recorded baseline commit. Current legacy and strict APIs are exercised against the same 18 malformed and 6 valid meminfo documents. Strict CLI behavior is measured in fresh subprocesses. Existing tests are run without changing their assertions.

## 3. Results

| metric | t05 | theme | target |
|---|---:|---:|---:|
| baseline malformed legacy accepts | 14 | 18 | observed |
| current malformed legacy accepts | 14 | 18 | same as baseline |
| strict malformed API ValueErrors | 18 | 18 | 18 |
| strict malformed CLI fail-closed | 18 | 18 | 18 |
| valid strict/legacy equal | 6 | 6 | 6 |
| valid CLI/legacy equal | 6 | 6 | 6 |

Pytest: **207 passed, 0 failed, 0 skipped**; exit code 0.

Test command:

`python -m pytest -q tests/test_theme_siteadapt_1229_2327_13_legacy_node_strict.py tests/test_t05_node_batch_detect.py tests/test_theme_siteadapt_1229_1640_96_node_batch.py tests/test_siteadapt_node_class.py tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py --disable-warnings`

Raw log: `docs/theme_siteadapt_1229_2327_13_pytest.txt`; exit code: `docs/theme_siteadapt_1229_2327_13_pytest.exitcode`.

## 4. Figures

No field plot is produced because this task validates a text-parser contract rather than a physical field. The numeric tables are the complete graphical evidence.

## 5. Notes and limits

Strict behavior is opt-in so existing callers retain their historical defaults. The evidence proves deterministic parser behavior only; it does not validate the empirical memory threshold or reproduce fleet performance. CLI failures emit a concise stderr message and no stdout.

## 6. Error judgment

There is no physical reference value, so a percentage-error criterion is not applicable. Contract mismatches are 0/18 for the t05 API, 0/18 for the theme API, and 0/18 plus 0/18 for the two CLIs. Independent review is pending.

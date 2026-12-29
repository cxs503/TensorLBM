# DONE — T14 reproducibility gate rejects 6/6 vacuous or impossible evidence mutations

## Selected task

`theme-siteadapt-1229-1943-37`: 对 T14 复现证据门做补充对抗审计：复现多轮 `n_items_compared=0` 与单轮 `n_items_compared=1` 被假通过，修复为按轮次强制非空/零比较并拒绝 6 类预声明突变，保持 4/4 历史证据通过。

## 1. Case introduction

The T14 non-pinned retest gate validates mixed-compute evidence for repeated LBM workload rounds. Its three-column ledger is only meaningful if the cross-round reproducibility claim is non-vacuous. The pre-fix validator checked that reproducibility fields existed, that the comparison count was a non-negative integer, and that the maximum relative drag difference was at most `1e-8`; it did not bind the comparison count to the number of counted rounds or to the number of items available in each round.

Four real historical metrics files are used as passing baselines:

| history | counted rounds | items per counted round | stored comparisons | stored max relative difference |
|---|---:|---:|---:|---:|
| full | 2 | 316 | 240 | 0.0 |
| medium | 2 | 158 | 120 | 0.0 |
| over | 1 | 1264 | 0 | 0.0 |
| small | 2 | 79 | 59 | 0.0 |

## 2. Method

1. Load the pre-fix validator from exact baseline commit `d3f68523c5e3bf26ff8f7221a66bc962ebb64ecb`.
2. Load the current validator from the working tree and bind it by SHA-256.
3. Revalidate all four historical files with both implementations.
4. Apply six predeclared mutations to deep copies of the real metrics files.
5. Count accepted, rejected, and crashed outcomes separately; a crash is never a pass.
6. Run the new regression tests together with the existing T14 gate and semantic-audit tests.

The fix adds four fail-closed rules:

- repeated rounds must compare at least one shared item;
- a single round cannot report cross-round comparisons;
- compared items cannot exceed the smallest counted round;
- zero comparisons require a zero maximum relative difference.

## 3. Results

| metric | baseline | current |
|---|---:|---:|
| historical files passed | 4/4 | 4/4 |
| predeclared mutations accepted | 6/6 | 0/6 |
| predeclared mutations rejected | 0/6 | 6/6 |
| crashes | 0 | 0 |
| fixed contract | false | true |

Severity-ranked findings:

| severity | finding | evidence |
|---|---|---|
| High | Multi-round zero-comparison evidence was accepted | `multi_round_zero_comparisons` |
| High | Zero comparisons with a nonzero difference were accepted | `multi_round_zero_nonzero_diff` |
| High | Single-round cross-round comparisons were accepted | `single_round_nonzero_comparisons`, `single_round_nonzero_at_threshold` |
| Medium | Comparison counts above available items were accepted | `full_count_above_items`, `small_count_above_items` |

Test evidence:

- new + existing T14 tests: **80 passed**, 1 warning, exit code 0;
- related node-class/ledger/request tests: **62 passed**, 1 warning, exit code 0;
- audit CLI: exit code 0, baseline false passes **6/6**, current rejected **6/6**, current crashes **0**.

## 4. Figures

No field plot or physical comparison curve is produced because this task audits an evidence-contract validator rather than solving a physical field problem. The mutation table above is the appropriate result artifact. Machine-readable raw outcomes are in `docs/evidence/theme-siteadapt-1229-1943-37/semantic_audit.json`.

## 5. Notes and limitations

- The audit does not re-run the remote mixed-compute workload.
- The audit does not independently recompute drag histories; it checks whether the stored reproducibility claim is internally possible and non-vacuous.
- The full repository test suite was not run.
- The historical `over` case has one counted round and therefore correctly stores zero comparisons and zero difference.
- Boundary checks confirm that one comparison in a multi-round history and a comparison count equal to the smallest round remain valid.

## 6. Error judgment

There is no experimental or literature reference for this contract-audit task, so the physical “error < 3%” criterion is not applicable. The predeclared acceptance criterion is behavioral: all four real histories must remain accepted and all six mutations must be rejected without crashes. The measured result is **4/4 histories accepted, 6/6 mutations rejected, 0 crashes**.

## Commands and exit codes

```text
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1229_1943_37_repro_semantics.py tests/test_theme-siteadapt-1229-1820-70_retest_gate.py tests/test_theme_siteadapt_1229_1846_92_retest_semantics.py
rc=0; 80 passed, 1 warning.

PYTHONPATH=$PWD/src pytest -q tests/test_siteadapt_node_class.py tests/test_theme_siteadapt_1229_1625_84_ledger_closure_audit.py tests/test_theme-siteadapt-1229-1651-07_multinode_request_audit.py
rc=0; 62 passed, 1 warning.

python3 tools/theme-siteadapt-1229-1943-37_repro_semantic_audit.py --out docs/evidence/theme-siteadapt-1229-1943-37/semantic_audit.json --md docs/evidence/theme-siteadapt-1229-1943-37/semantic_audit.md
rc=0; baseline false passes 6/6; current rejected 6/6; current crashes 0; history 4/4.
```

## Deduplication and increment

Checked the SITE_ADAPT theme board, all SITE_ADAPT claim registrations, the latest 30 repository commits, and open pull requests. The closest prior work is the T14 execution/evidence gate and its 16-mutation semantic audit. This increment is limited to cross-round reproducibility count semantics and six new mutations; it does not repeat the earlier ledger, timestamp, count-type, or round-id checks.

## Resource use

Container CPU only; no remote job was submitted. Wall clock for the implementation and validation was approximately 150 seconds. No GPU was used.

## Disposition

Pending independent review. No physical performance or remote-execution claim is made.

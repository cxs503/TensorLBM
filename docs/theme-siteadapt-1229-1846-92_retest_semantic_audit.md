# T14 retest gate semantic adversarial audit

## 1. Case and contract

The T14 non-pinned retest gate is an evidence gate: it must reject incomplete or forged execution records while preserving valid historical measurements. The audited contract requires a non-empty `rounds` list, exact agreement between each counted round and its source round, integer counts, non-negative waste components, and explicit cross-round reproducibility evidence.

The real baseline inputs are the four historical metrics files under `docs/evidence/hyb_scale_fastbatch/`. No synthetic performance values were introduced.

## 2. Method

The audit loads the pre-fix validator from commit `e16423ac01c396148ad767d7d43c20f72ec52175` and the current validator from commit `e872cd4a01604165ec0f7bf9264cb31935832240`. It applies 16 predeclared deep-copy mutations to `full_metrics.json` and records whether each validator accepts, rejects, or crashes. A crash is counted as not rejected, never as a pass. The current tool SHA-256 is `ae8d217c4c50857777b52b967ececf7421b604e884934432a691b6ba28d9cadf`.

The repair is localized to the existing validator: integer-only count checks, mandatory `rounds` and reproducibility objects, unique positive round IDs, exact counted/source round equality, and non-negative waste components.

## 3. Results

| quantity | result |
|---|---:|
| Historical files passed by baseline | 4/4 |
| Historical files passed by current validator | 4/4 |
| Baseline mutations accepted or crashed | 13/16 |
| Current mutations rejected | 16/16 |
| Current crashes | 0 |
| Fixed contract | True |

| mutation | baseline | current | current error codes |
|---|---|---|---|
| missing_rounds | accepted | rejected | counted_round_not_in_rounds, invalid_rounds |
| rounds_not_list | accepted | rejected | counted_round_not_in_rounds, invalid_rounds |
| missing_reproducibility | accepted | rejected | invalid_reproducibility |
| reproducibility_not_object | accepted | rejected | invalid_reproducibility |
| reproducibility_missing_metric | rejected | rejected | missing_field |
| fractional_counts | accepted | rejected | counted_round_mismatch, invalid_integer |
| fractional_n_ok | accepted | rejected | counted_round_mismatch, invalid_integer |
| fractional_round_count | accepted | rejected | invalid_integer |
| fractional_cores | accepted | rejected | invalid_integer |
| fractional_slots | accepted | rejected | invalid_integer |
| fractional_threads | accepted | rejected | invalid_integer |
| unhashable_round_id | crash | rejected | counted_round_not_in_rounds, invalid_round_id |
| counted_round_mismatch | accepted | rejected | counted_round_mismatch |
| negative_idle | rejected | rejected | below_minimum, counted_round_mismatch, waste_closure |
| aggregate_fractional_n | accepted | rejected | aggregate_count_mismatch |
| duplicate_round_id | rejected | rejected | counted_round_not_in_rounds, duplicate_round_id |

Tests: `64 passed` for the new semantic audit plus the existing T14 gate suite; `62 passed` for related node-class, ledger-closure, and multi-node request-audit suites. Both commands exited 0.

## 4. Figures

No physical field or comparison curve is applicable: this task validates evidence semantics and introduces no new flow field. The mutation table above is the decision figure, and `semantic_audit.json` contains the raw machine-readable outcomes.

## 5. Reproduction

```bash
PYTHONPATH=$PWD/src python3 -m pytest \
  tests/test_theme_siteadapt_1229_1846_92_retest_semantics.py \
  tests/test_theme-siteadapt-1229-1820-70_retest_gate.py -q

python3 tools/theme-siteadapt-1229-1846-92_retest_semantic_audit.py \
  --baseline-ref e16423ac01c396148ad767d7d43c20f72ec52175 \
  --out docs/evidence/theme-siteadapt-1229-1846-92/semantic_audit.json \
  --md docs/evidence/theme-siteadapt-1229-1846-92/semantic_audit.md
```

## 6. Error judgment and limitations

- Physical accuracy against an experimental or analytical reference: **not applicable**. This is an evidence-contract repair.
- Semantic acceptance: **yes**. The current validator rejects 16/16 predeclared invalid records with 0 crashes, a 0% miss rate, below the 3% maximum miss threshold.
- Historical regression: **yes**. 4/4 real evidence files remain accepted.
- The audit is executor-run and shares the author's context; it is not an independent review. Disposition: **pending independent review**.
- No remote job was submitted. Queue wait, multi-node scaling, and performance were not measured.

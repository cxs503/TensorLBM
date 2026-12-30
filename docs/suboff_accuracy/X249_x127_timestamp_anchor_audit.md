# X249 — X127 default timestamp-anchor audit

## 1 Case and contract

The reviewed X127 default path must not treat the report under audit as its own provenance anchor. The external anchor must be explicit, UTC, and independent of mutable report/evidence fields.

## 2 Method

A pinned, self-consistent fixture is materialized. Six timestamp variants are written to `report.generated_utc` and the matching X62 hashes are refreshed. X127's default `run_audit`/CLI baseline is compared with X249 validation under the original explicit anchor. Four honest controls exercise the strict wrapper.

## 3 Results

- X127 default false accepts: **6/6**.
- X249 original-anchor rejections: **6/6**.
- X249 honest accepts: **4/4**.
- Valid mutated anchors accepted: **2/2**; invalid syntax rejected: **4/4**.
- Crashes: **0**; thresholds passed: **True**.

| case | X127 default ok | X249 original-anchor ok | X249 mutated-anchor ok |
|---|---:|---:|---:|
| forged_utc_offset | True | False | True |
| forged_utc_z | True | False | True |
| forged_naive | True | False | False |
| forged_date_only | True | False | False |
| forged_non_utc_offset | True | False | False |
| forged_surrounding_whitespace | True | False | False |

## 4 Findings

- **High — self-referential default anchor.** X127's default path reads the expectation from the report being audited. Coordinated report-plus-manifest timestamp edits are therefore accepted as an honest baseline.
- **Medium — invalid UTC syntax can ride along with the self-derived anchor.** Naive, date-only, non-UTC-offset, and whitespace-padded values are accepted by the default path when hashes are refreshed.
- **Remediation — mandatory external anchor.** X249 refuses a missing anchor, validates UTC syntax, and delegates the remaining provenance checks to the X154 strict gate.

## 5 Error criterion

No experimental C_T baseline is used. The audit criteria are exact predeclared counts: 6/6 default false accepts, 6/6 original-anchor rejections, 4/4 honest accepts, 2/2 valid mutated-anchor delegations, 4/4 invalid-syntax rejections, and zero crashes.

## 6 Checks and limits

- Performed: pinned-fixture source review; six timestamp mutations; one X127 CLI replay; five in-process default replays; explicit-anchor strict validation; four honest controls.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, or hardware ranking.
- The strict wrapper is scoped to the timestamp-anchor defect; filesystem TOCTOU and hard-link coverage remain separate audit lanes.

## 7 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x249_x127_timestamp_anchor_audit.py check --expected-generated-utc 2026-12-29T16:26:29.906949+00:00
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x249_test_x127_timestamp_anchor_audit.py
```

Disposition: **request changes** to X127's default path before reuse as a provenance authority. X249 is **pending independent review**.

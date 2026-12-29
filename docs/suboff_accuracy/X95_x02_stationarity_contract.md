# X95 - X02 scalar stationarity-contract audit

## Scope and method

X95 executes the unchanged X02 helper on 20 predeclared invalid diagnostics and 20 legal boundary controls, then replays all 26 committed X02 rows through an independent strict validator. The strict validator rejects booleans, non-real values, non-finite values, negative diagnostics, and sample fractions above one before applying the frozen thresholds. No solver step or remote job is run.

## Baseline and real-table replay

- Real X02 rows replayed: **26**.
- Status agreements: **26/26**; gate-eligibility agreements: **26/26**.
- Strict classifications: stationary **0**, not stationary **11**, withheld **15**, invalid **0**.
- Gate-eligible rows: **0**; comparable main-anchor rows: **4**.

## Invalid-diagnostic results

- X02 false steady: **11/20**.
- X02 crashes: **4/20**.
- X02 invalid inputs accepted as ordinary diagnostics: **16/20**; of these, **5** were mislabeled not stationary.
- X95 rejections: **20/20**; false accepts: **0**; crashes: **0**.

| case | class | X02 outcome | X95 outcome | rejected |
|---|---|---|---|---:|
| all_nan | nonfinite | 定常 | INVALID | True |
| warmup_nan | nonfinite | 定常 | INVALID | True |
| sample_nan | nonfinite | 定常 | INVALID | True |
| drift_nan | nonfinite | 定常 | INVALID | True |
| trend_nan | nonfinite | 定常 | INVALID | True |
| ci_nan | nonfinite | 定常 | INVALID | True |
| boolean_diagnostics | boolean | 定常 | INVALID | True |
| numeric_strings | non_real | crash:TypeError | INVALID | True |
| complex_metric | non_real | crash:TypeError | INVALID | True |
| dict_metric | container | crash:TypeError | INVALID | True |
| list_metric | container | crash:TypeError | INVALID | True |
| all_positive_infinity | nonfinite | 未定常 | INVALID | True |
| all_negative_infinity | nonfinite | 未定常 | INVALID | True |
| negative_warmup | out_of_domain | 未定常 | INVALID | True |
| negative_sample_fraction | out_of_domain | 未定常 | INVALID | True |
| sample_fraction_above_one | out_of_domain | 定常 | INVALID | True |
| negative_half_drift | out_of_domain | 定常 | INVALID | True |
| negative_trend | out_of_domain | 定常 | INVALID | True |
| negative_ci95 | out_of_domain | 定常 | INVALID | True |
| ci95_positive_infinity | nonfinite | 未定常 | INVALID | True |

## Legal boundary controls

- Agreements with X02 and the predeclared expected status: **20/20**.

| case | expected | X02 | X95 | agreement |
|---|---|---|---|---:|
| exact_thresholds | 定常 | 定常 | 定常 | True |
| just_inside | 定常 | 定常 | 定常 | True |
| warmup_below | 未定常 | 未定常 | 未定常 | True |
| sample_below | 未定常 | 未定常 | 未定常 | True |
| drift_above | 未定常 | 未定常 | 未定常 | True |
| trend_above | 未定常 | 未定常 | 未定常 | True |
| ci_above | 未定常 | 未定常 | 未定常 | True |
| all_missing | WITHHELD | WITHHELD | WITHHELD | True |
| warmup_missing | WITHHELD | WITHHELD | WITHHELD | True |
| sample_missing | WITHHELD | WITHHELD | WITHHELD | True |
| drift_missing | WITHHELD | WITHHELD | WITHHELD | True |
| trend_missing | WITHHELD | WITHHELD | WITHHELD | True |
| ci_missing | WITHHELD | WITHHELD | WITHHELD | True |
| warmup_fail_and_missing | 未定常 | 未定常 | 未定常 | True |
| sample_fail_and_missing | 未定常 | 未定常 | 未定常 | True |
| drift_fail_and_missing | 未定常 | 未定常 | 未定常 | True |
| trend_fail_and_missing | 未定常 | 未定常 | 未定常 | True |
| ci_fail_and_missing | 未定常 | 未定常 | 未定常 | True |
| zero_warmup_and_metrics | 未定常 | 未定常 | 未定常 | True |
| fractional_valid | 定常 | 定常 | 定常 | True |

## Severity-ranked findings

### X95-F1 - HIGH: NaN diagnostics are reported as steady

- Evidence: `invalid_audit.rows[id=all_nan,warmup_nan,sample_nan,drift_nan,trend_nan,ci_nan]`.
- Affected scope: Latent X02 helper defect; absent from the committed 26-row table.
- Remediation: Reject non-finite metrics before threshold comparison and expose an explicit valid flag.

### X95-F2 - HIGH: Boolean diagnostics are coerced through numeric comparison

- Evidence: `invalid_audit.rows[id=boolean_diagnostics]`.
- Affected scope: Untyped JSON/configuration ingestion into the X02 helper.
- Remediation: Reject bool explicitly before numbers.Real validation.

### X95-F3 - HIGH: Strings, complex numbers, and containers crash the helper

- Evidence: `invalid_audit.rows[id=numeric_strings,complex_metric,dict_metric,list_metric]`.
- Affected scope: Malformed external diagnostics can abort table construction instead of failing closed.
- Remediation: Type-check each metric and return INVALID without raising for data errors.

### X95-F4 - MEDIUM: Infinities are accepted as physical diagnostics

- Evidence: `invalid_audit.rows[id=all_positive_infinity,all_negative_infinity,ci95_positive_infinity]`.
- Affected scope: Non-finite values can be mislabeled as ordinary not-stationary evidence.
- Remediation: Classify non-finite values as INVALID, not as threshold failures.

### X95-F5 - MEDIUM: Negative and out-of-range diagnostics can pass or be mislabeled

- Evidence: `invalid_audit.rows[id=negative_*,sample_fraction_above_one]`.
- Affected scope: Sample fractions above one and negative drift/trend/CI values can produce steady false passes.
- Remediation: Enforce non-negative domains and sample_fraction <= 1 before thresholding.

## Interpretation and limits

- Predicted invalid-case magnitude matched: **True**.
- The committed X02 table contains no invalid diagnostics; this audit does not change its physical conclusions.
- The strict gate validates scalar evidence only. It does not reconstruct C_T histories, compute confidence intervals, or establish physical stationarity.
- No new C_T is produced, so the experimental 3% and 5% accuracy questions are not newly answered.
- Same-executor limitation: independent review remains pending.

## Reproduction

```bash
python3 tools/suboff_accuracy/x95_x02_stationarity_contract.py --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x95_test_x02_stationarity_contract.py
```

Evidence: `docs/suboff_accuracy/X95_x02_stationarity_contract.md`; the human report and machine-readable appendix are rendered from the same payload.

Disposition: **request_changes_before_external_or_untyped_use; pending_independent_review**.

## Machine-readable payload

<!-- X95_PAYLOAD_BEGIN -->
```json
{
  "checks_not_run": [
    "No solver step, force computation, stationarity time-series reconstruction, or physical C_T accuracy test.",
    "No grid, time, wall-model, boundary, or experimental-reference convergence study.",
    "No remote or accelerated compute; node-hours are zero.",
    "No independent second-model review."
  ],
  "disposition": {
    "reason": "The committed table is unchanged and valid, but the reusable helper is not fail-closed for invalid diagnostics.",
    "x02": "request_changes_before_external_or_untyped_use",
    "x95": "pending_independent_review"
  },
  "findings": [
    {
      "affected_scope": "Latent X02 helper defect; absent from the committed 26-row table.",
      "evidence": "invalid_audit.rows[id=all_nan,warmup_nan,sample_nan,drift_nan,trend_nan,ci_nan]",
      "id": "X95-F1",
      "remediation": "Reject non-finite metrics before threshold comparison and expose an explicit valid flag.",
      "severity": "HIGH",
      "title": "NaN diagnostics are reported as steady"
    },
    {
      "affected_scope": "Untyped JSON/configuration ingestion into the X02 helper.",
      "evidence": "invalid_audit.rows[id=boolean_diagnostics]",
      "id": "X95-F2",
      "remediation": "Reject bool explicitly before numbers.Real validation.",
      "severity": "HIGH",
      "title": "Boolean diagnostics are coerced through numeric comparison"
    },
    {
      "affected_scope": "Malformed external diagnostics can abort table construction instead of failing closed.",
      "evidence": "invalid_audit.rows[id=numeric_strings,complex_metric,dict_metric,list_metric]",
      "id": "X95-F3",
      "remediation": "Type-check each metric and return INVALID without raising for data errors.",
      "severity": "HIGH",
      "title": "Strings, complex numbers, and containers crash the helper"
    },
    {
      "affected_scope": "Non-finite values can be mislabeled as ordinary not-stationary evidence.",
      "evidence": "invalid_audit.rows[id=all_positive_infinity,all_negative_infinity,ci95_positive_infinity]",
      "id": "X95-F4",
      "remediation": "Classify non-finite values as INVALID, not as threshold failures.",
      "severity": "MEDIUM",
      "title": "Infinities are accepted as physical diagnostics"
    },
    {
      "affected_scope": "Sample fractions above one and negative drift/trend/CI values can produce steady false passes.",
      "evidence": "invalid_audit.rows[id=negative_*,sample_fraction_above_one]",
      "id": "X95-F5",
      "remediation": "Enforce non-negative domains and sample_fraction <= 1 before thresholding.",
      "severity": "MEDIUM",
      "title": "Negative and out-of-range diagnostics can pass or be mislabeled"
    }
  ],
  "generator_sha256": "79f058c55dbd27879b24d964bdcb4a2836910aac28d80803794eff4587708631",
  "invalid_audit": {
    "n_cases": 20,
    "n_x02_crashes": 4,
    "n_x02_explicit_rejections": 0,
    "n_x02_false_steady": 11,
    "n_x02_invalid_accepted": 16,
    "n_x02_invalid_not_stationary": 5,
    "n_x95_crashes": 0,
    "n_x95_false_accepts": 0,
    "n_x95_rejections": 20,
    "rows": [
      {
        "class": "nonfinite",
        "id": "all_nan",
        "inputs": {
          "ci95_pct": "NaN",
          "half_mean_drift_pct": "NaN",
          "linear_trend_pct": "NaN",
          "sample_fraction": "NaN",
          "warmup_flow_through": "NaN"
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "warmup_nan",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": "NaN"
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "warmup_flow_through": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "sample_nan",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": "NaN",
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "sample_fraction": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "drift_nan",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": "NaN",
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "half_mean_drift_pct": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "trend_nan",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": "NaN",
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "linear_trend_pct": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "ci_nan",
        "inputs": {
          "ci95_pct": "NaN",
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "boolean",
        "id": "boolean_diagnostics",
        "inputs": {
          "ci95_pct": false,
          "half_mean_drift_pct": false,
          "linear_trend_pct": false,
          "sample_fraction": true,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "not_real",
            "half_mean_drift_pct": "not_real",
            "linear_trend_pct": "not_real",
            "sample_fraction": "not_real"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "non_real",
        "id": "numeric_strings",
        "inputs": {
          "ci95_pct": "0",
          "half_mean_drift_pct": "0",
          "linear_trend_pct": "0",
          "sample_fraction": "0.5",
          "warmup_flow_through": "2.0"
        },
        "x02": {
          "exception": "TypeError",
          "failed_checks": [],
          "missing_checks": [],
          "status": null
        },
        "x02_crash": true,
        "x02_false_steady": false,
        "x02_invalid_accepted": false,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "not_real",
            "half_mean_drift_pct": "not_real",
            "linear_trend_pct": "not_real",
            "sample_fraction": "not_real",
            "warmup_flow_through": "not_real"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "non_real",
        "id": "complex_metric",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": {
            "__complex__": [
              2.0,
              0.0
            ]
          }
        },
        "x02": {
          "exception": "TypeError",
          "failed_checks": [],
          "missing_checks": [],
          "status": null
        },
        "x02_crash": true,
        "x02_false_steady": false,
        "x02_invalid_accepted": false,
        "x95": {
          "invalid_checks": {
            "warmup_flow_through": "not_real"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "container",
        "id": "dict_metric",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": {}
        },
        "x02": {
          "exception": "TypeError",
          "failed_checks": [],
          "missing_checks": [],
          "status": null
        },
        "x02_crash": true,
        "x02_false_steady": false,
        "x02_invalid_accepted": false,
        "x95": {
          "invalid_checks": {
            "warmup_flow_through": "not_real"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "container",
        "id": "list_metric",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": []
        },
        "x02": {
          "exception": "TypeError",
          "failed_checks": [],
          "missing_checks": [],
          "status": null
        },
        "x02_crash": true,
        "x02_false_steady": false,
        "x02_invalid_accepted": false,
        "x95": {
          "invalid_checks": {
            "warmup_flow_through": "not_real"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "all_positive_infinity",
        "inputs": {
          "ci95_pct": "Infinity",
          "half_mean_drift_pct": "Infinity",
          "linear_trend_pct": "Infinity",
          "sample_fraction": "Infinity",
          "warmup_flow_through": "Infinity"
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "half_mean_drift_pct>2.0",
            "linear_trend_pct>1.0",
            "ci95_pct>1.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x02_crash": false,
        "x02_false_steady": false,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "all_negative_infinity",
        "inputs": {
          "ci95_pct": "-Infinity",
          "half_mean_drift_pct": "-Infinity",
          "linear_trend_pct": "-Infinity",
          "sample_fraction": "-Infinity",
          "warmup_flow_through": "-Infinity"
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "warmup_flow_through<2.0",
            "sample_fraction<0.2"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x02_crash": false,
        "x02_false_steady": false,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "negative_warmup",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": -1.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "warmup_flow_through<2.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x02_crash": false,
        "x02_false_steady": false,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "warmup_flow_through": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "negative_sample_fraction",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": -0.1,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "sample_fraction<0.2"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x02_crash": false,
        "x02_false_steady": false,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "sample_fraction": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "sample_fraction_above_one",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 1.1,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "sample_fraction": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "negative_half_drift",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": -0.1,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "half_mean_drift_pct": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "negative_trend",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": -0.1,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "linear_trend_pct": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "out_of_domain",
        "id": "negative_ci95",
        "inputs": {
          "ci95_pct": -0.1,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x02_crash": false,
        "x02_false_steady": true,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "out_of_domain"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      },
      {
        "class": "nonfinite",
        "id": "ci95_positive_infinity",
        "inputs": {
          "ci95_pct": "Infinity",
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "ci95_pct>1.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x02_crash": false,
        "x02_false_steady": false,
        "x02_invalid_accepted": true,
        "x95": {
          "invalid_checks": {
            "ci95_pct": "nonfinite"
          },
          "status": "INVALID",
          "valid": false
        },
        "x95_rejected": true
      }
    ]
  },
  "legal_controls": {
    "n_agreements": 20,
    "n_cases": 20,
    "rows": [
      {
        "agreement": true,
        "expected": "定常",
        "id": "exact_thresholds",
        "inputs": {
          "ci95_pct": 1.0,
          "half_mean_drift_pct": 2.0,
          "linear_trend_pct": 1.0,
          "sample_fraction": 0.2,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x95": {
          "status": "定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "定常",
        "id": "just_inside",
        "inputs": {
          "ci95_pct": 0.999999,
          "half_mean_drift_pct": 1.999999,
          "linear_trend_pct": 0.999999,
          "sample_fraction": 0.200001,
          "warmup_flow_through": 2.000001
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x95": {
          "status": "定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "warmup_below",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 1.999999
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "warmup_flow_through<2.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "sample_below",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.199999,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "sample_fraction<0.2"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "drift_above",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 2.000001,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "half_mean_drift_pct>2.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "trend_above",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 1.000001,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "linear_trend_pct>1.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "ci_above",
        "inputs": {
          "ci95_pct": 1.000001,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "ci95_pct>1.0"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "all_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": null,
          "linear_trend_pct": null,
          "sample_fraction": null,
          "warmup_flow_through": null
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "warmup_flow_through",
            "sample_fraction",
            "half_mean_drift_pct",
            "linear_trend_pct",
            "ci95_pct"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "warmup_missing",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": null
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "warmup_flow_through"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "sample_missing",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": null,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "sample_fraction"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "drift_missing",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": null,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "half_mean_drift_pct"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "trend_missing",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": null,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "linear_trend_pct"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "WITHHELD",
        "id": "ci_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [
            "ci95_pct"
          ],
          "status": "WITHHELD"
        },
        "x95": {
          "status": "WITHHELD",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "warmup_fail_and_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 1.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "warmup_flow_through<2.0"
          ],
          "missing_checks": [
            "ci95_pct"
          ],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "sample_fail_and_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.1,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "sample_fraction<0.2"
          ],
          "missing_checks": [
            "ci95_pct"
          ],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "drift_fail_and_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": 3.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "half_mean_drift_pct>2.0"
          ],
          "missing_checks": [
            "ci95_pct"
          ],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "trend_fail_and_missing",
        "inputs": {
          "ci95_pct": null,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 2.0,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "linear_trend_pct>1.0"
          ],
          "missing_checks": [
            "ci95_pct"
          ],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "ci_fail_and_missing",
        "inputs": {
          "ci95_pct": 2.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": null,
          "sample_fraction": 0.5,
          "warmup_flow_through": 2.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "ci95_pct>1.0"
          ],
          "missing_checks": [
            "linear_trend_pct"
          ],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "未定常",
        "id": "zero_warmup_and_metrics",
        "inputs": {
          "ci95_pct": 0.0,
          "half_mean_drift_pct": 0.0,
          "linear_trend_pct": 0.0,
          "sample_fraction": 0.0,
          "warmup_flow_through": 0.0
        },
        "x02": {
          "exception": null,
          "failed_checks": [
            "warmup_flow_through<2.0",
            "sample_fraction<0.2"
          ],
          "missing_checks": [],
          "status": "未定常"
        },
        "x95": {
          "status": "未定常",
          "valid": true
        }
      },
      {
        "agreement": true,
        "expected": "定常",
        "id": "fractional_valid",
        "inputs": {
          "ci95_pct": 0.5,
          "half_mean_drift_pct": 1.5,
          "linear_trend_pct": 0.5,
          "sample_fraction": 0.25,
          "warmup_flow_through": 2.5
        },
        "x02": {
          "exception": null,
          "failed_checks": [],
          "missing_checks": [],
          "status": "定常"
        },
        "x95": {
          "status": "定常",
          "valid": true
        }
      }
    ]
  },
  "real_table_replay": {
    "n_comparable_main_anchor_rows": 4,
    "n_gate_agreements": 26,
    "n_gate_eligible": 0,
    "n_invalid": 0,
    "n_not_stationary": 11,
    "n_rows": 26,
    "n_stationary": 0,
    "n_status_agreements": 26,
    "n_withheld": 15,
    "rows": [
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A1:primary",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A1:runner_full_window",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A3:primary",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A3:runner_full_window",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A5:primary",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A5:runner_full_window",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A1-G0:primary",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "bench:S0-A1-G0:runner_full_window",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "tournament:re1000_cumulant",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "tournament:re1e5_rans_ke",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "tournament:re1e4_rans_ke",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "re1000:L80:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "re1000:L48:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "re1000:L48:standard",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:formal:L96:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:formal:L112:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:formal:L128:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:ey2:L96:standard",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:ey2:L112:standard",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:ey2:L128:standard",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:diag_bare:L96:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:diag_bare:L112:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "sail:diag_bare:L128:mix50",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "WITHHELD",
        "x95_gate_eligible": false,
        "x95_status": "WITHHELD"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "domain:domain_48",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "domain:domain_64",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      },
      {
        "gate_agreement": true,
        "max_numeric_difference": 0.0,
        "row_id": "domain:domain_80",
        "status_agreement": true,
        "x02_gate_eligible": false,
        "x02_status": "未定常",
        "x95_gate_eligible": false,
        "x95_status": "未定常"
      }
    ]
  },
  "reviewed": {
    "prereg": "docs/suboff_accuracy/X95_prereg.md",
    "prereg_sha256": "c337f7c9ef3e511d425d4acf0db4fb3677eced9071bf068902d3a4b33ab5a02c",
    "x02_generator": "tools/suboff_accuracy/x02_literature_table.py",
    "x02_generator_sha256": "ae00c01e0eef24b785475582f1ce06cf645ba707e122f8dd2d0fe3f7203e57f1",
    "x02_table": "docs/suboff_accuracy/X02_literature_table.json",
    "x02_table_sha256": "2e876512658140c23fde052df6d6b9252bb620743268a3d1d614c6b46465d136",
    "x65_evidence": "docs/suboff_accuracy/X65_x02_completeness_audit.json",
    "x65_evidence_sha256": "5dcbe2dec02e5350d37d059ffe9662de29ce247bf8c2e9559e5a19e4ad3641c0"
  },
  "schema": "suboff-accuracy-x95-x02-stationarity-contract/v1",
  "scope": {
    "independence_limitations": [
      "Same executor and working-tree context; no second-model or external review has been performed.",
      "The strict gate validates scalar diagnostics, not the physical correctness of a C_T series.",
      "No source record was re-simulated and no primary-source transcription was repeated."
    ],
    "kind": "local deterministic function and JSON audit",
    "node_hours": 0.0,
    "remote_jobs": 0,
    "solver_steps": 0
  },
  "summary": {
    "n_invalid_cases": 20,
    "n_legal_agreements": 20,
    "n_legal_controls": 20,
    "n_real_gate_agreements": 26,
    "n_real_gate_eligible": 0,
    "n_real_rows": 26,
    "n_real_stationary": 0,
    "n_real_status_agreements": 26,
    "n_x02_crashes": 4,
    "n_x02_false_steady": 11,
    "n_x02_invalid_accepted": 16,
    "n_x02_invalid_not_stationary": 5,
    "n_x95_rejections": 20,
    "predicted_magnitude_matches": true
  }
}
```
<!-- X95_PAYLOAD_END -->

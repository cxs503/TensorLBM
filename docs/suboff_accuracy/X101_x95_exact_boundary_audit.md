# X101 - X95 exact-rational stationarity boundary audit

## Scope and method

X101 calls the unchanged X95 gate and an exact rational reference gate on five one-sided 1e-30 perturbations of the frozen stationarity thresholds. It also replays the 20 X95 legal controls, 20 X95 invalid controls, and seven exact rational controls. No solver step or remote job is run.

## Boundary results

- Float collapsed to threshold: **5/5**.
- X95 false steady: **5/5**.
- Exact corrections: **5/5**.

| case | exact value | threshold | X95 float | X95 | exact |
|---|---|---:|---:|---|---|
| below_warmup_flow_through | 1999999999999999999999999999999/1000000000000000000000000000000 | 2 | 2.0 | 定常 | 未定常 |
| below_sample_fraction | 199999999999999999999999999999/1000000000000000000000000000000 | 1/5 | 0.2 | 定常 | 未定常 |
| above_half_mean_drift_pct | 2000000000000000000000000000001/1000000000000000000000000000000 | 2 | 2.0 | 定常 | 未定常 |
| above_linear_trend_pct | 1000000000000000000000000000001/1000000000000000000000000000000 | 1 | 1.0 | 定常 | 未定常 |
| above_ci95_pct | 1000000000000000000000000000001/1000000000000000000000000000000 | 1 | 1.0 | 定常 | 未定常 |

## Control replay

- X95 legal controls unchanged: **20/20**.
- X95 invalid controls rejected: **20/20**.
- Exact legal controls: **7/7**.

## Severity-ranked findings

### X101-F1 - MEDIUM: Exact rational threshold violations are rounded into false steady passes

- Evidence: boundary_audit: X95 false steady 5/5; exact corrections 5/5
- Affected scope: Any caller that supplies Fraction or other exact real diagnostics to the X95 reusable gate, including boundary-value validation and audit tooling.
- Remediation: Compare numbers.Rational values directly to exact rational thresholds; if normalization to float is required for display, do it only after the decision.

### X101-F2 - LOW: The valid/stationary flags overstate evidence quality for collapsed boundaries

- Evidence: All five X95 boundary rows return status=定常 with valid=true and stationary=true despite an exact out-of-domain value.
- Affected scope: Downstream consumers that use X95 valid/stationary flags as a fail-closed eligibility gate.
- Remediation: Use the exact reference gate for eligibility, or restrict the X95 input contract to values whose float normalization is proven not to cross a threshold.

## Evidence mutation gate

- Predeclared mutations rejected: **19/19**; accepted: **0**; crashes: **0**.

## Interpretation and limits

- The defect is numeric boundary semantics, not a new physical C_T result.
- The exact gate supports integers, Fraction values, and finite built-in floats. Other real implementations are rejected rather than silently rounded.
- No force history, stationarity time series, grid study, or experimental comparison is recomputed.
- Same-executor limitation: independent review remains pending.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x101_x95_exact_boundary_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x101_test_x95_exact_boundary_audit.py
```

Disposition: **request_changes_to_x95_numeric_boundary_contract; pending_independent_review**.

## Machine-readable payload

<!-- X101_PAYLOAD_BEGIN -->
```json
{
  "boundary_audit": {
    "n_cases": 5,
    "n_exact_corrections": 5,
    "n_float_collapsed": 5,
    "n_x95_false_steady": 5,
    "rows": [
      {
        "direction": "min",
        "exact_correct": true,
        "exact_failed_checks": [
          "warmup_flow_through<2"
        ],
        "exact_status": "未定常",
        "exact_value": "1999999999999999999999999999999/1000000000000000000000000000000",
        "float_collapsed_to_threshold": true,
        "float_threshold": 2.0,
        "float_value": 2.0,
        "id": "below_warmup_flow_through",
        "metric": "warmup_flow_through",
        "threshold": "2",
        "x95_false_steady": true,
        "x95_normalized_value": 2.0,
        "x95_status": "定常"
      },
      {
        "direction": "min",
        "exact_correct": true,
        "exact_failed_checks": [
          "sample_fraction<1/5"
        ],
        "exact_status": "未定常",
        "exact_value": "199999999999999999999999999999/1000000000000000000000000000000",
        "float_collapsed_to_threshold": true,
        "float_threshold": 0.2,
        "float_value": 0.2,
        "id": "below_sample_fraction",
        "metric": "sample_fraction",
        "threshold": "1/5",
        "x95_false_steady": true,
        "x95_normalized_value": 0.2,
        "x95_status": "定常"
      },
      {
        "direction": "max",
        "exact_correct": true,
        "exact_failed_checks": [
          "half_mean_drift_pct>2"
        ],
        "exact_status": "未定常",
        "exact_value": "2000000000000000000000000000001/1000000000000000000000000000000",
        "float_collapsed_to_threshold": true,
        "float_threshold": 2.0,
        "float_value": 2.0,
        "id": "above_half_mean_drift_pct",
        "metric": "half_mean_drift_pct",
        "threshold": "2",
        "x95_false_steady": true,
        "x95_normalized_value": 2.0,
        "x95_status": "定常"
      },
      {
        "direction": "max",
        "exact_correct": true,
        "exact_failed_checks": [
          "linear_trend_pct>1"
        ],
        "exact_status": "未定常",
        "exact_value": "1000000000000000000000000000001/1000000000000000000000000000000",
        "float_collapsed_to_threshold": true,
        "float_threshold": 1.0,
        "float_value": 1.0,
        "id": "above_linear_trend_pct",
        "metric": "linear_trend_pct",
        "threshold": "1",
        "x95_false_steady": true,
        "x95_normalized_value": 1.0,
        "x95_status": "定常"
      },
      {
        "direction": "max",
        "exact_correct": true,
        "exact_failed_checks": [
          "ci95_pct>1"
        ],
        "exact_status": "未定常",
        "exact_value": "1000000000000000000000000000001/1000000000000000000000000000000",
        "float_collapsed_to_threshold": true,
        "float_threshold": 1.0,
        "float_value": 1.0,
        "id": "above_ci95_pct",
        "metric": "ci95_pct",
        "threshold": "1",
        "x95_false_steady": true,
        "x95_normalized_value": 1.0,
        "x95_status": "定常"
      }
    ]
  },
  "checks_not_run": [
    "No solver step, force computation, C_T history reconstruction, or physical stationarity test.",
    "No grid, wall-model, boundary, convergence, or experimental-reference study.",
    "No remote or accelerated compute; node-hours are zero.",
    "No independent second-model review."
  ],
  "control_replay": {
    "exact_legal": {
      "n_agreements": 7,
      "n_cases": 7,
      "rows": [
        {
          "agreement": true,
          "exact_status": "定常",
          "expected": "定常",
          "id": "exact_thresholds"
        },
        {
          "agreement": true,
          "exact_status": "定常",
          "expected": "定常",
          "id": "all_just_inside"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "warmup_below"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "sample_below"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "drift_above"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "trend_above"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "ci_above"
        }
      ]
    },
    "x95_invalid": {
      "n_cases": 20,
      "n_rejections": 20,
      "rows": [
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "all_nan",
          "inputs": {
            "ci95_pct": "NaN",
            "half_mean_drift_pct": "NaN",
            "linear_trend_pct": "NaN",
            "sample_fraction": "NaN",
            "warmup_flow_through": "NaN"
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "warmup_flow_through": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "warmup_nan",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": "NaN"
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "sample_fraction": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "sample_nan",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": "NaN",
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "half_mean_drift_pct": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "drift_nan",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": "NaN",
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "linear_trend_pct": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "trend_nan",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": "NaN",
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "ci95_pct": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "ci_nan",
          "inputs": {
            "ci95_pct": "NaN",
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "boolean",
          "exact_invalid_checks": {
            "ci95_pct": "not_real",
            "half_mean_drift_pct": "not_real",
            "linear_trend_pct": "not_real",
            "sample_fraction": "not_real"
          },
          "exact_status": "INVALID",
          "id": "boolean_diagnostics",
          "inputs": {
            "ci95_pct": false,
            "half_mean_drift_pct": false,
            "linear_trend_pct": false,
            "sample_fraction": true,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "non_real",
          "exact_invalid_checks": {
            "ci95_pct": "not_exactly_representable",
            "half_mean_drift_pct": "not_exactly_representable",
            "linear_trend_pct": "not_exactly_representable",
            "sample_fraction": "not_exactly_representable",
            "warmup_flow_through": "not_exactly_representable"
          },
          "exact_status": "INVALID",
          "id": "numeric_strings",
          "inputs": {
            "ci95_pct": "0",
            "half_mean_drift_pct": "0",
            "linear_trend_pct": "0",
            "sample_fraction": "0.5",
            "warmup_flow_through": "2.0"
          },
          "rejected": true
        },
        {
          "class": "non_real",
          "exact_invalid_checks": {
            "warmup_flow_through": "not_exactly_representable"
          },
          "exact_status": "INVALID",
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
          "rejected": true
        },
        {
          "class": "container",
          "exact_invalid_checks": {
            "warmup_flow_through": "not_exactly_representable"
          },
          "exact_status": "INVALID",
          "id": "dict_metric",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": {}
          },
          "rejected": true
        },
        {
          "class": "container",
          "exact_invalid_checks": {
            "warmup_flow_through": "not_exactly_representable"
          },
          "exact_status": "INVALID",
          "id": "list_metric",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": []
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "all_positive_infinity",
          "inputs": {
            "ci95_pct": "Infinity",
            "half_mean_drift_pct": "Infinity",
            "linear_trend_pct": "Infinity",
            "sample_fraction": "Infinity",
            "warmup_flow_through": "Infinity"
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "ci95_pct": "nonfinite",
            "half_mean_drift_pct": "nonfinite",
            "linear_trend_pct": "nonfinite",
            "sample_fraction": "nonfinite",
            "warmup_flow_through": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "all_negative_infinity",
          "inputs": {
            "ci95_pct": "-Infinity",
            "half_mean_drift_pct": "-Infinity",
            "linear_trend_pct": "-Infinity",
            "sample_fraction": "-Infinity",
            "warmup_flow_through": "-Infinity"
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "warmup_flow_through": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "negative_warmup",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": -1.0
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "sample_fraction": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "negative_sample_fraction",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": -0.1,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "sample_fraction": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "sample_fraction_above_one",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 1.1,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "half_mean_drift_pct": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "negative_half_drift",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": -0.1,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "linear_trend_pct": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "negative_trend",
          "inputs": {
            "ci95_pct": 0.0,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": -0.1,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "out_of_domain",
          "exact_invalid_checks": {
            "ci95_pct": "out_of_domain"
          },
          "exact_status": "INVALID",
          "id": "negative_ci95",
          "inputs": {
            "ci95_pct": -0.1,
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        },
        {
          "class": "nonfinite",
          "exact_invalid_checks": {
            "ci95_pct": "nonfinite"
          },
          "exact_status": "INVALID",
          "id": "ci95_positive_infinity",
          "inputs": {
            "ci95_pct": "Infinity",
            "half_mean_drift_pct": 0.0,
            "linear_trend_pct": 0.0,
            "sample_fraction": 0.5,
            "warmup_flow_through": 2.0
          },
          "rejected": true
        }
      ]
    },
    "x95_legal": {
      "n_agreements": 20,
      "n_cases": 20,
      "rows": [
        {
          "agreement": true,
          "exact_status": "定常",
          "expected": "定常",
          "id": "exact_thresholds",
          "x95_status": "定常"
        },
        {
          "agreement": true,
          "exact_status": "定常",
          "expected": "定常",
          "id": "just_inside",
          "x95_status": "定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "warmup_below",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "sample_below",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "drift_above",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "trend_above",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "ci_above",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "all_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "warmup_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "sample_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "drift_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "trend_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "WITHHELD",
          "expected": "WITHHELD",
          "id": "ci_missing",
          "x95_status": "WITHHELD"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "warmup_fail_and_missing",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "sample_fail_and_missing",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "drift_fail_and_missing",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "trend_fail_and_missing",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "ci_fail_and_missing",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "未定常",
          "expected": "未定常",
          "id": "zero_warmup_and_metrics",
          "x95_status": "未定常"
        },
        {
          "agreement": true,
          "exact_status": "定常",
          "expected": "定常",
          "id": "fractional_valid",
          "x95_status": "定常"
        }
      ]
    }
  },
  "disposition": "request_changes_to_x95_numeric_boundary_contract; pending_independent_review",
  "findings": [
    {
      "affected_scope": "Any caller that supplies Fraction or other exact real diagnostics to the X95 reusable gate, including boundary-value validation and audit tooling.",
      "evidence": "boundary_audit: X95 false steady 5/5; exact corrections 5/5",
      "id": "X101-F1",
      "likelihood": "Deterministic for exact-rational callers; low for ordinary physical diagnostics because the perturbation is far below measurement precision.",
      "remediation": "Compare numbers.Rational values directly to exact rational thresholds; if normalization to float is required for display, do it only after the decision.",
      "severity": "MEDIUM",
      "title": "Exact rational threshold violations are rounded into false steady passes"
    },
    {
      "affected_scope": "Downstream consumers that use X95 valid/stationary flags as a fail-closed eligibility gate.",
      "evidence": "All five X95 boundary rows return status=定常 with valid=true and stationary=true despite an exact out-of-domain value.",
      "id": "X101-F2",
      "likelihood": "Only affects downstream consumers that treat the X95 flags as a fail-closed eligibility contract for exact-rational inputs.",
      "remediation": "Use the exact reference gate for eligibility, or restrict the X95 input contract to values whose float normalization is proven not to cross a threshold.",
      "severity": "LOW",
      "title": "The valid/stationary flags overstate evidence quality for collapsed boundaries"
    }
  ],
  "generator_sha256": "6fe818eb5be8b1264220fbeba3946c376fdef23de743a7e6b9e41f4666d29142",
  "mutation_audit": {
    "n_accepted": 0,
    "n_cases": 19,
    "n_crashes": 0,
    "n_rejected": 19,
    "rows": [
      {
        "class": "boundary_result",
        "crash": null,
        "id": "x95_status",
        "rejected": true
      },
      {
        "class": "boundary_result",
        "crash": null,
        "id": "exact_status",
        "rejected": true
      },
      {
        "class": "boundary_input",
        "crash": null,
        "id": "exact_input",
        "rejected": true
      },
      {
        "class": "threshold",
        "crash": null,
        "id": "threshold_direction",
        "rejected": true
      },
      {
        "class": "summary",
        "crash": null,
        "id": "summary_count",
        "rejected": true
      },
      {
        "class": "source_binding",
        "crash": null,
        "id": "source_hash",
        "rejected": true
      },
      {
        "class": "schema",
        "crash": null,
        "id": "schema",
        "rejected": true
      },
      {
        "class": "control_replay",
        "crash": null,
        "id": "legal_row_removed",
        "rejected": true
      },
      {
        "class": "control_replay",
        "crash": null,
        "id": "legal_expected",
        "rejected": true
      },
      {
        "class": "disposition",
        "crash": null,
        "id": "disposition",
        "rejected": true
      },
      {
        "class": "finding",
        "crash": null,
        "id": "finding_severity",
        "rejected": true
      },
      {
        "class": "invalid_control",
        "crash": null,
        "id": "invalid_rejection",
        "rejected": true
      },
      {
        "class": "mutation_contract",
        "crash": null,
        "id": "mutation_plan",
        "rejected": true
      },
      {
        "class": "marker",
        "crash": null,
        "id": "missing_marker",
        "rejected": true
      },
      {
        "class": "marker",
        "crash": null,
        "id": "duplicate_marker",
        "rejected": true
      },
      {
        "class": "fence",
        "crash": null,
        "id": "broken_fence",
        "rejected": true
      },
      {
        "class": "markdown",
        "crash": null,
        "id": "markdown_append",
        "rejected": true
      },
      {
        "class": "json",
        "crash": null,
        "id": "duplicate_json_key",
        "rejected": true
      },
      {
        "class": "json",
        "crash": null,
        "id": "nonfinite_json",
        "rejected": true
      }
    ]
  },
  "mutation_plan": [
    {
      "class": "boundary_result",
      "id": "x95_status"
    },
    {
      "class": "boundary_result",
      "id": "exact_status"
    },
    {
      "class": "boundary_input",
      "id": "exact_input"
    },
    {
      "class": "threshold",
      "id": "threshold_direction"
    },
    {
      "class": "summary",
      "id": "summary_count"
    },
    {
      "class": "source_binding",
      "id": "source_hash"
    },
    {
      "class": "schema",
      "id": "schema"
    },
    {
      "class": "control_replay",
      "id": "legal_row_removed"
    },
    {
      "class": "control_replay",
      "id": "legal_expected"
    },
    {
      "class": "disposition",
      "id": "disposition"
    },
    {
      "class": "finding",
      "id": "finding_severity"
    },
    {
      "class": "invalid_control",
      "id": "invalid_rejection"
    },
    {
      "class": "mutation_contract",
      "id": "mutation_plan"
    },
    {
      "class": "marker",
      "id": "missing_marker"
    },
    {
      "class": "marker",
      "id": "duplicate_marker"
    },
    {
      "class": "fence",
      "id": "broken_fence"
    },
    {
      "class": "markdown",
      "id": "markdown_append"
    },
    {
      "class": "json",
      "id": "duplicate_json_key"
    },
    {
      "class": "json",
      "id": "nonfinite_json"
    }
  ],
  "reviewed": {
    "prereg": "docs/suboff_accuracy/X101_prereg.json",
    "prereg_sha256": "ed5592c7fcd85575cdc9f49518829f951726d9af00c56d887939884020c33334",
    "x95_evidence": "docs/suboff_accuracy/X95_x02_stationarity_contract.md",
    "x95_evidence_sha256": "f070069d9feafd3d554bd8592b073378ca2ec301bdf1723c9b1348917a4cc145",
    "x95_source": "tools/suboff_accuracy/x95_x02_stationarity_contract.py",
    "x95_source_sha256": "79f058c55dbd27879b24d964bdcb4a2836910aac28d80803794eff4587708631",
    "x95_test": "tools/suboff_accuracy/x95_test_x02_stationarity_contract.py",
    "x95_test_sha256": "efd6c9c045e9866d7ea8b7a15ab7652122060344a47d53e0cf5460e4ee630f35"
  },
  "schema": "suboff-accuracy-x101-x95-exact-boundary/v1",
  "scope": {
    "independence_limitations": [
      "Same executor and working-tree context; no second-model or external review has been performed.",
      "The exact gate audits numeric boundary semantics only; it does not reconstruct a physical C_T history."
    ],
    "kind": "local deterministic numeric-contract audit",
    "node_hours": 0.0,
    "remote_jobs": 0,
    "solver_steps": 0
  },
  "summary": {
    "n_boundary_cases": 5,
    "n_exact_corrections": 5,
    "n_exact_legal_agreements": 7,
    "n_exact_legal_cases": 7,
    "n_float_collapsed": 5,
    "n_x95_false_steady": 5,
    "n_x95_invalid_cases": 20,
    "n_x95_invalid_rejections": 20,
    "n_x95_legal_agreements": 20,
    "n_x95_legal_cases": 20
  }
}
```
<!-- X101_PAYLOAD_END -->

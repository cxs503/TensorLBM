# X63 — adversarial audit of the X10 intermediate-anchor prereg

## 1. Case and frozen criteria

The object is the AFF-1 / S0 bare-hull Table 14 staircase preserved in the repository benchmark. The audit recomputes `V`, `Re`, and `C_T` from the frozen conventions and evaluates the X10 prereg. No solver is run and no physical CFD validation is claimed.

## 2. Method

- Independent arithmetic: `V = speed_kn * kn_to_ms`, `Re = V * L / nu`, `C_T = R_T / (0.5 * rho * V^2 * WSA)`.
- Friction comparator: `C_F = 0.075 / (log10(Re) - 2)^2`; the form-factor line uses `(1+k)=1.075`.
- Primary pressure-share metric: `100 * (C_T - C_F) / C_T`.
- Reproduction tolerance: relative error `<= 1e-12`; P1 and P2 transcriptions are cross-checked.

## 3. Recomputed staircase

| speed (kn) | Re | C_T stored | C_T recomputed | C_F ITTC | (C_T-C_F)/C_T (%) | C_T vs 1.075 C_F (%) | max rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5.92 | 1.1647265091e+07 | 0.00314206627053 | 0.00314206627053 | 0.00292208264136 | 7.001241 | 0.026341 | 0.000e+00 |
| 10.00 | 1.9674434276e+07 | 0.00305155681549 | 0.00305155681549 | 0.00267614368183 | 12.302348 | 6.072687 | 0.000e+00 |
| 11.84 | 2.3294530182e+07 | 0.00299197328793 | 0.00299197328793 | 0.00260349635443 | 12.983971 | 6.903586 | 0.000e+00 |
| 13.92 | 2.7386812512e+07 | 0.00293580094261 | 0.00293580094261 | 0.0025366239936 | 13.596867 | 7.661901 | 0.000e+00 |
| 16.00 | 3.1479094841e+07 | 0.00283927785478 | 0.00283927785478 | 0.00248112291323 | 12.614297 | 6.451345 | 0.000e+00 |
| 17.99 | 3.5394307262e+07 | 0.00271342469297 | 0.00271342469297 | 0.00243580342137 | 10.231398 | 3.625603 | 0.000e+00 |

All six triples reproduced: **True**; maximum relative error **0.000e+00**; maximum P1/P2 difference **0.000e+00**.

## 4. X10 prediction adjudication

| prediction | status | evidence |
|---|---|---|
| X10-P1: C_T_exp > C_F_ITTC at all six speeds | PASS | `{"values": [true, true, true, true, true, true]}` |
| X10-P2: (C_T-C_F)/C_T decreases monotonically with Re | FAIL | `{"monotonic_increasing": false, "values_pct": [7.001240910586129, 12.30234782954875, 12.983970647963458, 13.596866981482819, 12.614297010394182, 10.231397698984399]}` |
| X10-P3: lowest-speed (C_T-C_F)/C_T lies in the predicted 5-8% band | PASS | `{"band_pct": [5.0, 8.0], "value_pct": 7.001240910586129}` |
| X10-P4: highest-speed (C_T-C_F)/C_T lies in the predicted 2-4% band | FAIL | `{"band_pct": [2.0, 4.0], "value_pct": 10.231397698984399}` |
| X10-P5: lowest-speed Re estimate agrees with frozen case within 10% | FAIL | `{"abs_rel_error_pct": 76.81859235745125, "estimate": 2700000.0, "frozen": 11647265.09120281}` |
| X10-P6: highest-speed Re estimate agrees with frozen case within 10% | FAIL | `{"abs_rel_error_pct": 76.83243257365437, "estimate": 8199999.999999999, "frozen": 35394307.26194908}` |

X10 predictions passed **2/6** and failed **4/6**. The pressure-share sequence is **[7.001240910586129, 12.30234782954875, 12.983970647963458, 13.596866981482819, 12.614297010394182, 10.231397698984399]** percent; monotonic decreasing=**False**, monotonic increasing=**False**.

## 5. Severity-ranked findings and disposition

- **INFO X63-F1** — All six stored V/Re/C_T triples reproduce from the frozen conventions. Evidence: `{"max_p1_p2_rel_error": 0.0, "max_reproduction_rel_error": 0.0}`.
- **HIGH X63-F2** — The X10 Reynolds-number estimates are inconsistent with the frozen case. Evidence: `{"17.99": 76.83243257365437, "5.92": 76.81859235745125}`.
- **HIGH X63-F3** — The X10 monotonic-decrease prediction for the pressure share is falsified. Evidence: `{"pressure_share_pct": [7.001240910586129, 12.30234782954875, 12.983970647963458, 13.596866981482819, 12.614297010394182, 10.231397698984399]}`.
- **MEDIUM X63-F4** — The X10 predicted magnitude bands are not reproduced. Evidence: `{"highest_speed_pct": 10.231397698984399, "lowest_speed_pct": 7.001240910586129}`.

Disposition: **request changes to X10 prereg Re estimates and pressure-share prediction; X63 scoped evidence pending independent review**.

Overstated-claim guard:
- The X10 Re estimates are not supported by the frozen repository conventions.
- The X10 monotonic-decrease and high-speed 2-4% pressure-share predictions are not supported by the six repository points.
- Algebraic reproduction of stored coefficients is not physical CFD validation.

Remediation:
- Correct the X10 Re estimates to the frozen case values before any solver staircase is interpreted.
- Replace the monotonic-decrease hypothesis with the observed non-monotonic sequence, or preregister a new discriminating experiment.
- Keep the six-point result labelled as an intermediate-anchor diagnostic, not a replacement for the main anchor.

## 6. Reproduction, limitations, and error judgment

```bash
python3 tools/suboff_accuracy/x63_intermediate_anchor_audit.py --repo-root . --output docs/suboff_accuracy/X63_intermediate_anchor_audit.json --markdown docs/suboff_accuracy/X63_intermediate_anchor_audit.md
python3 tools/suboff_accuracy/x63_intermediate_anchor_audit.py --repo-root . --check docs/suboff_accuracy/X63_intermediate_anchor_audit.json
python3 tools/suboff_accuracy/x63_test_intermediate_anchor_audit.py -v
```

Independence limitations:
- The audit is implemented and executed by the same agent that registered the task.
- No second model or external reviewer has reproduced the result.
- The X10 prereg is audited as preserved in a sanitized repository snapshot; the shared original is not read at check time.

Checks not run:
- Primary-source re-transcription of Table 14
- Any flow-solver run or stationarity analysis
- Independent external review

Error judgment: the six repository triples are algebraically consistent within `1e-12`; this is **not** a CFD error against experiment. The X10 Re and pressure-share predictions are falsified by the repository evidence. No `<3%` physical-accuracy claim is made.

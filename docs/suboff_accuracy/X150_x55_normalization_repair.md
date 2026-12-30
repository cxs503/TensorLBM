# X150 — X48/X55 wetted-area normalization repair proposal

## Scope

This is a read-only archive migration and patch proposal. It runs no solver, makes no stationarity claim, and does not establish physical SUBOFF accuracy.

## Reference and method

- Experimental WSA: 5.998 m²; reference length: 4.356 m.
- Analytic bare-hull area: 5.99155469119224 m² (Richardson frustum sum).
- Production helper: 5.99155468362084 m²; relative difference: 1.264e-09.
- Every archived C_T sample is converted by `C_T_new = C_T_old * S_WSA / S_analytic`; C_D and raw force are unchanged.

## Results

| case | samples | C_T tail recorded | C_T tail analytic | increase | max force rel. err | new identity rel. err |
|---|---:|---:|---:|---:|---:|---:|
| L12_uniform | 40 | 4.27826234212 | 4.28286460704 | +0.107573228% | 3.290e-16 | 1.913e-16 |
| L12_rest | 40 | 4.26195686815 | 4.26654159274 | +0.107573228% | 3.181e-16 | 1.913e-16 |
| L20_uniform | 40 | 2.31860873 | 2.32110293227 | +0.107573228% | 2.880e-16 | 1.913e-16 |
| L20_rest | 40 | 2.29182536263 | 2.29429075316 | +0.107573228% | 2.294e-16 | 1.913e-16 |

- Samples migrated: **160**; tail/mean summaries migrated: **8**.
- Maximum sample-force relative error: **3.290e-16**.
- Maximum summary-force relative error: **2.104e-16**.
- Maximum new C_T/C_D identity relative error: **1.913e-16**.
- Uniform C_T increase: **0.107573228%** to **0.107573228%**.
- Patch: **6 hunks**, `git apply --check` rc **0**, temporary apply rc **0**, `py_compile` rc **0**.

## Error judgment

The normalization correction is **0.107573%**, which is **<3%**. This answers only the area-convention question. Physical C_T error versus the experiment is **not evaluated** because these archived micro-smoke histories are not stationary and are not main-anchor predictions.

## Minimal patch

The exact apply-checked patch is stored in the JSON `patch` field. Blank context markers are omitted below to keep the Markdown free of trailing whitespace.

```diff
--- a/tools/suboff_accuracy/x48_fast_force_ct.py
+++ b/tools/suboff_accuracy/x48_fast_force_ct.py
@@ -24,6 +24,8 @@
 from datetime import datetime, timezone
 from pathlib import Path
 from typing import Any, Iterable, Sequence
+
+from tensorlbm.suboff_cad import suboff_analytic_wetted_area

 REPO_ROOT = Path(__file__).resolve().parents[2]
 CASE_PATH = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "case.json"
@@ -366,10 +368,11 @@

     dynamic_pressure = 0.5 * rho * u_in * u_in
     area_pi_dl = 2.0 * math.pi * r_over_l * length * length
-    area_wsa_lu = reference.wsa_m2 * (length / reference.length_m) ** 2
-    area_ratio = area_pi_dl / area_wsa_lu
+    area_experimental_wsa_lu = reference.wsa_m2 * (length / reference.length_m) ** 2
+    area_analytic_lu = suboff_analytic_wetted_area(length)
+    area_ratio = area_pi_dl / area_analytic_lu
     cd_values = [row.fx / (dynamic_pressure * area_pi_dl) for row in rows]
-    ct_values = [row.fx / (dynamic_pressure * area_wsa_lu) for row in rows]
+    ct_values = [row.fx / (dynamic_pressure * area_analytic_lu) for row in rows]
     cd_tail = sum(cd_values[-len(tail) :]) / len(tail)
     ct_tail = sum(ct_values[-len(tail) :]) / len(tail)
     measured_ratio = ct_tail / cd_tail
@@ -418,12 +421,14 @@
             "ct_over_cd_scaled_error": ratio_error,
         },
         "coefficients": {
-            "ct_normalization": "C_T = fx / (0.5 * rho0 * u_in^2 * S_WSA); S_WSA uses the frozen experimental area",
+            "ct_normalization": "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic); S_analytic is the canonical analytic bare-hull wetted area",
             "cd_normalization": "C_D = fx / (0.5 * rho0 * u_in^2 * pi*D*L); D = 2*r_over_l*L",
             "dynamic_pressure": dynamic_pressure,
             "area_pi_dl_lu2": area_pi_dl,
-            "area_wsa_lu2": area_wsa_lu,
-            "area_ratio_pi_dl_over_wsa": area_ratio,
+            "area_wsa_lu2": area_experimental_wsa_lu,
+            "area_analytic_lu2": area_analytic_lu,
+            "area_ratio_pi_dl_over_wsa": area_pi_dl / area_experimental_wsa_lu,
+            "area_ratio_pi_dl_over_analytic": area_ratio,
             "ct_over_cd_measured": measured_ratio,
             "cd_tail": cd_tail,
             "ct_tail": ct_tail,
@@ -491,7 +496,7 @@
     if not case_reports:
         raise ValueError("at least one case is required")

-    area_ratios = [case["coefficients"]["area_ratio_pi_dl_over_wsa"] for case in case_reports]
+    area_ratios = [case["coefficients"]["area_ratio_pi_dl_over_analytic"] for case in case_reports]
     increases = [case["coefficients"]["normalization_increase_pct"] for case in case_reports]
     biases = [case["coefficients"]["pi_dl_mislabel_bias_pct"] for case in case_reports]
     max_fx_error = max(case["summary"]["max_fx_summary_scaled_error"] for case in case_reports)
@@ -585,7 +590,7 @@
             "",
             f"All logged rows are cross-checked between stdout (`.6e`) and the `fx` file (`.7e`): maximum scaled error {summary['max_stdout_fx_scaled_error']:.6e} against {summary['stdout_tolerance']:.1e}.",
             f"The maximum summary/history scaled error is {summary['max_fx_summary_scaled_error']:.6e} against the derived {summary['history_tolerance']:.1e} bound; a raw 1e-12 comparison is not resolvable from this text format.",
-            f"The coefficient identity is checked separately: maximum `(C_T/C_D)/(S_piDL/S_WSA)-1` scaled error is {summary['max_ct_over_cd_scaled_error']:.6e} against {summary['coefficient_tolerance']:.1e}.",
+            f"The coefficient identity is checked separately: maximum `(C_T/C_D)/(S_piDL/S_analytic)-1` scaled error is {summary['max_ct_over_cd_scaled_error']:.6e} against {summary['coefficient_tolerance']:.1e}.",
             "The solver emits no full-history cryptographic hash, so coordinated tampering of both stdout and the fx file remains outside this gate.",
             "",
             "The anchor-error column is diagnostic only: these are short local micro-smokes and are not stationary. The gated result is the force-history/normalisation identity, not agreement with the experiment.",
--- a/tools/suboff_accuracy/x55_normalization_provenance.py
+++ b/tools/suboff_accuracy/x55_normalization_provenance.py
@@ -232,25 +232,31 @@
         name = str(case_report["name"])
         hull_length = _case_length_lu(name)
         coeff = case_report["coefficients"]
-        recorded_area = _positive_float(f"{name}.area_wsa_lu2", coeff["area_wsa_lu2"])
+        recorded_wsa = _positive_float(f"{name}.area_wsa_lu2", coeff["area_wsa_lu2"])
+        recorded_area = _positive_float(
+            f"{name}.area_analytic_lu2", coeff.get("area_analytic_lu2", recorded_wsa)
+        )
         area_pi_dl = _positive_float(f"{name}.area_pi_dl_lu2", coeff["area_pi_dl_lu2"])
         ct_tail = _positive_float(f"{name}.ct_tail", coeff["ct_tail"])
         cd_tail = _positive_float(f"{name}.cd_tail", coeff["cd_tail"])
         expected_wsa = wsa_m2 * (hull_length / length_m) ** 2
         expected_analytic = analytic_m2 * (hull_length / length_m) ** 2
-        area_error = _relative_error(recorded_area, expected_wsa)
+        area_error = _relative_error(recorded_wsa, expected_wsa)
         analytic_area_error = _relative_error(recorded_area, expected_analytic)
         identity_error = _relative_error(ct_tail / cd_tail, area_pi_dl / recorded_area)
         corrected_ct = convert_ct(
             ct_tail, from_area_m2=recorded_area, to_area_m2=expected_analytic
         )
         normalization_text = str(coeff.get("ct_normalization", ""))
+        if "area_analytic_lu2" in coeff and "s_analytic" not in normalization_text.lower():
+            raise ValueError(f"{name}: analytic area requires an S_analytic normalization label")
         claims_protocol = x48_source_claims_protocol or "protocol" in normalization_text.lower()
         x48_cases.append(
             {
                 "name": name,
                 "hull_length_lu": hull_length,
                 "recorded_area_lu2": recorded_area,
+                "recorded_experimental_wsa_lu2": recorded_wsa,
                 "expected_experimental_wsa_lu2": expected_wsa,
                 "expected_analytic_area_lu2": expected_analytic,
                 "area_matches_experimental_wsa": area_error <= 1.0e-12,
```

## Limitations and checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- Independent model or human review was not performed.

## Disposition

**Request changes** to the X48 normalization label and denominator. The repair proposal is pending independent review; the executor does not self-approve engineering usability.

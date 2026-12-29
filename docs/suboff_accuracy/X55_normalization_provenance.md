# X55 — C_T area-convention provenance audit

## Scope and method

Read-only audit of the frozen case, X01 area evidence, X48 force-history coefficients, and four raw benchmark runs. The analytic bare-hull area is recomputed by two derivative-free frustum sums with Richardson extrapolation; the production helper is a cross-check. No solver step or remote job is used.

## Area conventions

| convention | area (m²) | relative to analytic |
|---|---:|---:|
| analytic bare hull | 5.991554691192 | 0 |
| experimental WSA | 5.998000000000 | +0.107573228% |
| πDL, solver radius | 6.955763269709 | +16.092794412% |
| πDL, DARPA diameter | 6.951867020311 | +16.027765390% |
| L² | 18.974736000000 | +216.691359388% |

Independent analytic area: **5.991554691192 m²**; relative difference from X01: **5.577e-11**.

## X48 force-history cases

| case | recorded area (lu²) | analytic area (lu²) | recorded C_T | analytic-basis C_T | increase |
|---|---:|---:|---:|---:|---:|
| L12_uniform | 45.519052281 | 45.470138585 | 4.27826234212 | 4.28286460704 | +0.107573228% |
| L12_rest | 45.519052281 | 45.470138585 | 4.26195686815 | 4.26654159274 | +0.107573228% |
| L20_uniform | 126.441811891 | 126.305940514 | 2.31860873 | 2.32110293227 | +0.107573228% |
| L20_rest | 126.441811891 | 126.305940514 | 2.29182536263 | 2.29429075316 | +0.107573228% |

All **4/4** X48 cases use the experimental WSA. Re-expressing the same force with the canonical analytic area increases C_T by **+0.107573228%**; the recorded WSA-basis value has relative bias **-0.107457633%**.

## Raw benchmark runs

| run | recorded reference area (lu²) | analytic area (lu²) | relative error |
|---|---:|---:|---:|
| S0-A1 | 505.223761416 | 505.223762054 | 1.264e-09 |
| S0-A1-G0 | 284.188365796 | 284.188366156 | 1.264e-09 |
| S0-A3 | 505.223761416 | 505.223762054 | 1.264e-09 |
| S0-A5 | 505.223761416 | 505.223762054 | 1.264e-09 |

**4/4** raw benchmark runs use the canonical analytic area.

## Findings and disposition

- **X55-F1 (major, blocking=True)**: X48 labels its WSA-normalized coefficients as protocol-basis C_T, but the frozen protocol/SP0 and all four raw benchmark runs use the analytic bare-hull area. Remediation: Relabel X48 coefficients as experimental-WSA diagnostics or recompute them with the analytic bare-hull area before any protocol comparison.
- **X55-N1 (note, blocking=False)**: benchmark_meta.wsa_m2 remains 5.998 m2 while configuration.reference_area_convention and result.reference_area use the analytic area; downstream consumers must use result.reference_area. Remediation: Document the metadata field as experimental reference data, not solver normalization.

Gate result: **FAIL**. Blocking findings: 1.

## Limits

This audit does not run the solver, assess stationarity, or validate any C_T against the experiment. The X48 values are short transient diagnostics. Independent review is pending.

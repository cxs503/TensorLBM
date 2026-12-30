# X237 — X104 C_T(Re) ladder evidence-contract audit

## 1. Case and frozen criteria

The target is the archived six-point AFF-1 bare-hull C_T(Re)/(1+k) ladder. The frozen source is the repository Table 14 transcription; no experimental value is re-transcribed and no solver is run.

## 2. Method

- Pin the X104 implementation, tests, archived JSON/Markdown, Table 14 source, and analytic-area source by SHA-256.
- Rebuild the canonical report and compare the archived object field by field.
- Recompute V, Re, C_T, ITTC-1957 C_F, and (1+k) with 60-digit Decimal arithmetic.
- Apply 12 predeclared single-defect mutations to X104 `_check` and the X237 strict gate.
- Accept six legal controls that change only JSON serialization.

## 3. Results

- X104 false accepts: **12/12**.
- X237 strict rejections: **12/12**.
- X237 legal-control accepts: **6/6**.
- Independent points reproduced: **6/6**; maximum relative error **3.16818745541234436202093886959354362640118114417101018890161E-16** (gate 1e-12).

| mutation | path | X104 rc | X237 accepted |
|---|---|---:|---:|
| M01_rho_water | `inputs.rho_water_kg_m3` | 0 | False |
| M02_nu_water | `inputs.nu_water_m2_s` | 0 | False |
| M03_model_length | `inputs.length_m` | 0 | False |
| M04_wetted_area | `inputs.wetted_area_m2` | 0 | False |
| M05_source_identity | `inputs.source` | 0 | False |
| M06_raw_resistance | `points.0.resistance_n` | 0 | False |
| M07_raw_speed | `points.1.speed_knots` | 0 | False |
| M08_derived_speed_mps | `points.2.speed_mps` | 0 | False |
| M09_derived_re | `points.3.re` | 0 | False |
| M10_derived_cf | `points.4.c_f` | 0 | False |
| M11_summary_spread | `form_factor_stats.spread_max_minus_min` | 0 | False |
| M12_anchor_re | `main_anchor.re_computed` | 0 | False |

### Independent anchor recomputation

- Re = 11647000.0000000000817365066272182946152582804298739867456323
- C_T = 0.00315111830958649757106836551608398201964276757890879246007622
- frozen C_T reference = 0.003142
- relative difference = 0.290207179710298251698456909101910236879935675009308086448759%

## 4. Findings

- **HIGH X237-F1** — X104 --check rebuilds from source and does not validate the archived JSON; _check accepts source, raw-field, derived-field, summary, and anchor mutations.
- **HIGH X237-F2** — The archived report is not bound to Table 14 source identity or physical-input semantics; coherent single-field changes remain accepted by the legacy checker.
- **MEDIUM X237-F3** — Derived and summary fields are not independently recomputed by the legacy checker, so stored values can diverge from their defining inputs.
- **INFO X237-F4** — The canonical six-point arithmetic is independently reproduced from the repository Table 14 source.

## 5. Limitations and error judgment

- Same-executor limitation; independent review is pending.
- No physical C_T error against experiment is evaluated; the answer to `<3%` is **not evaluated**, not passed.
- The wetted-area value is source-hash bound but not independently re-derived.
- No solver step, remote job, or node-hour was used.

## 6. Disposition

`REQUEST_CHANGES_TO_X104_ARCHIVED_EVIDENCE_CHECK_BEFORE_REUSE`

Reproduce with `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x237_x104_ladder_evidence_audit.py --check`.

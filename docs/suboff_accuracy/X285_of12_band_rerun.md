# X285 — verification-debt re-run of X181 OF12 reference band

Pure recomputation on the current checkout: re-run of the X181 band tool plus an
independent recompute of the conversion arithmetic (no solver step, no remote job).

## Verdict

- verdict: **PASS** (tolerance rel <= 1e-12)
- re-run exit code: 0

## Input drift (committed sha256 vs current)

| input | path | changed |
|---|---|---|
| source_json | `docs/suboff_accuracy/X181_of12_band_source.json` | no |
| experimental_example | `examples/suboff_experimental_resistance.py` | no |
| sp0_document | `docs/suboff_accuracy/SP0_state_of_the_art.md` | no |
| sp0_analysis | `docs/suboff_accuracy/SP0_analysis.json` | no |
| lbm_archive | `docs/suboff_accuracy/X02_literature_table.json` | no |
| lbm_results | `benchmarks/LBM-SUBOFF-BENCH/results.json` | no |
| lbm_h2_archive | `docs/suboff_accuracy/H2_archived_reanalysis.json` | no |

## Committed vs re-run (numeric leaves)

- numeric fields compared: 306
- max relative diff: 0.0
- mismatches > tol: 0

## Independent recompute (raw source JSON, no x181 functions)

- frontal area pi*D^2/4 (D=0.508 m): 0.202682991639 m^2
- dynamic pressure 0.5*rho*U^2 (rho=998.2, U=3.046): 4630.707696 Pa
- max rel diff vs re-run output: 3.430e-15

| record | Cd_frontal | F_N (recomputed) | C_T wetted (recomputed) | dev vs 87.40 N % |
|---|---:|---:|---:|---:|
| of12:382279 | 0.091811496 | 86.171120015 | 0.003105809703615 | -1.406041 |
| of12:404467 | 0.091734124 | 86.098501311 | 0.003103192354821 | -1.489129 |
| of12:835814 | 0.091320777 | 85.710547999 | 0.003089209605606 | -1.933011 |
| of12:1379617 | 0.091206551 | 85.603339394 | 0.003085345555518 | -2.055676 |
| standalone:64512 | 0.093804546 | 88.041728362 | 0.003173230825147 | 0.734243 |
| standalone:94208 | 0.092497194 | 86.814692631 | 0.003129005573359 | -0.669688 |
| standalone:153600 | 0.092246501 | 86.579400783 | 0.003120525102111 | -0.938901 |
| standalone:192000 | 0.091907830 | 86.261535802 | 0.003109068501097 | -1.302591 |

## Band summary (4 OF12 meshes, wetted-area basis)

- C_T min/max: 0.003085345555518 / 0.003105809703615
- center: 0.003095577629567; width: 2.046e-05 (0.6611% of center)
- center deviation from experimental anchor 0.0031420662705313055: -1.4796%
- RANS band at Re_L=1.3218e7 vs LBM main anchor Re_L=1.1647e7: side-by-side deviation only, no Re correction, no validation verdict.

## Scope and limits

- 0 solver steps, 0 remote jobs, 0 GPU jobs; no physical validation verdict is claimed.
- The RANS band and the LBM main anchor differ in Reynolds number; the deviation above
  is reported side by side only (reference qualification: RANS k/omega first-order,
  four converged meshes, Re_L=1.3218e7; experimental anchor is the in-repo transcription
  of Liu & Huang 1998 Table 14, grade C).
- Pending independent review; the executor does not self-approve.

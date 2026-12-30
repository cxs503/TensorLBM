# DONE — X218 audits X212 snapshot binding: 12/12 false accepts, 12/12 strict rejections

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Case introduction

The target is the H5-r2 stair/BFL evidence chain at Re=1000 and Ma=0.1 for three hull lengths (L=60, 90, 120 lattice units). Each length has one stair run and one boundary-layer-fraction (BFL) run. The scientific question is whether a paired C_T difference can enter the SP1 error budget only after each run_id is bound to its frozen configuration and raw evidence.

| Run | L | Wall | C_T | Raw samples | Stationary |
|---|---:|---|---:|---:|:---:|
| `sah5r2_re1e3_L060_bfl` | 60 | bfl | 0.0776920045093 | 1249 | True |
| `sah5r2_re1e3_L060_stair` | 60 | stair | 0.0778414452431 | 1249 | True |
| `sah5r2_re1e3_L090_bfl` | 90 | bfl | 0.0760897522429 | 1873 | True |
| `sah5r2_re1e3_L090_stair` | 90 | stair | 0.0775754201688 | 1873 | True |
| `sah5r2_re1e3_L120_bfl` | 120 | bfl | 0.0755342770192 | 2497 | True |
| `sah5r2_re1e3_L120_stair` | 120 | stair | 0.0749811399455 | 2497 | True |

The table is injected from `docs/suboff_accuracy/X206_h5r2_canonical_snapshot.json`; no C_T value is hand-copied. These are Re=1000 evidence-chain values, not AFF-1 experimental-reference results.

## 2. Method

- Frozen target: X212 commit `9e97936922d40bd267a589d8e7669a90e3399f21`; SHA256 `89adea0595f12ad2acb0437252b793ab7503ae5332a5f669123a984773c640a7`.
- The audit executes X212 unchanged on the X209 identity-normalized control. This synthetic control aligns two known baseline pair-identity defects and is not a repair of archived evidence.
- Twelve predeclared paired single-concept mutations cover backend, threads, wall budget, grid parity, analytic displacement/Cb, wetted area/force/raw-force scaling, reference notes, analytic shape metadata, area method, and warmup/sample timestamps.
- X218 binds 13 fields per active run_id: schema, run_id, source commit, runner hash, status, termination reason, C_T normalization, complete parameters, geometry, force, stationarity, ordered samples, and conservation.
- Equality is type-strict and bit-strict for finite floats; dictionary order is irrelevant while list order is preserved.
- Legal controls test canonical numeric mode, identity-normalized full mode, reversed run order, harmless metadata, timestamps, wall-time metadata, and an ignored smoke run.

## 3. Results

| ID | Mutation | X212 accepted | X218 accepted | X218 binding reason |
|---|---|:---:|:---:|---|
| M01 | both L60 backend labels changed from c to python while remaining pair-identical | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:parameters |
| M02 | both L90 thread counts changed from 32 to 64 | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:parameters |
| M03 | both L120 wall budgets changed from 3300 s to 1 s | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:parameters |
| M04 | both L60 grid-parity declarations changed | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:parameters |
| M05 | both L90 analytic displacements and Cb values increased by 1 percent with aliases recomputed | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry |
| M06 | both L120 wetted areas, force denominators, and raw forces scaled by 1 percent | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:force, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:force, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:samples |
| M07 | both L60 reference notes replaced by an unsupported accuracy claim | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:force, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:force |
| M08 | both L60 analytic bow fractions increased by 0.01 | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:geometry |
| M09 | both L90 analytic stern fractions increased by 0.01 | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry |
| M10 | both L120 analytic r_over_l values increased by 0.001 | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:geometry |
| M11 | both L90 analytic wetted-area methods changed | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry |
| M12 | both L120 warmup/completed/requested steps and sample timestamps shifted by 20 | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:stationarity, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:stationarity |

- X212 false accepts: **12/12**.
- X218 mutation rejections: **12/12**.
- X218 legal controls accepted: **7/7**.
- X218 prior X206/X209/X211/X212 mutation rejections: **56/56**.
- X218 malformed-container rejections: **3/3**.
- Independent canonical binding check: **0 mismatches** across **78** field comparisons.

## 4. Figure

Figure 1 is embedded in the published report figure payload.

Figure 1. Left: X212 accepts all 12 coherent paired mutations while X218 rejects all 12. Right: cumulative rejection/acceptance counts for new mutations, legal controls, prior mutations, and malformed probes. No field cloud is shown because this is a static evidence-chain audit with no solver field data.

## 5. Notes and limitations

- Pilot deviation: the originally predeclared bare-hull wetted-area alias mutation was rejected by X212 and recorded as falsified before the main audit. It was replaced by a reference-note mutation; thresholds were not relaxed.
- The identity-normalized control is synthetic and must not be interpreted as repaired physical evidence.
- No solver steps, remote jobs, GPU jobs, field replay, grid-convergence study, high-Re pair, or experimental C_T comparison were performed.
- Same executor and repository; different-model independent review remains required.
- Disposition: **REQUEST_CHANGES to X212 before its strict gate is reused in SP1; X218 companion gate pending independent review.**

## 6. Error judgment

| Quantity | Reference | Deviation / result | Judgment |
|---|---|---|---|
| X212 mutation rejection | Required 12/12 | 0/12 rejected; 12/12 false accepts | Material evidence-chain defect |
| X218 mutation rejection | Required 12/12 | 12/12 rejected | Audit criterion met; independent review pending |
| X218 legal controls | Required 7/7 | 7/7 accepted | Audit criterion met; independent review pending |
| Physical C_T versus AFF-1 | C_T_exp=0.003142 at Re_L=1.1647e7 | Not evaluated: this audit uses Re=1000 H5-r2 evidence and no experimental reference | **Whether <3%: not applicable / not evaluated** |

The audit supports a defect finding and a stricter companion gate; it does not establish engineering usability or physical accuracy.

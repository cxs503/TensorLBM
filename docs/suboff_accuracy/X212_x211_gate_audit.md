# X212 residual adversarial audit of the X211 H5-r2 strict gate

Generated: 2026-12-30T16:57:59.845823+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Scope and method

Frozen X211 commit: `d9684e7c8f67cd89a858b2d456b03a10beecb61c`.
X211 SHA256: `e562cc242bc712909d2a1b17b287b5c79c1312a1076ca27bb646e9e99c73bb99`; X209 SHA256: `a4d90251c9bf82bb9f134a35fc2c7c430ed86fba4cf0898e7da9edcb238b6ffc`; X206 gate SHA256: `50943e3770376e1ded58d9c8dd4c8954c9481d0f55f4f59fa0a0311ebe81f57e`; snapshot SHA256: `3e4bf331d304c39f3fff6c04f0ed6c56c70cc2f0ff2a87c1cf87bebe90712e3a`.
The audit executes X211 on six compact archived Re=1e3 stair/BFL records, applies twelve new residual semantic mutations and three malformed-container probes, re-runs the twelve X211 mutations as cumulative regressions, and checks seven legal controls. No solver steps or remote jobs are used.

## 2. Canonical controls

Canonical numeric control accepted by X212: `True`.
Identity-normalized full control accepted by X212: `True`.
Independent canonical checks: `{"control_volume_mismatches": 0, "max_analytic_cb_relative_difference": 5.32054752274155e-05, "max_initial_mass_relative_difference": 1.4610655258667041e-07}`.

## 3. Residual mutation matrix

| ID | Single-concept mutation | X211 accepted | X212 accepted | X212 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| M01 | run_id labels permuted across lengths | True | False | sah5r2_re1e3_L060_stair:run_id_length_mismatch, sah5r2_re1e3_L090_stair:run_id_length_mismatch | `{"run_ids": {"sah5r2_re1e3_L060_bfl": [60.0, "bfl"], "sah5r2_re1e3_L060_stair": [90.0, "stair"], "sah5r2_re1e3_L090_bfl": [90.0, "bfl"], "sah5r2_re1e3_L090_stair": [60.0, "stair"], "sah5r2_re1e3_L120_bfl": [120.0, "bfl"], "sah5r2_re1e3_L120_stair": [120.0, "stair"]}}` |
| M02 | source_commit pair replaced by another allowed commit | True | False | sah5r2_re1e3_L060_bfl:source_commit_not_bound_to_snapshot, sah5r2_re1e3_L060_stair:source_commit_not_bound_to_snapshot | `{"source_commits": {"sah5r2_re1e3_L060_bfl": "1f222524e", "sah5r2_re1e3_L060_stair": "1f222524e", "sah5r2_re1e3_L090_bfl": "f41686f3d", "sah5r2_re1e3_L090_stair": "f41686f3d", "sah5r2_re1e3_L120_bfl": "f41686f3d", "sah5r2_re1e3_L120_stair": "f41686f3d"}}` |
| M03 | control-volume x bounds shifted by one cell | True | False | sah5r2_re1e3_L090_bfl:control_volume_bounds_identity, sah5r2_re1e3_L090_stair:control_volume_bounds_identity | `{"bounds_L90": {"bfl": {"x0": 57, "x1": 162, "y0": 23, "y1": 50, "z0": 23, "z1": 50}, "stair": {"x0": 57, "x1": 162, "y0": 23, "y1": 50, "z0": 23, "z1": 50}}}` |
| M04 | control-volume margin changed to 999 | True | False | sah5r2_re1e3_L060_bfl:control_volume_margin_identity, sah5r2_re1e3_L060_stair:control_volume_margin_identity | `{"margin_L60": 999}` |
| M05 | hull center x/y moved outside the grid | True | False | sah5r2_re1e3_L120_bfl:control_volume_bounds_identity, sah5r2_re1e3_L120_bfl:hull_center_grid_identity, sah5r2_re1e3_L120_stair:control_volume_bounds_identity, sah5r2_re1e3_L120_stair:hull_center_grid_identity | `{"center_L120": [-1.0, -1.0, 0.0]}` |
| M06 | domain scaling x component made negative | True | False | sah5r2_re1e3_L090_bfl:domain_scaling_identity, sah5r2_re1e3_L090_bfl:domain_scaling_positive, sah5r2_re1e3_L090_bfl:physical_domain_scaling_identity, sah5r2_re1e3_L090_bfl:physical_domain_scaling_positive, sah5r2_re1e3_L090_stair:domain_scaling_identity, sah5r2_re1e3_L090_stair:domain_scaling_positive, sah5r2_re1e3_L090_stair:physical_domain_scaling_identity, sah5r2_re1e3_L090_stair:physical_domain_scaling_positive | `{"domain_scaling": [-3.0, 0.8, 0.8], "physical_domain_scaling": [-3.0, 0.8, 0.8]}` |
| M07 | analytic displacement increased by 1 percent | True | False | sah5r2_re1e3_L060_bfl:analytic_displacement_cb_identity, sah5r2_re1e3_L060_stair:analytic_displacement_cb_identity | `{"displacement_L60": 1847.5526}` |
| M08 | bare-hull wetted-area alias changed to 999 | True | False | sah5r2_re1e3_L120_bfl:analytic_bare_hull_area_alias, sah5r2_re1e3_L120_stair:analytic_bare_hull_area_alias | `{"bare_hull_area_L120": 999.0}` |
| M09 | analytic hull type changed to appendage | True | False | sah5r2_re1e3_L090_bfl:analytic_hull_type, sah5r2_re1e3_L090_stair:analytic_hull_type | `{"hull_type_L90": "appendage"}` |
| M10 | initial/final mass scaled by two with drift preserved | True | False | sah5r2_re1e3_L060_bfl:conservation_initial_mass_grid_identity, sah5r2_re1e3_L060_stair:conservation_initial_mass_grid_identity | `{"final_mass": 864390.6875, "initial_mass": 864359.9375, "mass_drift_pct": 0.003557545724404887}` |
| M11 | BFL diagnostics removed from a BFL pair | True | False | sah5r2_re1e3_L090_bfl:bfl_diagnostics_missing | `{"bfl_L90": null}` |
| M12 | BFL q range inverted | True | False | sah5r2_re1e3_L120_bfl:bfl_q_order | `{"q_max": 1.0, "q_min": 2.0}` |

## 4. Malformed-container probes

| ID | Probe | X211 crashed | X212 accepted | X212 reasons |
|---|---|:---:|:---:|---|
| R01 | parameters container set to null | True | False | x211_evaluation_error:AttributeError |
| R02 | geometry container set to null | True | False | x211_evaluation_error:AttributeError |
| R03 | force container set to null | True | False | x211_evaluation_error:AttributeError |

## 5. Cumulative X211 mutation regressions

| ID | X211 mutation | X212 accepted | X212 additional reasons |
|---|---|:---:|---|
| M01 | both L60 stationarity block sizes set to one sample and summaries recomputed | False | — |
| M02 | both L90 physical flow-through step counts halved with ratios recomputed | False | — |
| M03 | both L60 primitive voxel/analytic Cb fields removed | False | — |
| M04 | both L90 voxel solid-cell counts set to -1 | False | — |
| M05 | both L120 voxel solid-cell counts set above cells_total | False | — |
| M06 | both L60 voxel solid-cell counts set to non-integer 1.5 | False | — |
| M07 | both L90 nested analytic Cb values incremented by 0.01 | False | sah5r2_re1e3_L090_bfl:analytic_displacement_cb_identity, sah5r2_re1e3_L090_stair:analytic_displacement_cb_identity |
| M08 | both L120 nested analytic wetted areas incremented by 1 lu^2 | False | sah5r2_re1e3_L120_bfl:analytic_area_alias, sah5r2_re1e3_L120_bfl:analytic_bare_hull_area_alias, sah5r2_re1e3_L120_stair:analytic_area_alias, sah5r2_re1e3_L120_stair:analytic_bare_hull_area_alias |
| M09 | both L60 mass-drift summaries set to 999 percent | False | sah5r2_re1e3_L060_bfl:mass_drift_identity, sah5r2_re1e3_L060_stair:mass_drift_identity |
| M10 | both L90 sample intervals set to fractional 20.5 | False | — |
| M11 | both L120 warmup/completed/requested steps made fractional with ratios recomputed | False | — |
| M12 | both L60 expected stationarity block counts made float 8.0 | False | — |

## 6. Legal controls

| ID | Control | Pair identity required | X211 accepted | X212 accepted |
|---|---|:---:|:---:|:---:|
| C01 | canonical numeric control | False | True | True |
| C02 | identity-normalized canonical full control | True | True | True |
| C03 | reversed run order | True | True | True |
| C04 | harmless top-level metadata | True | True | True |
| C05 | timestamp metadata changed | True | True | True |
| C06 | wall-time metadata changed | True | True | True |
| C07 | extra smoke run ignored | True | True | True |

## 7. Findings

- **X212-F1 HIGH (confirmed)** — M03-M05 are accepted after shifting the force-control box, changing its margin, or moving the hull center outside the grid. Remediation: Recompute hull center from grid parity and recompute margin/bounds from L, D, center, half-domain flag, and grid extents.
- **X212-F2 HIGH (confirmed)** — M01 permutes run_id labels across lengths and M02 assigns another allowed source commit to a pair; both remain accepted. Remediation: Bind each active run_id to its frozen configuration and source_commit by snapshot identity.
- **X212-F3 HIGH (confirmed)** — M07-M09 are accepted after changing analytic displacement, the bare-hull wetted-area alias, or the hull type. Remediation: Recompute analytic Cb from displacement and L/D, bind all wetted-area aliases, and require bare-hull type/scale/scope fields.
- **X212-F4 HIGH (confirmed)** — M10 doubles initial/final mass while preserving mass drift and remains accepted. Remediation: Bind initial mass to cells_total within floating-point tolerance and require positive finite initial/final mass.
- **X212-F5 HIGH (confirmed)** — M11 removes BFL diagnostics and M12 inverts the q range; both remain accepted. Remediation: Require BFL diagnostics for BFL runs, null diagnostics for stair runs, positive link count, and ordered finite q statistics.
- **X212-F6 MEDIUM (confirmed)** — M06 makes the x domain scaling negative in both scaling fields and remains accepted. Remediation: Require positive finite domain scalings [3.0, 0.8, 0.4/0.8] in hull-length units and physical scaling [3.0, 0.8, 0.8].
- **X212-F7 MEDIUM (confirmed)** — R01-R03 trigger uncaught AttributeError in X211 rather than a structured rejection. Remediation: Catch all ordinary evaluation exceptions at the wrapper boundary and return a fail-closed result.

## 8. Verification and limits

X211 residual false accepts: `12/12`; X212 residual rejections: `12/12`.
X212 legal controls accepted: `7/7`; malformed X211 crashes: `3/3`; X212 malformed rejections: `3/3`.
X212 cumulative X211 mutation rejections: `12/12`.
Disposition: **REQUEST_CHANGES to X211 before its strict gate is reused in SP1; X212 companion gate is pending independent review**.
No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.

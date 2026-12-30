# X211 adversarial audit of the X209 H5-r2 strict gate

Generated: 2026-12-30T16:37:42.881185+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Scope and method

Frozen X209 commit: `9e86e24def1388bfa8e6aae01afcfa5f6a0b97cc`.
X209 SHA256: `a4d90251c9bf82bb9f134a35fc2c7c430ed86fba4cf0898e7da9edcb238b6ffc`; X206 gate SHA256: `50943e3770376e1ded58d9c8dd4c8954c9481d0f55f4f59fa0a0311ebe81f57e`; snapshot SHA256: `3e4bf331d304c39f3fff6c04f0ed6c56c70cc2f0ff2a87c1cf87bebe90712e3a`.
The audit executes the frozen X209 wrapper on six archived Re=1e3 stair/BFL artifacts, applies 12 predeclared single-concept mutations plus seven legal controls, and layers independent physical-FTT, block-duration, primitive-geometry, conservation, and type checks. The identity-normalized control is synthetic gate isolation only and does not repair archived evidence.

## 2. Canonical controls

Canonical numeric control accepted by X211: `True`.
Identity-normalized full control accepted by X211: `True`.

## 3. Mutation matrix

| ID | Single-concept mutation | X209 accepted | X211 accepted | X211 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| M01 | both L60 stationarity block sizes set to one sample and summaries recomputed | True | False | sah5r2_re1e3_L060_bfl:flowthrough_block_duration, sah5r2_re1e3_L060_stair:flowthrough_block_duration | `{"block_duration_steps": 20, "block_size_samples": 1, "expected_blocks": 1249, "flow_through_steps": 3117.6914536239788, "sample_interval": 20}` |
| M02 | both L90 physical flow-through step counts halved with ratios recomputed | True | False | sah5r2_re1e3_L090_bfl:flowthrough_block_duration, sah5r2_re1e3_L090_bfl:physical_ftt_identity, sah5r2_re1e3_L090_stair:flowthrough_block_duration, sah5r2_re1e3_L090_stair:physical_ftt_identity | `{"derived_flow_through_steps": 4676.537180435968, "stored_flow_through_steps": 2338.268590217984}` |
| M03 | both L60 primitive voxel/analytic Cb fields removed | True | False | sah5r2_re1e3_L060_bfl:analytic_cb_alias, sah5r2_re1e3_L060_bfl:analytic_cb_not_finite, sah5r2_re1e3_L060_bfl:voxel_cb_not_finite, sah5r2_re1e3_L060_stair:analytic_cb_alias, sah5r2_re1e3_L060_stair:analytic_cb_not_finite, sah5r2_re1e3_L060_stair:voxel_cb_not_finite | `{"has_analytic_cb": false, "has_voxel_cb": false}` |
| M04 | both L90 voxel solid-cell counts set to -1 | True | False | sah5r2_re1e3_L090_bfl:voxel_solid_cells_range, sah5r2_re1e3_L090_stair:voxel_solid_cells_range | `{"cells_total": 1438830, "voxel_solid_cells": -1}` |
| M05 | both L120 voxel solid-cell counts set above cells_total | True | False | sah5r2_re1e3_L120_bfl:voxel_solid_cells_range, sah5r2_re1e3_L120_stair:voxel_solid_cells_range | `{"cells_total": 1711080, "voxel_solid_cells": 1711081}` |
| M06 | both L60 voxel solid-cell counts set to non-integer 1.5 | True | False | sah5r2_re1e3_L060_bfl:voxel_solid_cells_not_int, sah5r2_re1e3_L060_stair:voxel_solid_cells_not_int | `{"cells_total": 432180, "voxel_solid_cells": 1.5}` |
| M07 | both L90 nested analytic Cb values incremented by 0.01 | True | False | sah5r2_re1e3_L090_bfl:analytic_cb_alias, sah5r2_re1e3_L090_stair:analytic_cb_alias | `{"nested_cb": 0.8019000000000001, "top_level_cb": 0.7919}` |
| M08 | both L120 nested analytic wetted areas incremented by 1 lu^2 | True | False | sah5r2_re1e3_L120_bfl:analytic_area_alias, sah5r2_re1e3_L120_stair:analytic_area_alias | `{"nested_area": 4547.98, "top_level_area": 4547.01385274294}` |
| M09 | both L60 mass-drift summaries set to 999 percent | True | False | sah5r2_re1e3_L060_bfl:mass_drift_identity, sah5r2_re1e3_L060_stair:mass_drift_identity | `{"computed_mass_drift_pct": 0.003557545724404887, "stored_mass_drift_pct": 999.0}` |
| M10 | both L90 sample intervals set to fractional 20.5 | True | False | sah5r2_re1e3_L090_bfl:sample_interval_not_int, sah5r2_re1e3_L090_stair:sample_interval_not_int | `{"sample_interval": 20.5}` |
| M11 | both L120 warmup/completed/requested steps made fractional with ratios recomputed | True | False | sah5r2_re1e3_L120_bfl:completed_steps_not_int, sah5r2_re1e3_L120_bfl:requested_steps_not_int, sah5r2_re1e3_L120_bfl:warmup_steps_not_int, sah5r2_re1e3_L120_stair:completed_steps_not_int, sah5r2_re1e3_L120_stair:requested_steps_not_int, sah5r2_re1e3_L120_stair:warmup_steps_not_int | `{"completed_steps": 62395.5, "requested_steps": 62395.5, "warmup_steps": 12471.5}` |
| M12 | both L60 expected stationarity block counts made float 8.0 | True | False | sah5r2_re1e3_L060_bfl:expected_stationarity_blocks_not_int, sah5r2_re1e3_L060_stair:expected_stationarity_blocks_not_int | `{"expected_stationarity_blocks": 8.0}` |

## 4. Legal controls

| ID | Control | Pair identity required | X209 accepted | X211 accepted |
|---|---|:---:|:---:|:---:|
| C01 | canonical numeric control | False | True | True |
| C02 | identity-normalized canonical full control | True | True | True |
| C03 | reversed run order | True | True | True |
| C04 | harmless top-level metadata | True | True | True |
| C05 | timestamp metadata changed | True | True | True |
| C06 | wall-time metadata changed | True | True | True |
| C07 | extra smoke run ignored | True | True | True |

## 5. Findings

- **X211-F1 HIGH (confirmed)** — M01 is accepted with block_size=1 sample: block duration=20 steps versus flow-through=3117.69145 steps and 1249 claimed blocks. Remediation: Require stationarity_block_samples * sample_interval to round to the physical flow-through step count and retain the >=8 complete-block lower bound.
- **X211-F2 HIGH (confirmed)** — M02 is accepted with stored flow-through=2338.26859 steps versus domain-length/u_in=4676.53718 steps. Remediation: Recompute physical flow-through steps from domain_lengths_lat[0] / u_in_lat and bind all warmup/sample ratios to that value.
- **X211-F3 HIGH (confirmed)** — M03 is accepted after both primitive Cb fields are removed; X209 skips its Cb identity check when either field is absent. Remediation: Require finite primitive voxel and analytic Cb values in [0,1] before recomputing the relative difference and validation flag.
- **X211-F4 HIGH (confirmed)** — M04-M06 are accepted with voxel_solid_cells=-1, cells_total+1, and 1.5 respectively. Remediation: Require a positive integer voxel_solid_cells no greater than cells_total.
- **X211-F5 MEDIUM (confirmed)** — M07 and M08 are accepted after nested analytic Cb and wetted-area values diverge from their top-level counterparts. Remediation: Bind nested analytic prismatic coefficient exactly and nested wetted area to the top-level value within a 0.001% relative rounding tolerance.
- **X211-F6 MEDIUM (confirmed)** — M09 is accepted with stored mass drift=999% versus recomputed=0.00355754572%. Remediation: Recompute mass_drift_pct from initial/final mass and require agreement.
- **X211-F7 MEDIUM (confirmed)** — M10-M12 are accepted with sample_interval=20.5, fractional step counts, and expected_stationarity_blocks=8.0. Remediation: Require integer, non-boolean step counts, sample interval, expected block count, and stationarity block size.

## 6. Verification and limits

X209 false accepts: `12/12`; X211 false accepts: `0/12`; X211 legal controls accepted: `7/7`.
Disposition: **REQUEST_CHANGES to X209 before its strict gate is reused in SP1; X211 companion gate is pending independent review**.
No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.

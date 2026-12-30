# X182 — adversarial audit of X169 soft-band geometry evidence

**Headline**: X169 accepts **16/16** predeclared semantic mutations; the X182 strict gate rejects **16/16** and accepts **4/4** legal controls.

## 1. Case and acceptance contract

The target is the X169 soft-band effective-geometry artifact for the SUBOFF bare hull. Its four force arms use L=20, Re=1000, u_in=0.06, eps=0.3/0.5/0.7/1.0, 100 steps, and 20 warmup steps. The geometry ladder covers L=20/30/40/60/120/240. The frozen experimental anchor is not used as a solver input here.

Acceptance requires independent reproduction of four force arms and six geometry points within 1e-12 relative difference, a predeclared mutation battery, legal controls, and a strict semantic gate. No physical drag error or engineering PASS is claimed.

## 2. Method

- Re-ran the production micro solver directly, without calling the target arm wrapper.
- Re-evaluated the production SDF-to-sigmoid mapping with an independently written, wider-window chunked geometry calculation.
- Re-derived every analysis field from the archived arms and geometry using independent log-log fits and inversion formulas.
- Applied 16 type-preserving semantic mutations, refreshed provenance hashes where required, and ran both the target check and X182 strict gate.
- Snapshotted the registered hypothesis and the conflicting shared-lane preregistration file without storing infrastructure paths.

## 3. Results

### 3.1 Independent numerical reproduction

- Force arms reproduced: **4/4**; maximum relative difference **0.000e+00**.
- Geometry points reproduced: **6/6**; maximum relative difference **0.000e+00**.
- These are reproduction differences against archived X169 values, not errors against the experimental C_T anchor.

### 3.2 Mutation and control matrix

| mutation | X169 accepts | X182 accepts |
|---|---:|---:|
| config_re | yes | no |
| config_u_in | yes | no |
| config_log_every | yes | no |
| config_area_ratio | yes | no |
| arm_re | yes | no |
| arm_u_in | yes | no |
| arm_warm | yes | no |
| arm_fx_last | yes | no |
| geom_cells_per_diameter | yes | no |
| geom_S_ratio | yes | no |
| geom_A_hard_ratio | yes | no |
| analysis_V_fit | yes | no |
| prediction_pass | yes | no |
| resolution_R2 | yes | no |
| eps_scan_budget | yes | no |
| tool_hash | yes | no |

| legal control | X169 accepts | X182 accepts |
|---|---:|---:|
| json_key_order | yes | yes |
| current_tool_hash | yes | yes |
| later_valid_timestamp | yes | yes |
| positive_timing_metadata | yes | yes |

### 3.3 Source and preregistration binding

- Archived target-tool hash matches current bytes: **false**.
- Original X169 check accepted: **true**.
- Prereg file matches registered hypothesis: **false**.
- Registered hypothesis SHA-256: `6e1b3d63243d76ce664d186d079b6868b1772a54cb2b3f08f3933e33c92d4394`.
- Shared-lane file SHA-256: `c8a2c50bc714369f00cb482ec14e3d85b8f3ab197afc00c65cfef42dab923abd`.

## 4. Severity-ranked findings

- **X182-F1 — high**: The target gate accepts unbound physical configuration and force-arm metadata after provenance rehash. Evidence: config_re/config_u_in/config_log_every/config_area_ratio and four arm mutations are accepted by the target check.
- **X182-F2 — high**: The target gate accepts unbound geometry ratios and analysis fields, including prediction verdicts and resolution uncertainty. Evidence: Three geometry, three analysis, and one tool-hash mutation are accepted by the target check.
- **X182-F3 — medium**: The artifact stores only a preregistration timestamp; the shared lane file and registered hypothesis are different predictions. Evidence: Prereg snapshot has two different SHA-256 values and matches_registered_hypothesis=false.
- **X182-F4 — medium**: The archived target-tool hash does not match the current target-tool bytes, and the target validator does not check it. Evidence: target.tool_hash_matches_current=false while the original target check is accepted.

## 5. Limitations and checks not run

- Same-executor audit; independent second-model review remains not run.
- No physical C_T accuracy, stationarity, grid-convergence, or engineering acceptance is claimed.
- The four force arms are transient micro runs and are not steady drag values.
- Geometry recomputation covers six predeclared points, not every archived grid point.
- No remote compute, concurrency, permissions, rollback, or large-allocation exhaustion test was run.

## 6. Error judgment and disposition

The key quantities reproduced from the production solver and geometry mapping differ from the X169 archive by at most 0.000e+00 (force arms) and 0.000e+00 (geometry points). The experimental C_T error is **not evaluated**, so no `<3%` or engineering-acceptance statement is made.

**Disposition: request changes.** Bind configuration, force-arm metadata, geometry ratios, all derived analysis fields, tool bytes, and preregistration content before the X169 geometry budget is used in SP1. Status: pending independent review.

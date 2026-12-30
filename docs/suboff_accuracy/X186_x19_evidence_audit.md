# X186 — adversarial audit of the X19 evidence gate

## 1. Case and contract

X19 recomputes variant-aware wetted-area normalizations for seven short X12 force arms. Its CLI offers `--check`, which should reject a saved evidence file that differs from the report recomputed from the authenticated raw extract. The audit contract is: canonical accepted, 16 predeclared semantic mutations rejected, and eight serialization-only controls accepted.

## 2. Method

The real X19 checker was replayed against the canonical file and each mutated saved file. A separate strict gate parses JSON without duplicate keys or non-finite constants, compares the complete object with type and float-bit sensitivity, ignores only top-level `wall_s`, authenticates `stable_sha256`, and binds the source path/commit/hash. Force arithmetic, summaries, and verdicts were independently recomputed; a separately coded 50,000-panel-per-segment frustum integration cross-checked geometry.

## 3. Results

| metric | result |
|---|---:|
| X19 canonical `--check` rc | 0 |
| X19 mutation false accepts | 16/16 |
| X186 strict mutation rejections | 16/16 |
| X186 legal controls accepted | 8/8 |
| independent force rows | 7 |
| independent arithmetic max relative error | 0.000e+00 |
| dense geometry max relative error | 8.133e-09 |

### Mutation replay

| id | severity | mutated field | X19 rc | X19 false accept | strict reject |
|---|---|---|---:|---|---|
| M01 | high | `summary/max_x12_relative_change` | 0 | True | True |
| M02 | high | `summary/sign_flip_tags` | 0 | True | True |
| M03 | high | `verdicts/x12_ct_elasticity_changed` | 0 | True | True |
| M04 | high | `all_pass` | 0 | True | True |
| M05 | high | `x12_recompute/rows/0/elasticity_variant` | 0 | True | True |
| M06 | high | `x12_recompute/rows/0/fx1` | 0 | True | True |
| M07 | medium | `x12_recompute/rows/0/stationary` | 0 | True | True |
| M08 | high | `x12_recompute/source/sha256` | 0 | True | True |
| M09 | high | `x12_recompute/source/commit` | 0 | True | True |
| M10 | high | `x12_recompute/source_payload_sha256` | 0 | True | True |
| M11 | high | `x12_recompute/rho0` | 0 | True | True |
| M12 | high | `analytic_scan/rows/0/area_elasticity_8000` | 0 | True | True |
| M13 | medium | `analytic_scan/mother_parity/0/relative_difference` | 0 | True | True |
| M14 | medium | `scope/solver_steps` | 0 | True | True |
| M15 | medium | `scope/note` | 0 | True | True |
| M16 | medium | `lane` | 0 | True | True |

### Legal controls

| control | strict accept |
|---|---|
| indent_2 | True |
| sorted_compact | True |
| ascii_escaped | True |
| extra_newlines | True |
| crlf | True |
| reversed_top_level_keys | True |
| zero_wall_time | True |
| changed_wall_time | True |

## 4. Figure

No field plot is included because this is a static evidence-integrity audit with zero solver steps; the mutation table and legal-control table are the complete result figures.

## 5. Findings and limitations

- **X186-F1 (HIGH) — Saved X19 evidence is not compared with the recomputed report.** X19 --check falsely accepted 16/16 predeclared saved-artifact mutations. Arbitrary saved numeric results, summaries, verdicts, and provenance can be changed while --check still reports PASS. Remediation: Compare the complete saved object to a fresh report, excluding only the documented non-deterministic wall_s field; authenticate the saved stable hash.
- **X186-F2 (HIGH) — Source and payload provenance are not authenticated by the X19 check.** M08-M11 changed source hash, source commit, payload hash, and density; all were falsely accepted. A saved report can claim a different raw source or normalization density without detection. Remediation: Bind the source path, source commit, source file hash, extract hash, and density to the audited values.
- **X186-F3 (MEDIUM) — Scope, stationarity, lane, and type semantics are unchecked.** M03, M04, M07, and M14-M16 were falsely accepted. A transient can be relabeled stationary, a failed report can be saved as all_pass, and bool/int confusion can pass silently. Remediation: Use duplicate-key-safe JSON parsing and recursive type-sensitive comparison; gate stationarity and scope fields explicitly.
- **X186-F4 (MEDIUM) — Existing X19 tests do not test saved-artifact tampering.** The target suite passes 20/20 while the real --check accepts all 16 saved-artifact mutations. The test suite checks extract tampering but not the evidence file that users actually consume. Remediation: Add saved-artifact mutation tests and legal serialization controls; keep the existing extract-tamper tests.

Checks not run:
- Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.
- Independent reproduction of the original X12 force histories.
- External primary-source verification of the experimental anchor.
- Different-model independent review.

Independence limitations:
- Same repository and executor; no different-model review.
- The target implementation is used to regenerate the canonical report and to replay its checker.
- Force arithmetic and summary logic are independently recomputed; geometry is cross-checked by a separately coded dense frustum integration.

## 6. Error judgment and disposition

The independent arithmetic maximum relative error is **0.000e+00**, below the predeclared `1e-12` threshold. The dense geometry cross-check maximum relative error is **8.133e-09**, below its separate `1e-6` quadrature tolerance. These are evidence-consistency errors, not errors against the SUBOFF experimental anchor; the question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.

**Disposition: REQUEST_CHANGES_TO_X19_EVIDENCE_GATE.** The strict gate passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.

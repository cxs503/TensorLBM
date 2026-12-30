# X161 findings — adversarial audit of the X157 strict evidence gate

## 2026-12-30T08:07:37Z — preregistered static audit complete

- Scope: pinned X157 commit `9bc1e908241c74c92b37922878724eec919afad9`; archived evidence replay; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.
- Preregistration predicted 11/11 evidence type false accepts and 7/14 canonical-injection false accepts. The observed predeclared results were **9/11** and **6/14**; one injection prediction mismatched. The original predictions and mutation list remain unchanged.
- **X161-F1 high / blocking — evidence type coercion.** X157 `check_evidence` false-accepted 9/11 predeclared mutations: integer-to-float, integer-to-boolean, boolean-to-integer/float, and float-to-integer coercions. The two `summary.node_hours` mutations added an unknown key and were correctly rejected.
- **X161-F2 high / blocking — canonical-case authority.** X157 `strict_validate_case` false-accepted 6/14 predeclared semantic mutations when the mutated case was supplied as `canonical_case`: three summary-value mutations and three embedded-check mutations. Missing `ct_over_cd_scaled_error` was explicitly rejected and falsified the predicted seventh bypass.
- **Post-observation supplementary probes.** X157 false-accepted 2/2 `scope.node_hours` type coercions and 2/2 additional missing-summary-field injections. These are labeled exploratory and do not revise the preregistration.
- X161 strict checker rejected 11/11 predeclared evidence mutations, 14/14 predeclared canonical injections, and all 4 supplementary probes; it accepted 4/4 harmless serialization controls.
- Regression: X161 pytest **57 passed**; combined X157+X161 pytest **122 passed, 0 failed, 0 skipped**. X161 `--check-evidence` rc=0; `--check-target` rc=1 with the X157 defect reproduced.
- Evidence: `docs/suboff_accuracy/X161_x157_strict_gate_audit.{json,md}`, `X161_prereg.json`, `X161_claim.md`; tool/tests under `tools/suboff_accuracy/`.
- Independence limitations: same executor and working-tree context; no second-model or human review. No solver step, new force history, remote compute, grid study, physical C_T acceptance, or engineering acceptance.
- Overstated claims avoided: the audit proves evidence-gate defects, not fabrication or physical inaccuracy of the simulated force. The X161 checker remains pending independent review.
- Disposition: **request changes** to X157 evidence type comparison and canonical-case authority before reuse in SP1. Status: **待独立复核**.

DONE — AD/FD verifier rejects 37/37 contract mutations with 0 crashes; 72 tests pass

# AD/FD evidence verifier adversarial audit

## 1. Case introduction
The multi-step AD/FD harness compares reverse-mode derivatives with central finite differences for periodic, boundary-closure, soft-solid and SUBOFF-style rollouts. Its archived evidence contains 12 directions, 10 gated directions and 110 FP32 floor points. The numerical gates were already strong, but the former `verify` recomputed derived numbers without binding direction identity, configuration, row schema or JSON value types.

## 2. Method
1. Reconstructed the verifier path independently and probed semantic mutations that preserve numerical rows.
2. Recorded the pre-fix behaviour of 37 predeclared mutations against the committed evidence.
3. Added a fail-closed contract layer: exact top-level/config/threshold/direction/row/summary keys; type-sensitive JSON equality; scenario-manifest binding; finite-number checks; boolean/integer separation; rejection of declared prior mismatches and non-PASS verdicts.
4. Kept the existing numerical re-derivation unchanged and reran the original harness tests plus new contract tests.

## 3. Results
| outcome | pre-fix | hardened |
|---|---:|---:|
| mutations | 37 | 37 |
| rejected | 2 | 37 |
| accepted with PASS | 29 | 0 |
| accepted with non-PASS | 1 | 0 |
| crashes | 5 | 0 |

The hardened verifier rejects all 37 mutations without a crash. The original numerical evidence still verifies with zero mismatches and retains `verdict=PASS`.

## 4. Figures
No field plot is included because this task audits an evidence contract rather than producing a new physical flow field. The outcome table above is generated directly from `baseline.json` and `fixed.json`; the raw per-mutation outcomes and first diagnostics are in those JSON files and their Markdown renderings.

## 5. Notes and limitations
- The audit mutates the existing archived numerical evidence; it does not claim a new LBM simulation or a new physical benchmark.
- The contract is intentionally tied to the current `SCENARIOS` manifest and schema. A future scenario addition must update the manifest and evidence together.
- Only the focused verifier test files were run; the full repository suite was not run.
- One third-party pytest deprecation warning remains and is not a test failure.

## 6. Error judgment
No new numerical reference error is introduced. The unchanged archived gates report FP64 maximum relative error 3.784449739e-09, AD32-versus-AD64 maximum relative error 1.203643756e-05, and maximum floor ratio 2.289137572 against the predeclared limit 4.0. The first two are far below 3%; the floor ratio is dimensionless and is judged against its own predeclared gate, not against a percentage physical-error criterion.

## Commands and evidence
- Pre-fix audit: `PYTHONPATH=$PWD/src:$PWD python3 tools/theme_adapp_1229_1917_21_verify_audit.py --output docs/theme_adapp_1229_1917_21/baseline.json --markdown docs/theme_adapp_1229_1917_21/baseline.md` — exit 0.
- Hardened audit: same command with `fixed.json` / `fixed.md` and `--require-rejected` — exit 0.
- Tests: `PYTHONPATH=$PWD/src:$PWD python3 -m pytest -q tests/test_theme_adapp_1229_1917_21_verifier_contract.py tests/test_theme_adapp_1229_1738_40_ad_fd_rollout.py` — exit 0; 72 passed, 0 failed, 0 skipped.
- Site self-check: every changed/new file reported `[]`.

## Resource account
Container-only structured verification; remote jobs 0; GPU jobs 0. Wall time from claim to report generation: 411 s. Tool-call count was not instrumented.

## Completion
已实测（容器内结构化审计与聚焦 pytest）；待独立复核。

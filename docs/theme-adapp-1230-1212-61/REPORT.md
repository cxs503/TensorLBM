# Full-geometry AD/FD evidence-gate adversarial audit

## 1. Case and contract
The audited artifact is the full SUBOFF solid AD/FD audit at L=20, FP64, Re=1000, u_in=0.06, epsilon=0.5, 30 steps from rest. The objective is the window-mean momentum-exchange drag coefficient. The predeclared physical configuration and canonical geometry baseline are treated as immutable evidence contracts.

## 2. Method
The audit loads the two canonical JSON artifacts, independently recomputes FD gradients from plus/minus losses, recomputes every derived metric/control/check from raw rows, and applies 33 predeclared semantic mutations. The original validator and the strict validator are run on the same mutated objects. No LBM solver rerun is performed.

## 3. Results
| quantity | result |
|---|---:|
| predeclared mutations | 33 |
| original-validator false accepts | 33/33 |
| strict-validator rejects | 33/33 |
| canonical integrity accepts | 2/2 |
| independent recompute max relative difference | 0 |

The diagnostic artifact has acceptance_pass=true. The original artifact has acceptance_pass=false because its predeclared h=1e-4 AD/FD gate failed; the strict integrity gate preserves that honest failure rather than rewriting it.

### Mutation results
| mutation | original accepted | strict rejected | first strict problem |
|---|---:|---:|---|
| config_L | True | True | config.L differs from the predeclared physical case |
| config_steps | True | True | config.steps differs from the predeclared physical case |
| config_re | True | True | config.re differs from the predeclared physical case |
| config_u_in | True | True | config.u_in differs from the predeclared physical case |
| config_epsilon | True | True | config.epsilon differs from the predeclared physical case |
| config_dtype | True | True | config.dtype differs from the predeclared physical case |
| config_init | True | True | config.init differs from the predeclared physical case |
| config_form | True | True | config.form differs from the predeclared physical case |
| config_threads | True | True | config.threads differs from the predeclared physical case |
| config_solver | True | True | config.solver differs from the predeclared physical case |
| config_fd_step_unsupported | True | True | FD step set differs from the predeclared audit contract |
| baseline_sail_scale | True | True | geometry baseline differs from canonical DiffParams defaults |
| parameter_values | True | True | full_ad_gemm: parameter values differ from the canonical baseline |
| eager_parameter_values | True | True | full_ad_eager: parameter values differ from the canonical baseline |
| bare_parameter_values | True | True | bare_ad_negative_control: parameter values differ from the canonical baseline |
| repeat_parameter_values | True | True | full_ad_gemm_repeat: parameter values differ from the canonical baseline |
| fd_plus_loss | True | True | FD gradient is not bound to plus/minus losses at 1e-05/sail_scale |
| fd_minus_loss | True | True | FD gradient is not bound to plus/minus losses at 1e-05/sail_scale |
| fd_gradient_consistent | True | True | FD gradient is not bound to plus/minus losses at 1e-05/sail_scale |
| fd_per_parameter_error | True | True | FD derived metrics mismatch at 1e-05 |
| fd_active_l2 | True | True | FD derived metrics mismatch at 1e-05 |
| controls_full_appendage | True | True | controls differ from raw AD runs |
| controls_bare_appendage | True | True | controls differ from raw AD runs |
| cross_gradient_max | True | True | cross-solver summaries differ from raw AD runs |
| source_commit_malformed | True | True | source commit is not a full lowercase commit id |
| source_adapter_path | True | True | adapter path mismatch |
| source_script_path | True | True | producer script path mismatch |
| eager_loss | True | True | GEMM/eager objective values differ beyond tolerance |
| eager_volume | True | True | full-geometry solid volumes differ across solver/repeat runs |
| repeat_volume | True | True | full-geometry solid volumes differ across solver/repeat runs |
| full_volume | True | True | full-geometry solid volumes differ across solver/repeat runs |
| generated_at_invalid | True | True | generated_at_utc is not a UTC ISO timestamp |
| wall_seconds_negative | True | True | wall_seconds is not finite and nonnegative |

## 4. Severity-ranked findings
1. **High — physical case not bound.** The original gate accepts changes to L, steps, Re, u_in, epsilon, dtype, initialization, form, threads, solver, and FD step. Evidence from a different numerical or physical case can be presented as the predeclared case.
2. **High — FD raw rows not bound to gradients.** The original gate never recomputes `(plus_loss-minus_loss)/(2*baseline*step)`. Both raw losses and a consistently updated gradient can be altered while the old gate remains green.
3. **High — geometry baseline not bound.** The original gate does not compare `baseline` or per-run `parameter_values` with canonical defaults, so the optimized geometry is ambiguous.
4. **Medium — derived report fields not fully checked.** Per-parameter FD errors, active relative L2, controls, and the cross-solver maximum gradient error can be changed without detection.
5. **Medium — provenance metadata incomplete.** Source paths and commit syntax are not checked; a valid-but-wrong commit remains undetectable without a trusted manifest.
6. **Low — cross-run metadata incompletely checked.** Eager loss and full-geometry volume are not bound across solver/repeat runs.

## 5. Checks not run and limitations
- Solver rerun: **not_run**. The audit validates archived internal consistency, not the physical truth of raw solver outputs.
- Experimental SUBOFF C_T comparison: **not_run**. No experimental reference is used.
- Grid/time-step convergence: **not_run**. This is an evidence-gate audit, not a convergence study.
- Independent different-model engineering verification: **not_run**; pending independent review.

## 6. Error judgment and disposition
Independent recomputation differs from canonical derived fields by at most 0 relative error, which is **<3%** and below the predeclared 1e-12 audit threshold. This is a numerical consistency result only; Experimental/reference C_T error is **not assessed**.

Disposition: **request changes to the original evidence gate**. The strict gate rejects all 33 predeclared mutations and accepts both canonical artifacts with their original acceptance semantics. The executor does not self-approve engineering usability.

# X304 audit report -- boundary-factor audit of the SP1 period-2 boundary-pump claim

Executor reading of `X304_boundary_factor.json` (machine evidence). Every number below is injected from that file; the prose is the executor's interpretation and is **pending independent review** (the executor does not self-approve).

## 1. What was audited

SP1 ranks the period-2 (Nyquist) instability of the SUBOFF wall-model LES runner as a boundary-driven grid-scale mode and proposes two candidate lines in the far-field block (sponge faces miss `x-`; the non-equilibrium far-field BC is applied a second time after the sponge). X299 ran the field-level fp32/fp64 control but did not adjudicate the boundary claim, and the second candidate line had never been run. X304 runs the predeclared five-arm fp64 factorial (prereg created 2026-12-31T15:59:41Z, before any arm).

## 2. Machine verdict and what fired

- predeclared verdict: **falsified**
- boundary treatment suppresses the field mode in arm(s) P1,P2: SP1's boundary-pump claim is supported at fp64, X304's hypothesis is falsified
- clause detail (the rule is a disjunction, so it fired on the growth-rate clause only): P1 {"growth_rate_clause": true, "amplitude_clause": false}, P2 {"growth_rate_clause": true, "amplitude_clause": false}
- baseline reproduction against the archived X299 arm B: g ratio 1, amplitude ratio 1 (harness comparison valid)
- archived X299 sponge invariance (arms C/B): g ratio 1.452, amplitude ratio 1.019 -> yes

## 3. What the evidence supports

1. **The far-field block is a late-time amplifier in the hull arms.** The production configuration P0 regrows in the last two 40-step blocks (late-window rate 0.0126/step, r2 0.772); removing the post-sponge far-field application (P1) turns this into a clean decay (-0.004736/step, r2 0.99) and adding the inlet sponge on top (P2) decays faster (-0.006526/step, r2 0.999). The last-block peak Nyquist amplitude is 0.04337 (P1) and 0.02751 (P2) of the P0 value.
2. **The block is not the pump of the mode over the bulk of the run.** P1 and P0 agree to 0.415% over the first eight blocks and first differ by more than 1% in block 10; the run-averaged coherent Nyquist map maximum is unchanged (1.0031 for P1, 0.99969 for P2).
3. **The inlet sponge acts immediately but weakly.** P2 differs from P0 from block 1 and is up to 25.7% lower over the first eight blocks.
4. **The hull-free channel does not remove the mode.** P3 saturates at a last-block rms of 0.000222 (40.55x the hull baseline) and the two candidate lines together (P4) give 0.0007574 (138.3x). See the confound in section 5.

- re-execution determinism (arms re-run under the final lane label): all identical = yes; per arm {"P0": {"series_identical": true, "analysis_identical": true}, "P1": {"series_identical": true, "analysis_identical": true}, "P2": {"series_identical": true, "analysis_identical": true}, "P3": {"series_identical": true, "analysis_identical": true}, "P4": {"series_identical": true, "analysis_identical": true}}

## 4. Reading for the SP1 mechanism ranking and the D1 stability gate

- The two SP1 candidate lines are a *late-time amplifier* fix, not a cure: at fp64 they change the sign of the late-window growth in the hull arms and lower the last-block peak amplitude by an order of magnitude, but they leave the first ~360 steps statistically identical and they do not reduce the mode in the hull-free channel.
- The residual pump is interior (collision kernel at the clamped tau_eff, wall-model forcing or the startup transient); X299/X302's tau_eff floor 0.5001 (delta_eff = 1e-4) is the prime suspect, not the far-field block.
- Consequence for D1 (for the coordinator, not a change of any registered standard): the stability gate must not be judged on the boundary fix alone; a 600-step micro run cannot show whether the P0 regrowth would continue past step 600.

## 5. Limits, confounds and what was not done

- 600 steps = 0.866 flow-through; every arm is non-stationary, no C_T is reported and no reference value is used (stationarity triple: not applicable / non-stationary).
- L=20 (about 2.3 cells per hull diameter): the mode amplitude is resolution dependent and nothing here is extrapolated to L=60 or L=90.
- The predeclared amplitude metric is the maximum of the run-averaged coherent Nyquist map, which is dominated by the early high-amplitude phase; that is why the predeclared amplitude clause did not fire while the post-hoc time-resolved diagnostic shows a large last-block reduction. This is a defect of the predeclared rule (a disjunction over a transient-sensitive growth rate and a time-averaged amplitude), recorded here rather than silently repaired.
- The channel arms are confounded: the harness channel mask puts two-cell walls at y=2..4, inside the y- sponge layer (width 8), so the channel arms mix the geometry factor with a sponge/wall overlap that the hull arms do not have. The channel comparison is therefore indicative only.
- fp64 only; the fp32 arms are X299's.
- The single-far-field variant is an in-memory one-line source patch; the checked-in runner is untouched and the patch is emitted as a minimal fix proposal for the coordinator.

## 6. Files

- `tools/suboff_accuracy/x304_boundary_factor.py` (harness, metrics, decision, check)
- `tools/suboff_accuracy/x304_test_boundary_factor.py` (pytest suite)
- `docs/suboff_accuracy/X304_arm_P0.json` .. `X304_arm_P4.json` (raw arms)
- `docs/suboff_accuracy/X304_boundary_factor.json` / `.md` (machine evidence)
- `docs/suboff_accuracy/X304_prereg.json` (sanitized copy of the blind prediction)

# Hypothesis Register — mission 33584

## Observation
R1 reports `C_I(E1,D_halfway)=1.512148` versus exact unsteady-Stokes `1.1596` at D=24, box=12D, KC=1, beta=100: +30.4% relative error against a 10% tolerance. D=16 gives 1.395845 (+20.4%). The reference was independently recomputed as 1.1596356513.

## Facts, assumptions, unknowns
- Facts: the flow solve is deterministic; R1 uses `boundary.compute_obstacle_forces`; the repository already documents and tests that this all-solid-node sum is biased on curved staircase bodies; a validated `momentum_exchange_wet_node_2d` exists; E2 and diameter/acceleration cross-checks do not remove the R1 discrepancy.
- Assumption: the benchmark's “Ladd momentum exchange (E1)” means the physical wet-node link estimator, not the legacy all-solid-node sum.
- Unknowns before the A1 run: the wet-node value on the identical D=24 trajectory; whether any residual exceeds 10%; the size of the D=16/D=24 estimator effect.

## Competing hypotheses
### H1 — E1 estimator defect (leading)
- Mechanism: summing `2 c_i f_i` over every direction at every solid cell includes solid-interior links. On a staircase cylinder these do not cancel as they do on a flat wall, biasing force high.
- Supporting evidence: `tests/test_momentum_exchange_2d.py` explicitly pins a ~30% legacy/wet-node discrepancy on a 2-D cylinder; R1 is +30.4% high.
- Disconfirming evidence: wet-node D=24 remains outside the 10% band, or wet-node and legacy agree on the same trajectory.
- Prediction: replacing E1 only moves `C_I` by roughly -30% while all flow diagnostics remain unchanged.

### H2 — Stokes-layer under-resolution
- Mechanism: at beta=100, `delta/R=0.112838`, only about 1.35 cells at D=24; BGK/halfway bounce-back may misresolve viscous added mass.
- Supporting evidence: R1 resolution ladder is non-convergent and E2 differs from E1.
- Disconfirming evidence: wet-node estimator passes at fixed D=24, or a resolution ladder converges to the reference.
- Prediction: error decreases smoothly with D and is not estimator-specific.

### H3 — forcing/time-integration or unit error
- Mechanism: Guo source implementation, acceleration normalization, or harmonic timing could distort amplitude/phase.
- Supporting evidence: measured `a0` is 0.9914 of nominal and measured beta/KC shift with staircase diameter.
- Disconfirming evidence: measured-a0 normalization and harmonic-order/window checks leave the discrepancy nearly unchanged.
- Prediction: a forcing/timing correction changes both E1 and E2 and improves measured similarity numbers.

### H4 — reference semantics or KC=1 nonlinearity
- Mechanism: exact linear unsteady Stokes may not represent a finite-amplitude KC=1 periodic-box experiment.
- Supporting evidence: force-fit residual is 0.151 and finite-box potential added mass differs from unity.
- Disconfirming evidence: the independently recomputed Stokes value matches the declared reference and the benchmark was explicitly designed for this comparison.
- Prediction: discrepancy persists across correct estimators and is not removable by an estimator-only change.

## Discriminating tests and costs
- T1 (cheapest, decisive for H1): run the same D=24 case with wet-node E1 and retain legacy E1 as a diagnostic on the identical trajectory (~5 min single-core).
- T2: repeat at D=16 (~2 min) to test whether the estimator correction resolves the resolution trend.
- T3 (only if needed): MRT/higher-resolution or forcing variant; not run unless T1 fails.

## Provisional ranking and rationale
1. H1 — highest plausibility and testability; magnitude and existing repository regression evidence match.
2. H2 — physically plausible but does not explain an estimator-specific ~30% bias as directly.
3. H4 — real limitation, but the reference semantics were predeclared and independently verified.
4. H3 — least supported because normalization/timing cross-checks are small.

## Next observation
Fetch baseline cluster run `cj14166`, then run A1 and compare wet-node versus legacy E1 on the same trajectory.

## Update history
- 2026-12-20: register created from R1 artifacts before A1 results were inspected.

## Update history (continued)
- 2026-12-20 A1 estimator-only run: on the production trajectory the wet-node and legacy E1 traces agree to `1.8e-15` maximum absolute difference at D=12; the loop zeroes solid-interior populations, so the R1 30.4% gap is **not** caused by the legacy all-solid-node sum. H1 is falsified for this case. A synthetic-state regression test preserves the general wet-node correctness fix.
- 2026-12-20 forcing control: replacing the shifted Guo source by an exactly momentum-conserving unshifted Guo source changes D=12 `C_I` from 1.4338625944 to 1.4338625970 (`2.6e-9` absolute). The unshifted attenuated source under-injects acceleration (`a0_meas/a0=0.0277`), confirming the shipped velocity shift is required. H3 is falsified as the cause of the gap.
- 2026-12-20 solver control: D=12 MRT + exact-momentum Guo gives `C_I=1.4946205307`, slightly above BGK 1.4338625944; it does not close the gap. A 10-period spin-up gives `C_I=1.3752382941` (still +18.6% vs 1.1596) with residual 0.141, so transient content explains only part of the discrepancy. H2 remains a limitation, not a complete explanation.
- 2026-12-20 box sensitivity: D=24 box=8D gives `C_I=1.2833143666` (+10.7%); box=12D gives 1.5121480190 (+30.4%). The declared box=12D result therefore cannot be replaced by the nearly passing box=8D arm.
- 2026-12-20 provisional update: H4 (linear unsteady-Stokes reference versus finite-Re/finite-KC full Navier–Stokes, compounded by unconverged spin-up and coarse Stokes layer) is now the leading explanation. The exact Stokes value remains mathematically verified; no reference/tolerance change is made.
- 2026-12-20 initial-condition control: a phase-shifted uniform-flow start (U=u0 at zero acceleration) gives D=12 C_I=1.4338094496 versus rest-start 1.4338625944, a 5.3e-5 change. Time-origin/initial-transient tuning is not a viable fix; H2 remains a limitation but not a controllable pass lever within the declared 2700 steps.
- 2026-12-20 initial-condition control (D=24): phase-shifted uniform-flow start gives C_I=1.5121641424 versus rest-start 1.5121480190 (1.6e-5 change). The optional phase hooks used only for this diagnostic were reverted; no production initial-condition change remains.
- 2026-12-20 long-spin-up control: D=24 after 20 transient periods gives C_I=1.3277377507 (+14.5%), residual 0.111. The 10→20 period change is only -0.0116, so spin-up explains part but not all of the R1 gap and does not provide a pass within the declared 2700 steps. H4 remains leading; H2 is a confirmed limitation rather than a complete fix.

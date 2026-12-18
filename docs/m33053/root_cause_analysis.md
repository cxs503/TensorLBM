# LBM-MCMP-POISEUILLE-M5 — R2 root-cause analysis (mission m33053)

## 1. Problem and reference provenance
- Case: SC-MCMP two-layer stratified Poiseuille flow, M=5 (tau_lower=1.0, tau_upper=3.0), ny=33, G_x=5e-5, G_12=-2.5, u_eq=viscous, force=guo, 30000 steps.
- Reference (verified, repo): closed-form two-layer solution at the measured half-way wall convention (H=ny-2=31, h=half-0.5=15.5) with the density-weighted mixture viscosity (nu_lower=0.7*(1/6)+0.3*(5/6)=0.36667, nu_upper=0.3*(1/6)+0.7*(5/6)=0.63333) -> Q_total=0.253010, u_interface=0.012136.
- Source: benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille + REPORT.md section 2 (wall-calibration control, M=0.5 single-phase).

## 2. Reproduction (R2, same as R1)
- Model: Q_mix=0.270327, u_interface=0.012597, interface_crossing=15.546, steady (30k=60k), stratified (phi_contrast=1.0), finite.
- rel error vs verified ref: Q +6.84% (>5% tolerance) -> FAIL.

## 3. Root cause (evidence-based)
The 'viscous' velocity coupling (u_visc=(rho1/tau1 u1 + rho2/tau2 u2)/(rho1/tau1+rho2/tau2)) does NOT enforce co-motion of the two components.

(a) The correct single-fluid mixture-momentum equation is (nu_mix u')' = -G (stress-continuous, co-moving limit). Its solution reproduces the verified reference to <0.1% for any interface width (0.2529-0.2536), i.e. the reference is the correct stress-continuous solution and is NOT a diffuse-interface artefact.

(b) The model's Q_mix=0.27033 is close to the *wrong* equation u''=-G/nu_mix (Q=0.2707 for a sharp step), i.e. the model is NOT solving the stress-continuous mixture equation.

(c) The two component momentum equations (nu_sigma u_sigma'' + G + (u_visc-u_sigma)/tau_sigma = 0) have NO co-moving solution when nu_1 != nu_2: co-motion would require u''=-G/nu_1 AND u''=-G/nu_2 simultaneously. Hence the components necessarily carry different velocities (measured: Q1=0.272484 vs Q2=0.263955, 3.1% apart), and Q_mix is biased above the single-fluid value.

(d) Solving the coupled 'viscous' system with the actual density profile gives Qmix=0.262653 (+3.8% above the single-fluid ref); the model is +2.9% above that (residual: SC interaction G_12=-2.5 + discrete/Guo effects). The bias is therefore intrinsic to the 'viscous' coupling, not a wall/viscosity-convention shift.

(e) At M=0.5 (tau_upper=0.75) the same bias is small (+0.85857% vs single-fluid), which is why the M=0.5-calibrated 'halfway+mixture' reference works there but not at M=5.

## 4. Fix attempts (all fail to reach <5% or break the case)
| configuration | Q_mix | vs ref | note |
|---|---|---|---|
| u_eq=viscous (baseline) | 0.270327 | +6.84% | FAIL |
| u_eq=mixture | 0.200518 | -20.8% | net-momentum source for unequal tau |
| u_eq=self | 0.465785 | +84% | components decoupled |
| G_12=-1.5 | 0.289891 | +14.6% | interface moves to 26.9 (not at half) |
| G_12=-3.0 | diverged | - | unstable |
| force=shift | 0.252832 | -0.1% | not stratified (phi=0.217) |
| interface_width 1/5 | ~0.274 | +8% | no effect on steady state (SC sharpens) |

## 5. Verdict
FAIL (honest). The 'viscous' coupling is a physical-model limitation for strong viscosity contrast (M=5): with unequal component viscosities the two components cannot co-move, so the two-component LBM Q_mix is inherently above the single-fluid two-layer reference. This is NOT a reference error (the reference is the correct stress-continuous single-fluid solution) and NOT a tunable bug (no coupling choice in the current solver reaches <5% at M=5 while preserving stratification).

## 6. Required condition for PASS (next round)
- A velocity coupling that enforces co-motion while conserving total momentum (e.g. a stabilized mixture coupling with the net-momentum source (1/tau2-1/tau1)*rho1*rho2*(u1-u2)/(rho1+rho2) cancelled), OR
- A reference that accounts for the per-component velocity split: Q_mix = integral of the coupled two-component system (the 'viscous'-coupled solution), not the single-fluid mixture-viscosity solution.

## 7. Artifacts
- this analysis: docs/m33053/root_cause_analysis.md
- verdict: benchmarks/LBM-MCMP-POISEUILLE-M5/verdict.json (mission_id=33053)
- regression/characterization test: tests/test_mcmp_poiseuille_m5_viscous_bias.py
- run record: runs/mcmp_poiseuille_m5_r2.json (reproduced)

# X12 — C_T sensitivity to geometry / inflow parameters

Lane X12 of the SUBOFF accuracy campaign (shared protocol, 2026-12-29).
Machine-readable results: `X12_sensitivity.json` (same directory).

## Question

Which parameter is most worth optimizing to move the SUBOFF bare-hull total
resistance coefficient C_T?  Two families are separated:

- **Normalization / geometry** (exact, verifiable): C_T = F / (0.5 rho U^2 S),
  so the wetted area S, the inflow speed U and the hull length L enter with
  known elasticities; the geometry axes of `SuboffConfig` move S by a
  computable amount.
- **Flow / boundary** (diagnostic): the small-lattice LBM force response to
  u_in / Re / soft-boundary-band / geometry perturbations.  These rows are
  **not stationary** (start-up transient at L=12, 400 steps = 2 flow-throughs)
  and are sign / rough-magnitude diagnostics only — never a valid C_T.

## Part A — analytic / geometric (exact)

| factor | elasticity (dC_T/C_T)/(dparam/param) | meaning |
|---|---|---|
| S (wetted area) | **-1** | 1% error in S → -1% in C_T |
| U (inflow speed) | **-2** | 1% error in U → -2% in C_T |
| L (hull length) | **-2** | S ~ L^2 at fixed shape |

Central-difference elasticity of the analytic wetted area S (L=240,
`suboff_analytic_wetted_area`, h_rel = 1e-3):

| geometry axis | elasticity | note |
|---|---|---|
| r_over_l | **+1.0206** | S scales ~linearly; the √(1+r'²) term pushes it slightly above 1 |
| l_over_d_mult | **0.0** | inverse-frame multiplier; analytic S invariant at fixed L |
| nose_len_mult | **0.0** | same |
| stern_len_mult | **0.0** | same |

S/L² = 0.31576485 (matches the SP0 normalization 0.315764851 and the
experimental wetted area to 0.08%).

## Part B — flow diagnostic (micro-smoke, L=12, Re=1000, 400 steps)

C_T0 = 1.368 (436× the anchor 0.003142 — start-up transient; **not stationary**).

| perturbation | dparam_rel | dF_rel | dC_T_rel | elasticity |
|---|---|---|---|---|
| u_in +1% | +0.01 | +1.60% | -0.40% | -0.40 |
| Re +10% | +0.10 | -0.71% | -0.71% | -0.07 |
| soft band (eps) -20% | -0.20 | **-34.05%** | -34.05% | **+1.70** |
| r_over_l +1% | +0.01 | +0.18% | -0.83% | -0.83 |
| l_over_d +1% | +0.01 | -0.30% | -0.30% | -0.30 |
| nose_len +1% | +0.01 | -0.01% | -0.01% | -0.01 |
| stern_len +1% | +0.01 | -0.02% | -0.02% | -0.02 |

## Ranking — which parameter is most worth optimizing

1. **soft-boundary band width (eps)** — 34% C_T impact per 20% change
   (micro-smoke).  Consistent with the H2 "boundary treatment is the dominant
   sensitivity" theme; the H2 ν_floor mechanism itself needs its own lane.
2. **u_in** — 2% (analytic, exact).
3. **r_over_l** — 1.02% (geometric) / 0.83% (total, incl. the force response).
4. **Re** — 0.71%.
5. **S (wetted area)** — 0.08% (already tight; **not** worth optimizing).
6. **l_over_d / nose_len / stern_len** — ≤0.3% (shape-factor levers, not
   normalization levers).

## Interpretation

- The normalization S is a 1:1 lever but is already known to 0.08%, so it is
  not the bottleneck.
- Among the geometry axes, only r_over_l moves the analytic wetted area; the
  hull-form multipliers (l_over_d / nose_len / stern_len) leave S invariant at
  fixed lattice length and act on the force (form factor) only — their C_T
  impact is ≤0.3% in the micro-smoke.
- The boundary treatment (soft-band width) is the most sensitive flow parameter
  in the micro-smoke, supporting the campaign's focus on the wall/boundary
  model as the dominant error source.

## Caveats

- All flow rows are micro-smoke (L=12, 400 steps, 2 flow-throughs) with the
  force still in its start-up transient; they are diagnostics, not valid C_T.
- `eps` here is the SDF→weight soft-boundary band width of the fast CPU path,
  not the wall-model viscosity floor ν_floor.
- No remote compute was used; all runs are container micro-smokes.
- Status: 待独立复核 (independent review pending).

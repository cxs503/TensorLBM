# X155 — epsilon (soft band width) C_T sensitivity of the SUBOFF soft-geometry fast path

**Headline**: C_T(eps) is monotonic non-decreasing and the soft-geometry band width is a
first-order error source: C_T(1.0)/C_T(0.3) = +994% at L=20/Re=1000 micro scale.

## What was tested
X137's registered hypothesis: the `w = sigmoid(phi/eps)` soft band (default `eps=0.5`
lattice units) extends into the fluid to `phi ~ 7*eps`, so the effective hull surface is
displaced outward by an amount proportional to `eps`; widening `eps` fattens the hull and
raises the total force.

## Method
5 container micro-runs of `tensorlbm.suboff_fast_cpu.run_suboff_fast`
(L=20, Re=1000, u_in=0.06, P=1, steps=100, warm=20, log_every=10):
`eps = 0.3 / 0.5 / 0.7 / 1.0` + one `eps=0.5` repeat.
`C_T = fx_mean_tail / 0.315764851302` (analytical wetted-area ratio, X01 audit).
All arms are `not_stationary` (warmup=0.06 FTT, sampling=0.24 FTT at FTT=333.33 steps) —
the comparison is transient, not steady.

## Results (zero-hand-copy, from `X155_epsilon_ct_sensitivity.json`)
| eps | fx_mean_tail | C_T |
|---|---|---|
| 0.3 | 0.1049647331237793 | 0.3324142401884692 |
| 0.5 | 0.2392716407775879 | 0.7577526117647166 |
| 0.7 | 0.4819650650024414 | 1.526341716043266 |
| 1.0 | 1.148421287536621 | 3.6369509867906795 |

- monotonic non-decreasing: **true**
- rel_change(1.0 vs 0.3) = **+994.1020410944592 %** (predeclared gate >5% → X137 supported)
- rel_change(0.7 vs 0.5) = **+101.43008316244477 %**
- scaling exponent p (ln C_T vs ln eps) = **1.9767854038933148** (C_T ~ eps^2)
- eps=0.5 repeat: fx_mean_tail **bitwise identical** (0.2392716407775879)

## Verification
- `--assemble` → `X155_epsilon_ct_sensitivity.json` (schema `suboff-acc/x155-epsilon-ct-sensitivity/v1`)
- `--check` → **PASS** (rc=0)
- pytest → **8 passed / 0 failed / 0 skipped**
- site_gate → 3/3 `[]`

## Interpretation
The default `eps=0.5` sits mid-ladder and C_T varies ~10x across `eps=0.3..1.0`. Any
confirmation run that fixes `eps=0.5` must either justify the band-width choice against the
hard-mask limit (`eps -> 0`) or carry the eps sensitivity as an explicit error-budget line.
Consistent with X137's "effective hull displaced outward by an amount proportional to eps".

## Limits
Transient (not steady) comparison; no physical C_T accuracy claim; same executor;
independent review pending. Status: **待独立复核**.

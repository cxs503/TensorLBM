# X337 findings — soft-geometry band width eps sensitivity at L=20/Re=1000 (kind=hypothesis, target=null)

## 2027-01-01T13:37:46Z — container-only hypothesis test complete

- Prereg: `prereg/X337.json` written before execution (2027-01-01T08:51:46Z); updates appended only.
- HYPOTHESES.jsonl: lane X337 registered as `kind=hypothesis` before execution.
- Scope: container-only; 3 arms x 800 steps (400 warmup + 400 sampling); 0 remote jobs (queue gate closed: PENDING 466 > 200), 0 GPU.
- Chain: D3Q19 BGK hard-mask GEMM (equilibrium inlet + copy outlet + free-slip walls, init=uniform, X331 zero-shared chain); L=20, r_over_l=0.058343, nx=42/ny=42/nz=120 (4L domain); CV force observer; C_T = F_x/(0.5 rho u^2 S), S = 0.31576485088492634*L^2 (SP0 frozen analytic area).

### Numbers (from repo evidence JSON, zero hand-typed)

| Arm | eps | C_T_mean | split% | trend% | CI95% | stationary |
|---|---|---|---|---|---|---|
| x337_eps0.300 | 0.3 | 0.26990797 | 0.8700 | 0.7008 | 1.1224 | false |
| x337_eps0.500 | 0.5 | 0.51482049 | 1.7840 | 1.5100 | 2.2729 | false |
| x337_eps0.700 | 0.7 | 0.93412961 | 2.2023 | 1.8277 | 2.8191 | false |

- **spread/mean = 115.9296%** (max=0.9341, min=0.2699, mean=0.57295)
- **All arms non-stationary** (CI95 > 1% for all, due to period-2 force oscillation)

### Hypothesis verdict: SUPPORTED (with stationarity caveat)

- The prereg falsification condition was: "spread/mean < 1% AND each arm stationary → eps negligible".
- Actual: spread/mean = 115.93% >> 1% → **hypothesis strongly supported** (eps is a non-negligible error source).
- Caveat: No arm meets protocol stationarity (CI95 > 1% for all), due to the well-known period-2 force oscillation at L=20/Re=1000 (X330, X335). The period-2 oscillation amplitude grows with eps (0.0004 at eps=0.3, 0.0009 at eps=0.5, 0.0020 at eps=0.7), contributing to CI95 > 1%.
- Despite non-stationarity, the eps effect (115.9% spread) is so large that it cannot be attributed to statistical noise. The eps sensitivity is real and dominant.

### Physical interpretation

- eps controls the soft-geometry band width: `w = sigmoid(phi/eps)`. Larger eps → wider transition zone → more hull cells treated as "soft" (partial bounce-back, NoDynamics mix, band-momentum force).
- The C_T values span a factor of 3.46x (0.934/0.270), indicating that eps is a **primary control parameter** for the soft-geometry force observer, not a minor tuning knob.
- Default eps=0.5 produces C_T=0.515, which is 2.6x the eps=0.3 value and 0.55x the eps=0.7 value. This means the choice of eps has a larger effect than the difference between eps=0.3 and eps=0.7 combined.

### SP1 handoff

- Evidence grade B: eps is a non-negligible error source at L=20/Re=1000 (spread/mean=115.9%).
- Evidence grade C: Stationarity not achieved due to period-2 oscillation; production runs need period-2 damping (X335 found soft bounce-back damping works) or odd-step averaging.
- Required next experiment: Same eps ladder at higher resolution (L=40/60) to determine if eps sensitivity scales with L, and whether period-2 damping + odd-step averaging yields stationary C_T with eps-dependent mean.

### Repository

- `tools/suboff_accuracy/x337_eps_sensitivity.py` — experiment script
- `tools/suboff_accuracy/x337_eps_sensitivity_results.json` — zero-hand-typed results
- `docs/suboff_accuracy/X337_eps_sensitivity.md` — this findings file
- Force history files: `/tmp/x337_eps{0.3,0.5,0.7}_fx.txt`

### Limits

- Container-only; L=20 resolution far from converged (X326 open).
- Period-2 oscillation prevents protocol stationarity; C_T values are time-mean over 400 steps but not statistically stationary.
- Same-executor context; no cross-platform validation.
- Status: **待独立复核**.

# X384 — Inlet velocity profile shape sensitivity, L=40/Re=1000 (T01 discriminating experiment)

**Lane**: X384 (continues registered hypothesis lane X356, HYPOTHESES.jsonl
2027-01-01T20:06:12Z; claim theme-suboff-0101-1942-98 / m38030 undelivered).
**Prereg**: `prereg/X384.json` (blackboard; prediction timestamp predates every run).
**Task key**: theme-suboff-0102-1022-52 (mission m38200).

## Question

Is the inlet velocity profile shape (uniform vs 1/7-power-law boundary layer,
delta = 0.05L, bulk-matched) a material error source for the production SUBOFF
bare-hull LBM chain at L=40/Re=1000 — i.e. does it change the late-window C_T
by more than the predeclared 1% gate?  The source is not covered by the H1-H8
lanes (resolution / nu-floor / Mach / domain-BC / staircase geometry / sampling
window / collision / throughput).

## Chain (identical for both arms)

| item | value |
|---|---|
| grid | 240 x 84 x 84 (L=40, nx=6L, ny=nz=2.1L) |
| Re / u_in / tau | 1000 / 0.06 / 0.5072 |
| solver | D3Q19 BGK, GEMM split form, fp64, init=rest |
| geometry | soft SDF, epsilon=0.5, weight evaluated once and shared |
| boundaries | copy outlet, free-slip walls, inlet per arm |
| normalisation | analytic wetted area S = 0.315764851 * L^2 (SP0 unified basis) |
| steps | 6667 = 10 FTT (2 FTT warmup + 8 FTT sampling; FTT = L/u_in = 666.67) |

Arm A (baseline): production uniform equilibrium inlet (ux = 0.06).
Arm B (treatment): 1/7-power-law BL inlet u(y,z) = u_in * g(xi_y) * g(xi_z),
g(xi) = min(1, (xi/delta)^(1/7)), xi = distance to nearest lateral wall,
delta = 2 cells, bulk-matched (cross-section mean = u_in).

Implementation note: the x=0 plane is pure fluid (verified w = 1.0 there; hull
spans x in [45, 115]), so the post-step plane overwrite used for arm B is
strictly equivalent to an in-chain profile inlet for every observable used
here (wall force).  The forward-only loop runs under torch.no_grad() (the
differentiable GEMM step otherwise accumulates the autograd graph, ~2.5 GB per
step at L=40 -> node OOM near step 1000; first-round jobs died this way, see
findings/X384.md).

## Results

Jobs: cj18335 (arm A, x86_64 node, 65.3 min, 0.588 s/step) and cj18336
(arm B, loong64 node, 63.9 min, 0.606 s/step); 6667 steps each, fp64.

| quantity | arm A (uniform) | arm B (1/7-BL) |
|---|---|---|
| C_T, 8-FTT window mean | 0.20638132301312578 | 0.2198198762580219 |
| split-half | 1.1396% | 0.7704% |
| trend (linear, window) | 2.634% | 1.7459% |
| CI95 (8 x 1-FTT blocks) | 1.9431% | 1.2554% |
| stationary (frozen triad) | no (未定常) | no (未定常) |
| block means (8 x 1 FTT) | 0.211022 ... 0.205118 (decaying) | 0.222948 ... 0.218914 (decaying) |
| exponential fit C_inf | 0.2050978895198552 | 0.2188975848467976 |
| exponential fit tau | 1.255 FTT | 1.255 FTT |

Window-mean difference: **+6.5115%** (B vs A). Per-block difference:
+5.649, +6.361, +6.602, +6.659, +6.688, +6.717, +6.714, +6.726 (converged to
+/-0.01% in the last three blocks). Asymptotic (exponential-fit) difference:
**+6.728%**.

## Verdict

Frozen-gate verdict: **INCONCLUSIVE (未定常)** — both arms fail the protocol-4
triad at 10 FTT (trend 2.63%/1.75% > 1%; CI95 1.94%/1.26% > 1%): the runs
start from the rest initial condition and the wake transient (exponential
decay, tau ~ 1.26 FTT) is still inside the 8-FTT sampling window, so the
frozen gate cannot issue a strict CONFIRMED/FALSIFIED verdict on this data.

Exploratory signal (predeclared gate: |delta| > 1% -> material): the arm
difference is **6.5-6.7% — 6.5-6.7x the 1% materiality gate — stable and
converging across all eight sampling blocks**. The production uniform inlet
under-predicts C_T by ~6.7% relative to the bulk-matched 1/7-power-law BL
inlet at L=40/Re=1000. Inlet profile shape is therefore a material error
source for the production chain; a strict verdict requires a longer run
(>= 13 FTT: 5 FTT warmup + 8 FTT sampling) — follow-up task.

Note on scale: C_T ~ 0.2 here is the low-Re diagnostic scale (Re=1000), not
comparable to the anchor C_T_exp = 0.003142 (Re = 1.1647e7); only the
relative arm difference is meaningful.

## Reproduce

    python tools/suboff_accuracy/x384_inlet_profile_L40.py --arm A --steps 6667 --out work/x384_armA.json
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --arm B --steps 6667 --out work/x384_armB.json
    python tools/suboff_accuracy/x384_inlet_profile_L40.py --analyze --outA work/x384_armA.json --outB work/x384_armB.json --out work/x384_combined.json

Tests: `pytest tools/suboff_accuracy/x384_test_inlet_profile_L40.py` (9 tests:
profile-plane bulk-match/wall-zero/monotonicity, stationarity triad
accept/reject/short-window/warmup, arm A/B smokes, plane-overwrite bit-exact,
arm A determinism).

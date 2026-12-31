# [锚点=LBM-SUBOFF-BENCH] suboff-acc SP1: synthesis - error budget (source x contribution x evidence grade x CH verdict), in-container period-2 elimination experiments, confirmation config decision, prereg, run protocol, compute budget, dispatch list

Generated 2026-12-31T13:45:01Z by `tools/suboff_accuracy/sp1_build_synthesis.py`; all numbers are injected from `SP1_error_budget.json`, `SP1_prereg.json` and `SP1_data/*.json`. **Pending independent review** (the executing agent does not approve its own work).

## 1. One-page conclusion

- **How far the best existing configuration is from 0.00314207**: there is none. The only archived arm that is *reported* stationary (L=60, wall-viscosity floor 1e-3) gives C_T = 0.010824 = **244.5%** above the reference, and CH-H2 could not verify its stationarity (raw force histories are not in the repository). Every other measured configuration is non-stationary with a period-2 force alternation; the closest-to-target numbers (benchmark S0-A1: 0.08799, 2700%) are means of an alternating signal.
- **Where the gap sits**: first the blocking instability (R01); behind it the wall-model viscosity floor (R05, +244.5% at the only stationary point), the domain blockage (R10, the repo's unvalidated correction implies -22% for the raw value), the staircase geometry (R08), the resolution (R04), and the fp32 viscosity precision (R07). 4 of 16 budget rows are blocked by the instability.
- **period-2 localisation (L=30 micro-runs, fp32, tau-0.5 = 1.04e-5)**: the alternation is a real field mode at the Nyquist frequency, not an observer artefact. It grows **without the hull** (flat channel: 0.0112 per step, fit R^2 = 0.9985, block-map coherence 0.979), its amplitude is largest at the inlet plane (full-domain Nyquist velocity maximum at x = 1, the plane next to the inlet), and an absorbing inlet stops the field-mode growth (-0.00225 per step) and moves the hot spot into the wake. The kernel cannot damp it: viscous damping of a Nyquist mode at the H3-r2 viscosity is 3.4e-05 to 0.0001 per step, 100 to 300 times below the measured growth; MRT with tuned ghost rates (s_e 1.19, s_eps 1.4, s_q 1.2) does not remove it (CH-H3 K4).
- **A confound that invalidates part of the evidence**: X17 shows that fp32 cannot recover the collision viscosity for tau-0.5 <= 3e-3 (error 17.9% at 3e-3, stall at 1e-3). The main anchor needs tau-0.5 = 9.27e-07 at L=60, so **every fp32 run in H3-r2, the benchmark and the SP1 micro-runs ran with a noise-dominated (stalled) collision viscosity**. The nu x3 micro-run (E2a) is therefore not a viscosity test.
- **The line to change (leading candidate, not confirmed)**: `src/tensorlbm/suboff_wallmodel_les_runner.py`, the boundary block - the sponge `faces` tuple omits the inlet (`x-`) and the far-field BC is applied a second time after the sponge, which re-injects the grid-scale content the sponge just removed on five of the six faces. Second line: `torch.set_default_dtype(torch.float64)` for any run with tau-0.5 < 3e-3. Neither is proven; the discriminating A/B is the first item of the dispatch list.
- **Stability gate before any confirmation run** (L=60 or the smallest reproducing scale): dKE odd/even relative value < 1e-3 and the Nyquist component not significant (RMS amplitude < 1e-3 of the series scale, Nyquist bin < 3x the strongest other bin), continuously for >= 2 flow-through times.

**HONEST-FAIL** - period-2 is localised to the inlet boundary plane and grows without the hull (0.0112 per step), but no tested configuration eliminates it within the micro-run budget (8 runs, 2 lost to a tool timeout): the absorbing inlet (E7) stops the field-mode growth but not the force alternation, and the nu x3 arm is invalid because fp32 stalls the collision; the stability gate (dKE odd/even < 1e-3, no significant Nyquist peak, >= 2 flow-throughs at L=60) blocks the confirmation run; error budget 16 rows, 4 blocked.

## 2. Error budget

Full table with per-row metrics and sources: `SP1_error_budget.md` / `SP1_error_budget.json` (same content).

| id | source | grade | CH verdict | status | contribution to C_T_exp |
|---|---|---|---|---|---|
| R01 | solver instability: period-2 (Nyquist) mode - BLOCKING | A | CONFIRMED (CH-H3 K1/K2/K4/K5/K6; CH-SP0 S0-A1) | blocked | undefined (the mean of an alternating signal); not derivable |
| R02 | statistical estimator: CI95 by flow-through blocks | B | NO_CH (X-lane audits: X107 request_changes, X112 request_changes); the H6 lane is void (CH-H6-r2) and is not used | partially_quantified | none on the mean; the reported CI95 can be too narrow; not derivable |
| R03 | stationarity gate implementation (fail-open history) | A | NO_CH (mutation replay on the tool itself) | quantified | indirect: a non-stationary run can be labelled stationary; not derivable |
| R04 | resolution L / grid convergence | A (cell counts) / B (mesh-source deltas at Re=1000) | CONFIRMED (CH-H1 5/5; CH-H5-r3 K2/K4; CH-H8 C9/C11) | blocked | unknown; not derivable |
| R05 | wall model / viscosity floor | B (archived records, one configuration each, raw histories absent) | CONFIRMED for the C_T values (CH-H2 A1/A3/A7); UNVERIFIABLE for stationarity (A2/A4/A8); REFUTED for the 19x comparison (A5) | quantified | over-prediction at nu_floor=1e-3 (wall-law viscosity far above the physical value); 244.5% |
| R06 | Mach-number compressibility | A | CONFIRMED with qualification (CH-H3 K5: only Ma=0.1 measured; K6: blocked-by-solver-instability) | blocked | unknown (theory: O(Ma^2), about 1% at Ma=0.1 - grade C, unmeasured); not derivable |
| R07 | viscosity precision (fp32 vs fp64) | B (collision-operator precision test at the anchor tau; not a C_T run) | CH-H3 K3 PARTIALLY REFUTED (fp64 delays the onset; the 31.4% is not only mode amplitude); X17/X291: NO_CH | quantified | fp32: viscosity error up to +17.9% at eps=3e-3 and a stalled (viscosity-free) collision below 1e-3; all fp32 evidence at eps ~ 1e-5 was taken in the stalled regime; not derivable |
| R08 | geometry fidelity (voxel staircase vs analytic surface) | A (geometry checks) / B (C_T deltas at Re=1000) | CONFIRMED (CH-H5-r3 K2/K4; CH-H7 geometry rows); REFUTED: 'no finite critical L' (CH-H5-r3 K3) | partially_quantified | unknown at the main anchor (the staircase adds area but the normalisation uses the analytic area); not derivable |
| R09 | force closure: near-cancellation of the momentum-exchange components | B (archived records) | CONFIRMED for the archived totals (CH-H2 A1/A3); the 19x ratio itself is REFUTED as a statistic (A5) | quantified | amplifies any tangential-force error into C_T; not derivable |
| R10 | domain size, blockage and far-field boundary | C (repo convention for the correction; no measurement) | NO_CH (H4 has no challenge; it produced no result) | blocked | raw C_T is expected to be low if the simple blockage model holds (about -22%); -21.98% |
| R11 | initial field and warm-up | A | CONFIRMED (CH-H3 K2: the alternation is present from the first post-warm-up sample); X50: the 'rest removes the transient' claim falsified at its preregistered magnitude | partially_quantified | not a bias; not derivable |
| R12 | collision kernel: damping of grid-scale modes and ghost-moment rates | A (MRT control) / B (damping estimate) | CONFIRMED (CH-H3 K4: MRT does not remove it; CH-H7 C03: stability order MRT > BGK; C02 REFUTED 'all operators diverge') | quantified | the kernel cannot damp the mode; the ghost-moment rates are not the pump; not derivable |
| R13 | force observer / sampling method | A (two estimators on the same run) | NO_CH (SP1 micro-run) | quantified | the period-2 is in the field, not in the observer; not derivable |
| R14 | external solution band (RANS: TensorFVM SST, OpenFOAM) | C (single source, not this solver) | NO_CH | quantified | band around the reference; not derivable |
| R15 | reference data transcription and configuration label | A (in-repo transcription, four recomputation paths) | CONFIRMED (CH-SP0 reference-area row) | quantified | none when the AFF-1 label is applied; +16.7% if the AFF-8 value is used by mistake (metric below); 0% |
| R16 | compute budget feasibility (not an error source) | A (measured throughput) / B (extrapolation to 7 flow-throughs) | CONFIRMED (CH-H8 C9/C11/C22); REFUTED: 'five flow-throughs are sufficient' (C13) and the fast-batch 0.245 s/step reference (C14) | quantified | not an error source; not derivable |

Excluded (refuted or void lanes, not used as evidence): H6 (REFUTED); H7 (6 refuted claims) (REFUTED (6 of 17)); X155 / X169 (NO_CH (X-lane audit: request_changes)); X198 / X205 (NO_CH (X-lane audit: REQUEST_CHANGES)); X59 (NO_CH); SP1 E2a (nu x3 micro-run) (n/a (own run)).

## 3. Candidate mechanisms and distinguishing experiments

### 3.1 Candidates (what would be seen if true) and status

| # | mechanism | if true, one would see | status |
|---|---|---|---|
| (a) | staircase wall bounce-back at low tau excites the checkerboard | amplitude largest at near-wall cells; a flat-wall channel at the same tau/Ma stays quiet; the solid handling changes it | **refuted as the sole cause**: the channel grows the mode; near-wall share of the amplitude is only 17% (channel) |
| (b) | low-viscosity BGK: non-hydrodynamic modes undamped / MRT ghost rates too loose | MRT with tuned ghost rates removes or delays the mode; the mode lives in the ghost moments | **refuted as the pump** (CH-H3 K4: MRT still period-2); the kernel's inability to damp is confirmed (damping {g(nu_k2_1d, 2)}..{g(nu_k2_3d, 2)} per step) |
| (c) | inlet/outlet boundary treatment and pressure coupling | amplitude largest at the boundary planes; an absorbing inlet stops or delays the growth | **supported as a major amplifier, not the only pump**: hot spot at the inlet plane (E0b, E1); E7 stops the field-mode growth but the force alternation persists at a lower level |
| (d) | initial field (uniform stream + sudden start) excites the mode | alternation absent from the first post-warm-up samples; the ramp length changes it | **'not warmed up enough' refuted** (CH-H3 K2: alternation present from the first post-warm-up sample, exponential growth in fp64); X50 falsified the rest-initialisation claim; the ramp test (E4) was not run |
| (e) | the force sampling amplifies an alternation that is not in the field | field diagnostics show no Nyquist mode; estimators disagree | **refuted**: block maps show a coherent growing mode; control-volume and momentum-exchange estimators agree (E3) |
| (f) | fp32 collision round-off seeds undamped grid-scale modes | fp32 grows the mode much faster than fp64; the collision viscosity is not recovered in fp32 at this tau | **supported as a seed, not tested at field level**: X17 (stall below tau-0.5 = 1e-3); CH-H3 K3 (fp64 delays the onset); top follow-up experiment |

### 3.2 Experiments

All micro-runs: in-container, 7 threads, fp32, L=30 unless stated, 100 s budget, instrumented copy of the production runner loop (hooks only; the hook C_T equals the runner's C_T to 0.0 on the completed L=60 run). Diagnostics: `tools/suboff_accuracy/sp1_period2.py` (26 unit tests pass).

| exp | hypothesis | prediction | measured | verdict | evidence |
|---|---|---|---|---|---|
| E0 | the L=60 baseline shows the period-2 in the field, as CH-H3 found in the force | dKE odd/even >= 1e-3 | 30 steps only (1.11 s/step at 7 threads): dKE odd/even = 4.33e-05 | inconclusive (too short; the budget allows ~100 steps) | `SP1_data/E0_L60_base.json` |
| E0b | baseline at L=30 (same tau): the force alternation grows from a seed | growth of the odd/even amplitude; hot spot | force alternation grows at 0.0441 per step from step ~380; last 20-step block -0.0122 (CV) / -0.0094 (ME); largest Nyquist velocity amplitude at the plane next to the inlet (x=1) | confirmed (fp32, stalled collision) | `SP1_data/E0b_L30_base.json` |
| E1 | (a) the staircase hull is the exciter | no growing mode in a flat channel | mode grows at 0.0112 per step (R^2 0.9985, coherence 0.979); full-domain Nyquist velocity maximum at x = 1 (next to the inlet) | (a) refuted as the sole cause | `SP1_data/E1_L30_channel.json` |
| E2a | (b) raising the collision viscosity 3x suppresses the mode | no growth | force alternation still grows (last block -0.00362) | **invalid as a viscosity test** (fp32 stall, X17) | `SP1_data/E2a_L30_nu3.json` |
| E3 | (e) the observer creates the alternation | estimators disagree; no field mode | CV -0.0122 vs ME -0.0094 in the same run; field block maps show the mode | (e) refuted | `SP1_data/E0b_L30_base.json` |
| E7 | (c) the inlet boundary pumps the mode | absorbing inlet stops the growth | field-mode growth -0.00225 per step (coherence 0.832); hot spot moves to x=40; force alternation persists at a lower level | (c) supported as a major amplifier | `SP1_data/E7_L30_inlet_sponge.json` |
| E4 | (d) the wall-model ramp changes the seed | different growth with ramp_steps = 0 | not run | budget exhausted | - |
| E6 | solid handling (solid cells uncollided, no interior seal) changes the mode | different growth | not run | budget exhausted | - |
| E2b | nu x10 threshold | no growth | not run (E2a invalid) | budget exhausted | - |

### 3.3 Micro-run accounting (8 runs, every run <= 120 s)

| run | content | steps | wall clock s | rc | counts as |
|---|---|---|---|---|---|
| S0 | hook smoke, L=16, 20 steps (not an experiment) | 20 | 1.77 | 0 | tool check |
| E0 | L=60 baseline, 30 steps (too short for a reproduction) | 30 | 33.35 | 0 | E0 |
| E0b | L=30 baseline (same tau as the L=60 archived run) | 464 | 100.1 | 3 | E0b / E3 |
| E1a | L=30 channel - aborted by the tool timeout, no output | 0 | 110 | 3 | lost |
| E1 | L=30 channel (no-geometry control) | 460 | 100.1 | 3 | E1 |
| E2a- | L=30 nu x3 - aborted by the tool timeout, no output | 0 | 16 | 3 | lost |
| E7 | L=30 absorbing inlet (sponge on x-) | 446 | 95.19 | 3 | E7 |
| E2a | L=30 nu x3 (invalid as a viscosity test, fp32 stall) | 475 | 95.07 | 3 | E2a |

rc: 0 completed, 3 stopped by the wall-clock budget (records kept). Two runs were lost because the shell tool kills its process group after 120 s; they are counted against the 8-run budget.

## 4. Confirmation configuration decision and stability gate

| item | decision | depends on | CH support / weakening | uncertainty -> arms |
|---|---|---|---|---|
| stability gate | must pass at L=60 before any confirmation run (dKE odd/even < 1e-3, no significant Nyquist peak, >= 2 flow-throughs) | SP1 diagnostics | CH-H3 K2/K4 confirm the instability; no CH on the gate | if no fix passes: no confirmation run is meaningful (blocked) |
| precision | fp64 | X17 (fp32 stalls below tau-0.5 = 1e-3); CH-H3 K3 (fp64 delays onset) | X17 has no CH (grade B) | none: fp64 is mandatory |
| resolution L | arm A: L=90 (hull diameter 10.5 cells, affordable: 0.85 h for 7 flow-throughs); arm B: L=120 (14 cells, 2.7 h) | H8/CH-H8 throughput, H1 cell budget | CH-H8 C9/C11 confirmed; C13/C14 refuted | L >= 206 (>= 24 cells across the diameter, repo guidance) costs 43 h and 173 jobs: not affordable; both arms are under-resolved and can only bound the grid error |
| wall model / viscosity floor | physical wall viscosity at the anchor Re, no floor; the nu_floor=1e-3 arm is kept only as the 'stationary but biased' reference | H2 / CH-H2 | CH-H2 A1/A3 confirmed values, A2/A4/A8 unverifiable stationarity | arm W: nu_floor ladder 1e-3 / 5e-4 / physical at L=60 in fp64 (H2's plan) to separate the bias from the instability |
| Mach number | u_in = 0.06 (Ma = 0.104) | H3-r2 | CH-H3 K5: only Ma=0.1 measured | Ma ladder only after the gate passes; theory O(Ma^2) ~ 1% (grade C) |
| domain / blockage | benchmark domain (beta = 11.67%), raw C_T, no correction | case.json convention | no CH; H4 never ran | arm D: lateral domain enlarged to beta = 2% (about 29 h at L=90) only if arm A lands inside the predicted interval but outside the gate |
| geometry fidelity | staircase `suboff` mesh, analytic-area normalisation | H5-r2 / CH-H5-r3 | CH-H5-r3 K2/K4 confirmed; K3 refuted | H5-r2 deltas (0.19 to 1.95% at Re=1000) bound the mesh-source effect |
| initial field / warm-up | as-is uniform stream; warm-up >= 2 flow-throughs, sampling >= 5 | CH-H3 K2 | confirmed that warm-up is not the cause | none |
| force estimator | control-volume observer primary, momentum exchange as cross-check (E3) | SP1 E3 | no CH | none |
| collision kernel | bgk_smag (MRT and cumulant as diagnostics) | H3-r2, CH-H7 C03 | CH-H3 K4, CH-H7 C03 | kernel is not the pump; keep bgk_smag |

## 5. Pre-registration, run protocol, compute budget, dispatch list, second-tier plan

**Pre-registration** (`SP1_prereg.json`, written 2026-12-31T13:41:31Z, before any fix or confirmation run; blackboard copy identical): hypothesis = boundary-driven grid-scale mode seeded by the start-up discontinuity and fp32 round-off; predicted sign = growth rate <= 0 in the fix arm, > 0 in the controls; predicted magnitude = gate values; distinguishing experiment = three fp64/fp32 arms at L=60; falsification = growth >= 0.002 per step or dKE odd/even >= 1e-3 after step 1000 in the fix arm. Blind confirmation prediction (raw C_T, benchmark domain): [0.002341, 0.0032] = -25.5% to 1.84% of the reference - the 5% gate is expected to fail on the raw value at this blockage.

**Run protocol** (confirmation runs):

- warm-up >= 2 flow-throughs, sampling >= 5 flow-throughs (protocol section 4; CH-H8 C13 refuted 'five flow-throughs are sufficient' as a budget), per-step force sampling (no decimation: CH-H3 K2 showed that per-step sampling is what makes the period-2 visible);
- stationarity three-piece (two-half difference <= 2%, linear trend <= 1%, CI95 by flow-through blocks <= 1% with >= 8 blocks) **plus** the stability gate; the fixed gate implementation only (X192: the old gate accepted 12 of 12 mutated inputs);
- checkpoint split: <= 900 s per job, checkpoint/resume between jobs; the run writes the SP1 micro JSON (per-step series, block-wise Nyquist maps, gate readings) per job;
- return fields: C_T (CV and ME), stationarity three-piece, dKE odd/even relative value, Nyquist amplitude and growth rate, block-map coherence, positivity-limiter maximum fraction, s/step, wall clock.

**Compute budget** (wall-model runner, 16 cores; L=60 and L=90 use the measured s/step (0.2137 and 0.1463), larger L are scaled from the L=90 point; only CH-H8 CONFIRMED throughput points and the H3-r2 record are used; the fast-batch 0.245 s/step reference was refuted by CH-H8 C14):

| L | cells | s/step | steps (7 flow-throughs) | wall clock h | 900 s jobs |
|---|---|---|---|---|---|
| 60 | 4.32e+05 | 0.214 | 14000 | 0.831 | 4 |
| 90 | 1.458e+06 | 0.146 | 21000 | 0.854 | 4 |
| 120 | 3.456e+06 | 0.347 | 28000 | 2.7 | 11 |
| 240 | 2.765e+07 | 2.77 | 56000 | 43.2 | 173 |

**Dispatch list for the coordinator** (nothing here was submitted by SP1):

| # | prefix | what | cores | steps | expected wall clock | returns |
|---|---|---|---|---|---|---|
| D1 | `sasp1_b0_fp64`, `sasp1_a1_fix_fp64`, `sasp1_b2_fp32` | stability-gate A/B at L=60: as-is fp64 / fix (inlet sponge + single far-field application) fp64 / as-is fp32 | 16 | 3 x 4000 (2 flow-throughs) | 2 jobs of ~420 s per arm | SP1 micro JSON, gate readings |
| D2 | `sasp1_l30_*` | fp64 repeats of the L=30 diagnostics: channel, nu x10, ramp 0, solid handling, single far-field application only | 8 | 1000 each | ~200 s each | SP1 micro JSON |
| D3 | `sasp1_conf_a` | confirmation arm A (L=90, fp64, main anchor, benchmark domain) - **only after D1 passes the gate** | 16 | 21000 (7 flow-throughs) | 3073 s = 4 jobs | C_T, stationarity, gate |
| D4 | `sasp1_conf_b` | confirmation arm B (L=120) or enlarged domain (beta = 2%) | 16 | 28000 | 9711 s = 11 jobs | same |

**Second-tier plan if the confirmation run stays above 5%**: (1) wall-viscosity-floor ladder at L=60 in fp64 (H2's plan) to separate the wall-model bias from the instability; (2) an independent RANS run of the same hull and domain in OpenFOAM v2506 or Code-Saturne to add a like-for-like entry to the reference band (the in-repo band holds 8 records at other Reynolds numbers); (3) the nested-AMR GPU path at depth 2 (CH-H8 C22: 3.57 h for five flow-throughs) once the instability is fixed there.

## 6. Completion level (honest)

| item | level | evidence |
|---|---|---|
| P0 inputs + skeleton | done | `SP1_error_budget.json` (v1), first commit |
| P1-1 field diagnostics + tests | done | `sp1_period2.py`, `sp1_test_period2.py` (17 tests) |
| P1-2 candidates (a)-(f) | done | section 3.1 |
| P1-3 micro-runs E0, E0b, E1, E2a, E3, E7 | container-validated only (L=30, fp32, stalled collision) | `SP1_data/*.json` |
| P1-3 E4, E6, E2b | not done | micro-run budget exhausted (8 runs, 2 lost) |
| P1-4 elimination | **not achieved** - no tested configuration removes the period-2 | sections 1, 3 |
| P2 error budget | done | `SP1_error_budget.md/.json` |
| P3 decision table + gate | done | section 4 |
| P4 pre-registration | done | `SP1_prereg.json` + blackboard copy |
| P5 protocol, budget, dispatch | done | section 5 |
| P6 H3R2 residual lines | done | `H3R2_ma_precision.md` |
| independent review | **not done** (pending) | - |


# [锚点=LBM-SUBOFF-BENCH] suboff-acc CH-H2: cross-model challenge of the H2 lane - independently recompute and try to refute every headline claim, adjudicate CONFIRMED / REFUTED / UNVERIFIABLE (container-only)

Status: **pending independent review** (the executor of this challenge lane does not approve its own verdicts).

## 1. Scope and method

This lane is the adversarial counterpart of the H2 lane. It re-derives every headline number of H2 from the audited lane's own committed artifacts, from the repository geometry and reference-data modules, and from an independent implementation of the frozen stationarity protocol. No solver run was performed, no remote case was submitted, and none of the audited lane's tools were imported.

Independence measures and their limits:

- the stationarity test, the Student-t quantile, the block partition and the wetted-area quadratures were re-implemented from the frozen protocol and the repository geometry, not copied from the audited lane;
- the audited lane's raw force histories are not in the repository, so every statistic that needs them is reported as UNVERIFIABLE instead of being assumed;
- a few decisive numbers exist only in the audited lane's container-local run summaries; they are used for supplementary findings and are labelled as such.

## 2. Verdict table

| id | claim | assertion under review | verdict | grade |
|---|---|---|---|---|
| A1 | C1 | Archived L=60, nu_floor=1e-3: C_T = 0.010824. | CONFIRMED | A |
| A2 | C1 | The nu_floor=1e-3 arm is stationary (split-half 0.018%, trend 0.045%, CI95 0.0241%, 30 blocks). | UNVERIFIABLE | B |
| A3 | C2 | Archived L=60, nu_floor=5e-4: C_T = 0.201366. | CONFIRMED | A |
| A4 | C2 | The nu_floor=5e-4 arm is non-stationary (split-half 7.61%, trend 22.20%, CI95 5.20%, 30 blocks). | UNVERIFIABLE | B |
| A5 | C3 | The original 19x comparison is a statistical artefact of comparing a stationary value with a non-stationary tail mean. | REFUTED | A |
| A6 | C3 | The tail-based C_T of the 5e-4 arm (0.2094) is a valid converged value. | UNVERIFIABLE | C |
| A7 | C4 | Archived L=120, nu_floor=1e-3: C_T = -0.02387. | CONFIRMED | A |
| A8 | C4 | The L=120 arm is non-stationary (CI95 18.48%, trend 21.04%, 17 blocks). | UNVERIFIABLE | B |
| A9 | C4 | The declared warm-up of the archived records is consistent with the analysed window. | REFUTED | B |
| A10 | C5 | No production result exists for the four-point wall-model ladder, the pure-bounce-back controls, the L=120 resolution point or the 3x-window point, and no preregistered threshold was applied to a new result. | CONFIRMED | A |
| A11 | C5 | The preregistered thresholds that were applied to archived evidence were applied correctly. | CONFIRMED | A |
| A12 | C5 | The planned ladder, long-window and resolution points are clean distinguishing experiments against the archived arms. | REFUTED | A |
| A13 | C1-C4 | The archived evidence behind the reanalysis is reproducible from the repository. | REFUTED | A |
| A14 | C1-C4 | The archived C_T values use the frozen wetted-area normalisation. | CONFIRMED | A |

Per-headline counts:

| claim | headline | CONFIRMED | REFUTED | UNVERIFIABLE |
|---|---|---|---|---|
| C1 | Archived L=60, nu_floor=1e-3: C_T=0.010824 and stationary (CI95=0.0241%). | 1 | 0 | 1 |
| C2 | Archived L=60, nu_floor=5e-4: C_T=0.201366 and non-stationary (7.61% / 22.20% / 5.20%, 30 blocks). | 1 | 0 | 1 |
| C3 | The original 19x comparison compared a stationary value with a non-stationary tail mean, so the swing is a statistical artefact. | 0 | 1 | 1 |
| C4 | Archived L=120, nu_floor=1e-3: C_T=-0.02387, CI95=18.48%, trend 21.04%, 17 blocks, non-stationary. | 1 | 1 | 1 |
| C5 | The new ladder, bounce-back control, L=120 and 3x-window points, and the application of the preregistered thresholds. | 2 | 1 | 0 |
| C1-C4 | Cross-cutting assertions on provenance and on the C_T normalisation. | 1 | 1 | 0 |

## 3. Independent recomputation

### 3.1 Archived records

| run | L | nu_floor | C_T reported | C_T recomputed | rel. diff | implied u_in | rel. err | cancellation amp. | implied block sd % | sd / linear-drift sd |
|---|---|---|---|---|---|---|---|---|---|---|
| wm60_re12e6 | 60.0 | 0.0010 | 0.010824 | 0.010824 | 1.603e-16 | 0.05999987 | 2.4450 | 39.492 | 0.0646 | 4.947 |
| wm60_re12e6_nf5 | 60.0 | 0.0005 | 0.201366 | 0.201366 | 2.757e-16 | 0.05999987 | 63.0883 | 3.082 | 13.9182 | 2.172 |
| wm120_re12e6_archived_partial | 120.0 | 0.0010 | -0.023873 | -0.023873 | 1.453e-16 | 0.05999987 | 8.5980 | 7.014 | 35.9495 | 5.918 |

The cancellation amplification is (|F_t| + |F_n|) / |F_total| of the archived momentum-exchange pair; the implied block standard deviation is derived from the reported CI95 half-width, the block count and the Student-t quantile.

### 3.2 Wetted area (lattice units squared)

| L | R | Simpson | Gauss-Legendre | mesh | repository | spread % | voxel/analytic (axis on centre) | voxel/analytic (axis offset) |
|---|---|---|---|---|---|---|---|---|
| 120 | 7.0012 | 4547.0200 | 4547.0705 | 4546.9959 | 4547.0139 | 0.00164 | 1.3675 | 1.3301 |
| 60 | 3.5006 | 1136.7550 | 1136.7676 | 1136.7490 | 1136.7535 | 0.00164 | 1.1682 | 1.3319 |

### 3.3 Frozen reference recomputed from the repository

| quantity | value |
|---|---|
| anchor speed (kn) | 5.92 |
| measured resistance (N) | 87.4 |
| wetted surface area (m^2) | 5.998 |
| C_T,exp recomputed | 0.0031421 |
| Re anchor | 1e+07 |
| ITTC-1957 C_F at anchor | 0.002922 |
| implied form factor | 1.0753 |

## 4. Refutation attempts

### R1 - change of normalisation

| normalisation | swing ratio (5e-4 arm / 1e-3 arm) |
|---|---|
| C_T_wetted_area | 18.6035 |
| C_T_length_squared | 18.6035 |
| C_T_over_ittc_at_nominal_re | 18.6035 |
| C_T_over_ittc_at_effective_re | 26.4964 |

Any constant area factor cancels, so the wetted-area and the length-squared normalisations give the same swing. Normalising by the friction line at the *effective* bulk Reynolds number changes the swing because the two arms do not share the same bulk viscosity. The swing therefore survives every normalisation tried and is not a normalisation artefact.

### R2 - loosening and tightening of the frozen thresholds

| run | split-half % | trend % | CI95 % | tightest tolerance scale still stationary | loosest tolerance scale still non-stationary |
|---|---|---|---|---|---|
| wm60_re12e6 | 0.0180 | 0.0453 | 0.0241 | 0.05 | 0.01 |
| wm60_re12e6_nf5 | 7.6062 | 22.1951 | 5.1971 | n/a | 10.00 |
| wm120_re12e6_archived_partial | 2.1279 | 21.0414 | 18.4835 | n/a | 10.00 |

The reported verdicts are robust: the non-stationary arms stay non-stationary even when every tolerance is loosened ten-fold, and the stationary arm survives a twenty-fold tightening (it fails only when the tolerances are tightened below five percent of their frozen values).

### R3 - change of the sampling window

| quantity | value |
|---|---|
| ratio, tail window versus tail window | 19.3376 |
| ratio, full window versus full window | 18.6035 |
| ratio as originally quoted (tail over full) | 19.3414 |
| effect of mixing conventions (%) | 0.0194 |
| effect of the window choice (%) | 3.9461 |
| tail-window internal range, 1e-3 arm (%) | 0.1378 |
| tail-window internal range, 5e-4 arm (%) | 0.0641 |

A uniform tail-versus-tail comparison reproduces the originally quoted ratio to within the mixing effect, so mixing conventions is not what creates the swing; the whole difference between the original and the reanalysed ratio comes from the window chosen for the 5e-4 arm. The tail window of that arm is internally flat, so describing it as a non-stationary tail mean is not supported by the evidence.

### R4 - search for an in-repository counterexample

| check | result |
|---|---|
| audited artifacts naming a concrete force-history source | [] |
| force-history mentions found | {"H2_wall_nu_floor.md": ["results/<id>/fx.txt"]} |
| inventory records with a viscosity floor | 0 |
| force-history-like files in the repository | 7 |
| ledger rows for the audited lane | 0 |

No in-repository record carries a viscosity floor and no committed artifact names a concrete source for the archived force histories, so no in-repository counterexample to the archived arms exists; the premise cannot be reproduced from the repository.

### R5 - warm-up exclusion

| run | declared warm-up (steps) | analysed window (steps) | post-warm-up blocks if the file starts at step zero | meets the frozen 8-block rule |
|---|---|---|---|---|
| wm60_re12e6 | 24000 | 30000 | 6 | no |
| wm60_re12e6_nf5 | 24000 | 30000 | 6 | no |
| wm120_re12e6_archived_partial | 30000 | 32500 | 1 | no |

The audited stationarity routine computes every statistic on the whole file and only reports the declared warm-up. If the archived files start at step zero - the natural reading of the archived run length - the analysed window is dominated by the declared warm-up and the frozen eight-block rule is violated. A start-up transient inside the window would then be reported as non-stationarity of the sample window, which is exactly the pattern of the 5e-4 arm.

## 5. Supplementary findings

### S1 - Near-cancellation amplification of the total force

Provenance: committed force means; evidence grade A.

| run | cancellation amplification | closure residual % of total |
|---|---|---|
| wm60_re12e6 | 39.492 | 0.07591 |
| wm60_re12e6_nf5 | 3.082 | 0.00040 |
| wm120_re12e6_archived_partial | 7.014 | 0.01675 |

The total force is the residual of a much larger tangential and normal momentum-exchange pair, so a small relative change of the tangential component is amplified into a large relative change of C_T. This is the mechanism behind the 18.6x total-force swing at a 1.88x tangential ratio.

### S2 - The viscosity floor is the bulk collision viscosity

Provenance: container-local run summaries (not in the repository); evidence grade C.

```json
[
 {
  "record": "wm60_re12e6_nf5_summary.json",
  "nu_floor": 0.0005,
  "tau_bulk": 0.5015,
  "nu_bulk_from_tau": 0.0004999999999999819,
  "nu_bulk_equals_nu_floor": true,
  "re_effective_bulk": 7199.984195816639,
  "re_nominal": 12000000.0
 },
 {
  "record": "wm60_re12e6_summary.json",
  "nu_floor": 0.001,
  "tau_bulk": 0.503,
  "nu_bulk_from_tau": 0.0010000000000000009,
  "nu_bulk_equals_nu_floor": true,
  "re_effective_bulk": 3599.9920979081858,
  "re_nominal": 12000000.0
 }
]
```

The archived relaxation time satisfies tau = 0.5 + 3*nu_floor, so the two arms are not a single-parameter comparison: they run at two different effective bulk Reynolds numbers, both three orders of magnitude below the nominal Reynolds number. Any viscosity-floor ladder that does not decouple the bulk viscosity from the wall-model floor confounds the two.

### S3 - The confidence interval is centred on a different estimator than the reported C_T

Provenance: container-local analysis files (not in the repository); evidence grade C.

```json
[
 {
  "record": "wm60_re12e6_analysis.json",
  "sample_mean_force": 0.022147632098360657,
  "block_mean_force": 0.02214749660555556,
  "block_vs_sample_pct": 0.0006117710665203424,
  "n_samples": 61
 },
 {
  "record": "wm60_re12e6_nf5_analysis.json",
  "sample_mean_force": 0.4120242013114753,
  "block_mean_force": 0.4170014703333333,
  "block_vs_sample_pct": 1.2080040458825698,
  "n_samples": 61
 },
 {
  "record": "wm120_archived_analysis.json",
  "sample_mean_force": -0.19539018263636365,
  "block_mean_force": -0.18657442135294117,
  "block_vs_sample_pct": 4.511875245968373,
  "n_samples": 66
 }
]
```

The block-mean centre differs from the reported sample mean by more than one percent on the drifting arms, so the reported CI95 percentage is not the interval of the reported C_T. The classification of the arms is unaffected.

### S4 - Swing ratio under alternative normalisations

Provenance: committed values plus the repository friction line; evidence grade B.

| run | C_T / C_F(Re_eff) | effective bulk Re |
|---|---|---|
| wm60_re12e6 | 0.3496 | 3600.0 |
| wm60_re12e6_nf5 | 9.2620 | 7200.0 |
| wm120_re12e6_archived_partial | -1.0981 | 7200.0 |

Any constant area factor cancels in the arm-to-arm ratio, so the swing is invariant to the wetted-area versus length-squared choice; the effective-Reynolds normalisation changes it because the two arms have different bulk viscosities.

## 6. Inputs for the synthesis lane

Grade A (same-configuration comparison, recomputed here):

- the two archived L=60 arms share resolution, inlet speed, wetted area and normalisation, so their ratio is a same-configuration contrast; the recomputed ratio is 18.6035;
- the archived normalisation is the frozen wetted-area definition, verified to a few parts per million against an independent quadrature;
- the tangential momentum-exchange ratio and the near-cancellation amplification reproduce exactly, so the swing is a cancellation sensitivity and not a tangential force change of the same size.

Grade B (cross-configuration inference):

- the tail-versus-full window comparison; the tail window length is undocumented, so the tail value cannot be certified;
- the implied block scatter of each arm, which shows that the non-stationarity of the two failing arms is not a pure slow drift;
- the effective-Reynolds normalisation, which is only meaningful if the viscosity floor is the bulk collision viscosity.

Grade C (single source or container-local only):

- the archived run summaries and analysis files, which are not in the repository and carry the wetted area, the inlet speed, the bulk relaxation time and the tail window extremes;
- the origin of the 19x premise on the theme board.

Experiments required before any mechanism claim:

1. archive the raw force histories of the archived arms into the repository, with the step numbering and the warm-up convention, and re-run the stationarity test with the warm-up excluded;
2. run a tail-window stationarity test with at least eight one-flow-through blocks for the 5e-4 arm, to decide whether the arm converges to the tail value;
3. decouple the wall-model viscosity floor from the bulk collision viscosity and repeat the ladder, otherwise the ladder changes two parameters at once;
4. run the resolution ladder at a fixed viscosity floor, and the pure-bounce-back controls, which have never been executed;
5. warm the new ladder points for the same number of flow-throughs as the archived arms, otherwise new-versus-archived comparisons confound warm-up length with the viscosity floor.

## 7. Reproduction

```
python3 tools/suboff_accuracy/chh2_recompute.py \
    --sres-dir <directory with the archived run summaries> \
    --ledger <shared ledger file>
python3 tools/suboff_accuracy/chh2_make_report.py
python3 -m pytest tools/suboff_accuracy/chh2_test_recompute.py -q
```

Without the container-local run summaries the tool still runs and every quantity that depends on them is reported as unavailable.

## 8. Accounting, checks and limits

| item | value |
|---|---|
| remote solver runs | 0 |
| unit-test job | cj16977 |
| job cores | 2 |
| job wall seconds | 8.93 |
| job return code | 0 |
| container wall clock (h) | 2.0 |
| tool calls | 78 |

Checks not run:

- no solver run of any kind, by design of this lane;
- the full repository test suite was not run; this lane adds isolated tools and does not modify existing solver behaviour;
- the archived force histories could not be re-analysed because they are absent from the repository.

Overstated-claim guard: this report does not claim that the viscosity-floor mechanism is resolved, that any viscosity-floor bound is validated, or that any new production point is stationary.


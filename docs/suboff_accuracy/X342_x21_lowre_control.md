# X342 — container completion of the X21 frozen low-Re control (kind=audit, target=X21)

## 2027-01-01T11:45:00Z — run complete; frozen decision rule inconclusive; pre-registered tie-break infeasible (diverged)

### Scope and method

X21 (archived SUBOFF C_T implied-Reynolds / two-viscosity bookkeeping audit)
pre-registered a distinguishing experiment — a low-Re control whose declared
Reynolds number equals the actual one (no viscosity ladder) — and declared it
"not assessable" in the frozen corpus (only two 20-step smoke records with
Re <= 1e4). This lane completed that frozen experiment at container scale:

- Chain: D3Q19 BGK, hard-mask GEMM step (equilibrium inlet + copy outlet +
  free-slip walls, init=rest) — the zero-shared chain characterised by X331.
- Geometry: L=20, r_over_l=0.11668, nx=80 / ny=nz=42 (4L domain, X329/X331).
- Steps: 4066 = 1333 warmup (1 domain flow-through, >= 2 hull flow-throughs)
  + 2733 sampling (8.2 hull flow-through blocks; hull FTT = L/u = 333 steps).
- Extraction: control-volume force observer; C_T = F_x / (0.5 rho u^2 S) with
  the SP0-frozen analytic wetted area S = 0.31576485088492634 * L^2
  = 126.30594035397053 lu^2 (same convention as the archived records; X55/X150
  established the WSA-vs-analytic offset is a uniform +0.1076%).
- Frozen decision rule (X21 prereg, not relaxed): ratio = C_T /
  ((1+k) * C_F_ITTC(Re)), (1+k)=1.075, C_F_ITTC(Re)=0.075/(log10(Re)-2)^2.
  ratio in [0.5, 2] -> pipeline sound -> X21 supported; ratio >= 5 -> pipeline
  suspect -> X21 not supported; 2 < ratio < 5 -> pre-registered tie-break arm
  at Re=1e4 (same chain, same step budget).

### Results (all values from the evidence JSON, zero hand-typed)

| arm | Re (declared=actual) | tau | C_T (tail window) | line=(1+k)C_F | ratio | stationarity (split/trend/CI95) |
|---|---:|---:|---:|---:|---:|---|
| x342_re1000 | 1000 | 0.5036 | 0.19749960923841053 | 0.080625 | 2.4496075564454025 | stationary (0.0611% / 0.1434% / 0.0480%) |
| x342_re10000 | 10000 | 0.50036 | diverged (NaN at step 1114) | 0.02015625 | n/a | n/a |

- Primary arm: all 4066 forces finite; sampling window passes all three
  protocol section-4 pieces (half-window difference 0.0611% <= 2%, trend
  0.1434% <= 1%, CI95 over 8 hull-FTT blocks 0.0480% <= 1%). C_T is positive
  and stationary.
- Tie-break arm: force reached 2.6415683340127737e+143 at step 1113 and NaN at
  step 1114 (3.34 hull FTT, inside the warmup). tau = 0.50036 is below the
  BGK marginal-stability threshold tau >= 0.5004 from the X96 exact von
  Neumann spectrum; X96 additionally shows MRT unstable for tau <= 0.503 and
  cumulant unstable for tau <= 0.5015 at u=0.06, so **no production kernel in
  the family is stable at this tau** — the Re=1e4 control at L=20/u=0.06 is
  infeasible with the production kernel family, not merely with BGK.

### Adjudication against the frozen rule

- ratio = 2.4496 falls in the pre-declared inconclusive band (2, 5): the X21
  hypothesis is **neither supported nor falsified** by this control.
- The pre-declared tie-break (Re=1e4, same chain) is **infeasible**: it
  diverged at step 1114, and the X96 stability map shows the infeasibility is
  kernel-family-wide at tau = 0.50036.
- What the control does establish (new facts for the SP1 synthesis):
  1. The C_T extraction pipeline (CV force observer + SP0 analytic-area
     normalisation) is numerically sound at Re=1000: finite, positive,
     stationary C_T over 8.2 hull flow-throughs, no divergence, no sign
     anomaly. No X114-class normalisation defect is present in this chain.
  2. The frozen [0.5, 2] "sound" band is miscalibrated for laminar flow: at
     Re=1000 the boundary layer is laminar while the ITTC-1957 line is a
     turbulent correlation extrapolated below its validity range (as the X21
     prereg itself declared, "diagnostic only"). A ratio of 2.45 is physically
     plausible as laminar friction + form drag + L=20 staircase-geometry
     excess, and cannot by itself be separated from a constant multiplicative
     normalisation factor of the same size.
  3. A feasible Re=1e4 control requires tau >= 0.5004, i.e. a different
     (u, L) pair than the pre-registered one (e.g. larger u or L at the same
     Re) — a new pre-registration, out of scope here; or a remote run with a
     stabilised kernel.

### Verification

- Runner: `tools/suboff_accuracy/x342_x21_lowre_control.py` (segmented
  checkpoint execution; 8 run calls of <= 110 s each per arm).
- Tests: `tools/suboff_accuracy/x342_test_x21_lowre_control.py` (decision
  rule, ITTC line, stationarity three-piece, divergence handling; see test
  log in the mission report).
- Evidence: `docs/suboff_accuracy/X342_x21_lowre_control.json` (primary arm),
  `docs/suboff_accuracy/X342_x21_lowre_control_re1e4.json` (tie-break arm,
  divergence block).
- 0 remote jobs (remote queue gate closed at submission time: PENDING 446 >
  200, protocol section 0), 0 GPU, container wall time ~25 min of compute.

### Limits

- L=20 staircase geometry is far from converged (X326 power-law hypothesis
  open); the C_T magnitude is diagnostic, not engineering-accurate.
- The ITTC line at Re=1000/1e4 is below its validity range (diagnostic only,
  per the X21 prereg).
- Same-executor context; independent review pending. No "validated" claim.

Status: **待独立复核**.

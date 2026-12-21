# LBM-SPHERE-DRAG-SN-RE50-D32 R2 — Solver Fix: Force Caliber (standard → wet-node MEM)

**Mission**: m33654 (R2, solver/case fix) · **Anchor**: BENCH-LBM-SPHERE-DRAG-SN-RE50-D32
**Verdict**: **FAIL** — Cd=1.788 vs Schiller-Naumann 1.538 (+16.2% > 8% tol). The R2
force-caliber fix removed 90% of the R1 bias (4.071 → 1.788); the residual +16.2% is a
systematic configuration bias. The D=40 diagnostic (cj14544) shows the residual is
**grid-independent** (Cd D=32=1.788 vs D=40=1.789, +0.1%) — coarse resolution is
**excluded**; the residual is attributed to the 4D-box/25%-blockage configuration and/or
a residual force-caliber offset. Honest FAIL, no ref/tolerance/test modified.

## ① Case & reference

Steady incompressible flow past a smooth sphere at Re=50 (subcritical,
0.1<Re<1000); time-averaged drag coefficient C_D vs the standard
Schiller–Naumann correlation.

| Quantity | Value | Source |
|---|---|---|
| C_D,ref | 1.538096 | Schiller & Naumann (1933), Eq.(1); Clift, Grace & Weber (1978) Ch.2 |
| Tolerance | rel_tol = 8% on C_D | spec |

Reference independently recomputed: 24/50·(1+0.15·50^0.687) = 1.5380955537
(matches spec to 6 decimals; cross-checks LBM-SPHERE-DRAG and
LBM-SPHERE-DRAG-SN-RE50 case refs). **Reference is correct — no correction.**

## ② Method & implementation

Solver chain: `tensorlbm.general_sim` (GeneralSimEngine) — D3Q19 + BGK +
half-way bounce-back on the sphere surface + far-field BC.

| Param | Value |
|---|---|
| Lattice / collision | D3Q19 / BGK |
| D (cells) | 32 |
| Re | 50 (u_lb=0.05, nu_lb=0.032, tau=0.596, Ma=0.0866) |
| Domain | 128³ (explicit pad=1.5 → 4D box, transverse blockage 25%) |
| Force method | momentum_exchange (Ladd 1994) |
| **mem_variant (R2)** | **wet_node** (was `standard` in R1) |
| Steps | 3600 (predeclared stop: ≥200 samples after wake dev — met with 232) |
| Threads / node | 128 / n330 (loong64), 1.09 s/step, 68 min |

### Root cause (R1 FAIL, m33579) — confirmed as the dominant error

R1 pinned `mem_variant="standard"` — the Ladd (1994) **sum form**
`F = Σ_links (f_q(x_f) + f_opp(x_s))·c_q` that pairs the fluid-side
population `f_q(x_f)` with the solid-side population `f_opp(x_s)` sampled
from **two different steps**. On a curved staircase surface the linear
free-stream background does not cancel, leaving an O(1/tau) spurious drag
(`momentum_exchange.py` docstring: historical **+264.6%** Re=100 failure;
wet-node docstring: **+43.6 Cd** on a D40 sphere at t=0).

The spurious offset is **Re-independent**, so its *relative* impact grows
as the true drag shrinks with Re:

| Case | mem_variant | C_D,got | C_D,ref | rel err |
|---|---|---|---|---|
| Re=10, D=40 (m30460) | standard | 4.15231 | 4.151066 | **+0.03%** (offset ≪ Stokes drag) |
| Re=50, D=32 (m33579 R1) | standard | 4.071 | 1.538 | **+164.7%** (offset ≫ Re=50 drag) |
| Re=50, D=32 (m33654 R2) | **wet_node** | **1.788** | 1.538 | **+16.2%** |

The flow field itself is **correct** (verified: inlet u=0.05, effective
Re=48.97≈50, tau=0.596, domain 128³, D=32, diverged=false).

### Fix (minimal, 1 line)

`benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/run.py`:
`mem_variant="standard"` → `mem_variant="wet_node"`.

The wet-node MEM measures the momentum carried by the populations that have
just streamed onto the solid node (`f_q(x_s)`, post-streaming) over the
**complete** fluid→solid link set (including staircase corner links) — the
exact per-step momentum handed to the wall, free of the spurious linear
free-stream background (exact pairwise cancellation on the initial state).

**Effect (measured, cj14541)**: Cd 4.071 → 1.788, i.e. the force-caliber
bias was the **dominant** error (≈90% of the R1 bias removed). A residual
+16.2% remains — see ⑤/⑥.

## ③ Parameters

(see table in ②; full machine-readable source: `runs/LBM-SPHERE-DRAG-SN-RE50-D32/results.json`)

## ④ Results: ref vs got

| Quantity | ref | got (R2, wet_node, last-50% of 360 samples) | rel err | <8%? | <3%? |
|---|---|---|---|---|---|
| C_D | 1.538096 | 1.787566 | **+16.22%** | ✗ | ✗ |
| C_L | 0 (symmetry) | −0.000580 | — | ✓ (≈0) | ✓ |

Convergence statistics (from `forces.csv`, zero hand-copy):

| Window (steps) | n | mean C_D |
|---|---|---|
| 1800–3600 (official last-50%) | 180 | 1.7877 |
| 2400–3600 | 120 | 1.7844 |
| 2800–3600 | 80 | 1.7835 |
| 3000–3600 | 60 | 1.7833 |

Plateau: delta −0.0011 over 1200 steps (−0.06%); drift (last Q vs prev Q)
−0.56%. Instantaneous C_D oscillates 1.748–1.829 (vortex shedding,
St≈0.125, period ≈80 steps) around a flat mean.

## ⑤ Convergence / sensitivity

1. **Time convergence**: predeclared criterion met (232 ≥ 200 samples after
   wake development at step 1280); the last-50% window mean is flat to
   −0.06% over the final 1200 steps → the +16.2% is a **systematic bias,
   not a transient**.
2. **Force-caliber sensitivity** (the R2 intervention): standard → wet_node
   moves Cd by −2.28 (4.071 → 1.788) on the identical grid/domain/physics —
   the single largest error term, now removed.
3. **Resolution sensitivity** (measured, cj14544): D=40, same 4D box,
   wet_node, 3600 steps → Cd=1.7894 (last-50%), drift −0.61%. Vs D=32
   Cd=1.7876: **delta +0.1% — the residual bias is grid-independent**.
   Coarse resolution (D=32) is **excluded** as the cause of the residual.
4. **Blockage**: 25% transverse linear blockage (4D box). Precedent: the
   same box at Re=10 gave +0.03% (m30460), so the blockage effect at Re=10
   is <1%; at Re=50 (longer wake) it is expected to be a few percent —
   insufficient alone to explain +16.2%.

## ⑥ Failure modes & artifacts

- **R1 FAIL** (m33579): Cd=4.071, +164.7% — force-caliber bias (standard
  Ladd sum form), now fixed.
- **R2 FAIL** (this round): Cd=1.788, +16.2% — residual configuration bias
  at D=32/Re=50/4D-box. D=40 diagnostic (cj14544): Cd=1.7894 (+0.1% vs D=32)
  → **grid-independent**, resolution excluded. Candidates re-ranked:
  (a) 25% transverse blockage (expected +5–10% at Re=50), (b) residual MEM
  force-caliber offset (grid-independent), (c) compressibility (Ma=0.087,
  small).
- Expected value for this configuration: unbounded Re=50 Cd ≈1.55 +
  blockage ≈+5–10% (2D-cylinder analog at β=0.25 shows +10–15%; 3D sphere
  smaller) → ≈1.63–1.71; measured 1.788 → residual unexplained ≈+5–10%
  (force-caliber offset and/or blockage larger than estimated).
- Artifacts: `benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/{case.json,run.py,
  verdict.json,make_figures.py,figures/}`, `runs/LBM-SPHERE-DRAG-SN-RE50-D32/
  {forces.csv,results.json,final_field.npz}`, regression test
  `tests/test_lbm_sphere_drag_sn_re50_d32_wet_node.py` (3 tests pass;
  fails pre-fix).

## Error judgement (explicit)

- C_D vs Schiller–Naumann: **+16.22%** — **NOT <8%** (tolerance), **NOT
  <3%**. Honest FAIL.
- C_L: ≈0 (−0.0006) — symmetry preserved, <3% ✓.
- No reference value, tolerance, or test was modified to force a pass.

## Figures

- fig1: Cd convergence (R2 wet_node) vs Schiller-Naumann ref + 8% band.
- fig2: final mid-plane |u| field (wake structure, vortex street).
- fig3: Cd_got vs Cd_ref bar comparison with tolerance band.

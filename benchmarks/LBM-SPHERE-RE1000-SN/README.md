# LBM-SPHERE-RE1000-SN — 3D smooth-sphere drag at Re=1000 vs Schiller-Naumann

**Benchmark 专项·验证 R1** · anchor `BENCH-LBM-SPHERE-RE1000-SN` · mission 29893 · **verdict: FAIL**

## R3 recorded run and R4 draft

The [R3 report](report_r3_draft.md) and [tracked run](evidence/r3_D24_3k.json) record a drag coefficient of 0.52288 (+19.30% against the 8% gate). The [time history](figures/cd_vs_step_r3.png) and [partial pilot plot](figures/convergence_r3.png) were regenerated from the saved run files. The pilot plot has two coincident D24/3000 measurements. The original D24/1000 and D32/1000 files are absent, so it cannot establish convergence.

The [R4 draft](report_r4_draft.md) covers the later case-runner changes. The R4 raw run and figures are unavailable. The R3 failure belongs to the earlier run and does not evaluate the R4 runner. See the [intake ledger](../../docs/architecture/migrations/m30608-concurrent-sphere-intake-2026-12-08.json) for the original paths, checksums and limits.

## 1. Physics & reference

Uniform flow past a **smooth sphere** at **Re = U·D/ν = 1000** (edge of the
Schiller–Naumann validity window, subcritical regime with a fully developed
vortex street).  Time-averaged drag coefficient

    C_D = F_x / (0.5·ρ·U²·π·D²/4)

compared with the standard sphere-drag correlation

    C_D = 24/Re · (1 + 0.15·Re^0.687)   →   0.4383 at Re=1000
    (Schiller & Naumann 1935, Z. Ver. Deutsch. Ing.-Ges. 77:318-320)

**Reference audit** (recomputed in-environment, not transcribed):
`24/1000·(1+0.15·1000^0.687) = 0.43828814`; cross-check at Re=100 gives
`1.0917311`, matching the repo-verified `benchmarks/verified/sphere_re100`
B1 anchor.  Correlation family at Re=1000: S-N 0.4383 · Clift-Gauvin 0.347 ·
Turton-Levenspiel 0.455.  **Gate: |rel_err| ≤ 8% → C_D ∈ [0.4032, 0.4734]**.

## 2. Method (repo-verified sphere chain)

Same caliber as `benchmarks/verified/sphere_re100` (the chain that passed
Re=100/200 at ≤3%):

| item | choice |
|---|---|
| lattice | D3Q19 |
| collision | MRT (`collide_mrt3d_low_memory`) |
| wall | Bouzidi–Firdaouss–Lallemand **interpolated** bounce-back (`compute_q_sphere` → sub-cell q; `bfl_boundary_link_indices` + `bfl_bounce_back_sparse`) — smooth sub-cell wall |
| force | Ladd momentum exchange via **per-link ledger** (`bfl_force_ledger_sparse`, laboratory frame, wall-adjacent links only) — the pre-registered judgment observable |
| far field | Dirichlet clamp on lateral faces (`far_field_bc_3d`) |
| Re lock | `tau = 0.5 + 3·u_lb·D/Re` → Re_eff = 1000.000 exactly |
| averaging | last-20% sample-window mean |

Runner: `run.py` (CPU/GPU agnostic, `W8A_DEV` selectable; runs on the
Loongson CPU cluster via `run_compute` with `stage_dir`).

## 3. Results (all pilots, machine values from `runs/*.json`)

| run | D | steps | domain (cells) | τ | Cd (last-20% win) | err vs 0.4383 | drift | wall_s |
|---|---|---|---|---|---|---|---|---|
| pilot_D16 | 16 | 1000 | 128×96×96 | 0.5024 | 0.5942 | **+35.6%** | −2.16% | 516 s |
| pilot_D24_1k | 24 | 1000 | 192×144×144 | 0.5036 | 0.5776 | **+31.8%** | −1.44% | 1017 s |
| pilot_D32_1k | 32 | 1000 | 256×192×192 | 0.5048 | 0.5733 | **+30.8%** | +3.37% | 3761 s |
| **pilot_D24_3k** | **24** | **3000** | 192×144×144 | 0.5036 | **0.5229** | **+19.3%** | −1.96% | 4152 s |

All four runs are **outside the 8% gate** [0.4032, 0.4734].  No divergence;
mass drift ≈ 0 ppm; Cl ≈ 1e-4 (symmetric).

## 4. Convergence / sensitivity

1. **D-dependence (1k steps)**: 35.6% (D=16) → 31.8% (D=24) → 30.8% (D=32).
   The error decreases only ~5% over a 2× resolution increase — the
   under-resolved thin boundary layer (δ/D ≈ 0.03 at Re=1000 → 0.5–1 cell at
   D=16–32) is the dominant bias and is **not** cured by D=32.
2. **Time-dependence (D=24)**: 31.8% (1k) → 19.3% (3k).  The wake is still
   developing (drift −1.96%, <1.5 shedding periods at 3k; T_shed = 5D/u_lb =
   2400 steps).  A longer average would reduce the error further, but the
   spec requires ≥5 shedding periods (≥12k steps at D=24) — infeasible in a
   single 2-h cluster job at this CPU throughput (~3M cells/s).

## 5. Failure mode & next steps

**FAIL (honest).**  The BFL/MRT/D3Q19 chain — verified at Re=100/200 (≤3%) —
over-predicts the Re=1000 sphere drag by **+19–36%** in the feasible
resolution/domain/time envelope.  Three compounding causes:

1. **Boundary-layer resolution**: δ/D ≈ 0.03 at Re=1000; D=16–32 gives only
   0.5–1 cell across the layer.  The BFL sub-cell wall cannot capture the
   thin layer → effective body "fatter" → form drag over-predicted.
2. **Wake domain**: down=5D is far short of the spec's ≥20D; the Re=1000
   vortex street interacts with the outlet.
3. **Averaging time**: <1.5 shedding periods at 3k steps (spec: ≥5).

The full spec domain (40D×40D×40D at D=40 = 1600³ ≈ 4.1e9 cells) is
**infeasible** on this Loongson CPU (~3M cells/s, 2-h cluster job cap):
a single D=40/40k-step run is ~100+ h.

**Next steps** (not this task's scope — solver fix is out of band):
- GPU/accelerated LBM (CUDA/SDAA) with **D ≥ 60** and **down ≥ 15D**;
- or a wall-modeled / immersed-boundary high-Re chain (the repo's
  `ibm_sphere_surface_force` layer is a candidate);
- do **not** relax the 8% gate or change the reference.

## 6. Reproduce

```bash
# best (most-converged) pilot — D=24, 3000 steps
cd /root/tp-agent/work/m29893
OMP_NUM_THREADS=32 python3 benchmarks/LBM-SPHERE-RE1000-SN/run.py \
  --out benchmarks/LBM-SPHERE-RE1000-SN/runs/pilot_D24_3k.json \
  --D 24 --steps 3000 --lat 3 --up 3 --down 5 --sample 25
# verdict (machine values)
python3 -c "import json; d=json.load(open('benchmarks/LBM-SPHERE-RE1000-SN/verdict.json')); print(d['verdict'], d['rel_error'])"
```

Artifacts: `case.json` (spec) · `run.py` (runner) · `runs/pilot_*.json`
(force histories) · `verdict.json` (PASS/FAIL).

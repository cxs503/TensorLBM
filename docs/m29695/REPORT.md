# XVAL-LBM-AVERAGE-SURROUND-INIT — Round 2 (m29695): solver wiring restored on main

**Anchor**: `XVAL-LBM-AVERAGE-SURROUND-INIT` · **Mission**: m29695 (round 2, task-board handover after m29679 honest-FAIL)
**Repo**: TensorLBM · **Branch**: `agent/m29695` · **Threshold**: 15 % (owner precision standard)
**Verdict**: **PASS** — operator max `rel_f`(average_surround) = **2.399e-07** (< 15 %), 14/14 tests green, benchmark id=62 reproducible on HEAD.

---

## ① Problem setting and reference source

**Question.** When a free-surface cell is *born* (GAS → INTERFACE) or re-seeded as an
envelope shell, which equilibrium state should its population carry? TensorLBM's 2D
free-surface solver (`free_surface_lbm_2d.py`) had two birth sites with **no** API to
select the birth state, and the `init_mode` wiring that m17714 had landed was **reverted**
by m17768 (`ab2685302`, "1 个文件被门禁滤除"), leaving `main` with the module + tests but
**no solver integration** — 9/14 tests failed with `TypeError: ... got an unexpected
keyword argument 'init_mode'` and the registered benchmark (id=62) was not reproducible
(board audit m29579, L2 verdict).

**Reference source (zero hand-copy).** `Maarten-vd-Sande/lbm` @ `573a01c`,
`lbm/update_types.py`, function `average_surround` (line 135, called at line 42 when an
`INTERFACE`→`FLUID` conversion promotes a `GAS` neighbour to `INTERFACE`):

```python
mass[ix, iy] = 0
rho[ix, iy] = 0
u[:, ix, iy] *= 0
c = 0
for n in range(1, 9):
    if cell_type[ix_next, iy_next] & (CT.FLUID | CT.INTERFACE):
        c += 1
        rho[ix, iy] += rho_prev[ix_next, iy_next]
        u[:, ix, iy] += u_prev[:, ix_next, iy_next]
if c > 0:
    rho[ix, iy] /= c
    u[:, ix, iy] /= c
set_equi(ix, iy, equi, rho[ix, iy], u[:, ix, iy], v, t)
```

Three facts drive the transplant: the average covers **density as well as velocity**; it
reads the **previous-step** fields; and `mass` is set to **0** while `rho` is set from the
neighbours (the mass/rho asymmetry recorded as `tkc:oss-lbm-freesurf:avg-surround-mass-zero`).

**Method lineage.** The neighbour-averaged refill is the standard waLBerla
`EquilibriumRefilling` / `PdfRefillingSweep` (`getAverageDensityAndVelocity`) practice in
the Körner (2005) / Thürey (2007) free-surface LBM lineage; the OSS `average_surround`
is the same average with a zero-mass transient. This round's fix is **not** a new method —
it restores the already-validated `init_mode` API (m17714) on `main` and keeps the
`refill_policy` alias (m17768) for the filllevel-reconstruct-refill feature.

## ② Method and implementation

**Restored wiring** (this round, minimal diff on `main`):

| element | purpose |
|---|---|
| `src/tensorlbm/free_surface_init_modes.py` | **unchanged** — `birth_population` (D2Q9/D3Q19, `torch.roll` vectorised), `neighbour_average`, `average_surround_reference` (independent float64 NumPy oracle), mode registry `{legacy, fixed_rho, average_surround}` |
| `src/tensorlbm/free_surface_lbm_2d.py` | **re-wired** — `_init_new_2d` now accepts `init_mode` (overrides `refill_policy`) and is **unified** on `birth_population` for all four policies (`repo_average`/`walberla_equilibrium`/`fixed_rho`/`average_surround`); `_address_interface_layer`, `koerner_step_2d`, `free_surface_step_2d` thread `init_mode` into the two birth sites |
| `tests/test_free_surface_init_modes_xval.py` | **unchanged** — 14 tests (oracle parity, literal OSS port, semantics, threshold contrast, bit-identical regression, solver integration) |

**Key code pointers** (this round):
- `_init_new_2d` → `birth_population` unification: `src/tensorlbm/free_surface_lbm_2d.py:218-300`
  (the `init_mode`→`refill_policy` mapping at `:240-255`; the four-policy `rho_ref`/`mode`
  table at `:262-276`).
- Envelope birth site: `_address_interface_layer` `:318-372` — `init_mode="legacy"` keeps
  the historical waLBerla `EquilibriumRefilling` (neighbour-averaged density, zero
  isolated-cell fallback); an explicit mode refills an isolated shell at the liquid scale
  (`rho_ref = rho_liquid`) so `fill = mass / rho` cannot blow up through the density clamp.
- Conversion birth site: `koerner_step_2d` `:729-741` — `resolve_birth_mode(init_mode,
  site="conversion")`; this site is **dead code** (`to_iface` is always all-False), so the
  system-level contrast is carried by the envelope site only (honest scope limit, unchanged
  from m17605).

**Why the bit-identical regression now passes.** The test's `_pre_patch_init_new_2d`
replica uses the `D2Q9_SHIFTS` pull order `((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))`;
the pre-revert `_init_new_2d` used `_SHIFTS` (from `C`, last two links swapped), so the
float32 summation order differed by ~6e-8 even for the same mathematical average. The
unified `birth_population` path uses `D2Q9_SHIFTS` everywhere, making `legacy`/`fixed_rho`/
`average_surround` bit-consistent with the oracle and with each other.

## ③ Parameter table (dimensionless lattice units)

| quantity | value |
|---|---|
| lattice / stencil | D2Q9 (`c_s² = 1/3`) |
| relaxation time τ | 0.8 → ν = (τ−½)/3 = 0.1 |
| gravity | g_y = −1e−4 (hydrostatic Froude-scale forcing) |
| rho_liquid / rho_gas | 1.0 / 1.0 (pressure-matched free surface) |
| operator patch | 13×13, liquid `x<6`, interface `x=6`, gas `x>6` |
| birth cell | (iy, ix) = (8, 7) — 3 active neighbours, densities 1−δ, 1, 1+δ |
| density ramp | ρ = ρ₀ + s·[(y−6) + ½(x−6)], s ∈ {0, 0.02, 0.05, 0.15}, ρ₀ ∈ {1.0, 0.3} |
| velocity ramp | u_x = A cos(2πx/N), u_y = −A sin(2πx/N), A ∈ {0.005, 0.02, 0.08} (Ma ≤ 0.14) |
| dam break | 32×64 (160 steps) and 64×128 (80 steps), column nx/4 × 2ny/3, walls = SOLID |
| cells / steps in solver runs | 2048 / 8192 cells, 160 / 80 steps, 3+2 mode runs |
| threshold | 15 % relative (owner standard) |

## ④ Reference vs got (benchmark id=62, regenerated on HEAD)

`ref` = literal per-cell float64 transcription of the OSS body (+ independent float64
`set_equi`). `got` = TensorLBM `birth_population` (average_surround mode). Numbers are
generated by `development/experiments/xval_average_surround_init/make_tables.py` from
the [archived m29695 JSON](../../development/verification/free-surface-init/m29695/xval_results.json).

### Operator table

| case | active nbrs | ref rho | ref ux | got rho (avg) | rel_f (avg) | got rho (fixed) | rel_f (fixed) |
|---|---|---|---|---|---|---|---|
| C1_homogeneous | 3 | 1.000 | -0.019 | 1.000 | 2.40e-08 ✓ | 1.000 | 2.40e-08 ✓ |
| C2_pressure_gradient | 3 | 1.002 | -0.019 | 1.002 | 2.40e-07 ✓ | 1.000 | 2.00e-03 ✓ |
| C3_density_contrast | 3 | 1.300 | -0.019 | 1.300 | 4.66e-08 ✓ | 1.000 | 0.23 ✗ |
| C4_multiphase_like | 3 | 0.500 | -0.049 | 0.500 | 2.43e-08 ✓ | 1.000 | 1.00 ✗ |

**Isolated-cell case (documented deviation):** 0 active neighbours; OSS ref ρ = 0.000
(`set_equi` → empty population); TensorLBM `average_surround` ρ = 1.000 (population 1.000);
TensorLBM `fixed_rho` ρ = 1.000; historical zero fallback (`rho_init=None`) ρ = 0.000 —
the OSS state is reproduced exactly when asked for, and rescued when `average_surround` is
selected.

### System table (2D dam break)

| grid | steps | mode | births | inventory | rel drift | front | iface | finite |
|---|---|---|---|---|---|---|---|---|
| 32x64 | 160 | legacy | 6 | 300.102676 | 3.42e-04 | 16 | 37 | True |
| 32x64 | 160 | fixed_rho | 6 | 300.102692 | 3.42e-04 | 16 | 37 | True |
| 32x64 | 160 | average_surround | 6 | 300.102676 | 3.42e-04 | 16 | 37 | True |
| 64x128 | 80 | legacy | 0 | 1271.284538 | 2.24e-04 | 31 | 72 | True |
| 64x128 | 80 | fixed_rho | 0 | 1271.284538 | 2.24e-04 | 31 | 72 | True |

### Verdict (benchmark id=62, gate)

- operator max `rel_f`(average_surround) = **2.40e-07** → **PASS** (< 15 %) ✓
- operator max `rel_f`(fixed_rho) = **1.00** → **FAIL** (> 15 %) at multiphase-like contrast ✗
- system front max rel diff across modes = **0.00 %** ✓
- system inventory max rel drift = **3.42e-04** ✓
- all runs finite = **True** ✓
- **reproducible on HEAD**: `PYTHONPATH=src python development/experiments/xval_average_surround_init/run_xval.py` → exit 0, 11.9 s

## ⑤ Convergence / sensitivity (≥ 2 points)

1. **Velocity amplitude** A = 0.005 / 0.02 / 0.08 → `rel_f`(average_surround) =
   2.0e-08 / 2.4e-07 / 1.2e-07; `rel_f`(fixed_rho) = 2.00e-03 at every A. The agreement
   with the OSS reference is float32 round-off and does not degrade with Mach number; the
   fixed-rho deviation is set by the *density* field, not the velocity.
2. **Density contrast** s = 0 / 0.02 / 0.05 / 0.15 per cell → `rel_rho`(average_surround) =
   6.0e-08 / 1.9e-07 / 1.3e-07 / 1.5e-07 (flat); `rel_rho`(fixed_rho) = 6.0e-08 / 0.038 /
   0.091 / 0.23 — monotone growth, crossing the 15 % gate between s = 0.05 and s = 0.15.
   For a pressure-matched liquid (s ≲ 1e-3) the two modes are equivalent to 0.2 %; the
   choice becomes material only for a density-contrast (multiphase-like) interface.
3. **Grid refinement** 32×64 → 64×128: mode divergence stays 0 (front 16 → 31 cells,
   drift 3.4e-04 → 2.2e-04). At 64×128 **no birth occurred** within the 80-step window —
   reported as a limitation, not a pass (unchanged from m17605).

## ⑥ Failure modes, artifacts, repro

**Failure modes observed / handled**
- zero-population birth (legacy) → `fill = mass / 1e-6` amplification; fixed by the
  `average_surround` liquid-scale fallback (test `test_isolated_birth_falls_back_to_reference_density`);
- mode typos silently changing physics → `normalize_init_mode` raises `ValueError`
  (test `test_init_mode_validation_rejects_typos`);
- **the m29679 failure mode** — a repair that was never committed (`changed_files: []`)
  left `main` with red tests and a stale benchmark; this round **commits the wiring** and
  **regenerates the artifacts** on the working tree so the push-merge lands them on `main`.

**Artifacts** (m29695 historical delivery)

| path | content |
|---|---|
| `src/tensorlbm/free_surface_lbm_2d.py` | `init_mode` wiring (legacy default, bit-identical) |
| `tests/test_free_surface_init_modes_xval.py` | 14 tests — **14 passed** |
| `development/experiments/xval_average_surround_init/run_xval.py` | whole experiment (repro) |
| [xval_results.json](../../development/verification/free-surface-init/m29695/xval_results.json) | raw machine-readable result |
| [xval_tables.md](../../development/verification/free-surface-init/m29695/xval_tables.md) | generated tables (§4) |
| `xval_ref_vs_got.png` | figure cited in the original report, absent from tracked delivery |
| `xval_run.log` | run log cited in the original report, absent from tracked delivery |

Rendering the archived JSON reproduces the numerical table rows. The archived table records 11.9 s and the JSON records 12.1 s. Both values are preserved.

**Repro**

New local runs write to `outputs/xval_average_surround_init/`. The [migration ledger](../architecture/migrations/average-surround-m29695-evidence-handoff-2026-12-03.json) records the two archived outputs and the missing originals.
```bash
cd /root/tp-agent/work/m29695
PYTHONPATH=src python -m pytest tests/test_free_surface_init_modes_xval.py -q   # 14 passed
PYTHONPATH=src python development/experiments/xval_average_surround_init/run_xval.py  # VERDICT 2.399e-07 PASS
```

**Regression scope** (this round): `test_free_surface_filllevel_reconstruct_refill.py` +
`test_free_surface_dispersion.py` (35 passed) and `test_lng_sloshing.py` +
`test_wave_tank2d_tank.py` (39 passed) — the `refill_policy` alias and the 2D solver
consumers are untouched. The full `test_free_surface*.py` sweep exceeds the 120 s local
budget (3D/MPI-heavy files); the 2D-module consumers (the only files that import
`free_surface_lbm_2d`) are all green.

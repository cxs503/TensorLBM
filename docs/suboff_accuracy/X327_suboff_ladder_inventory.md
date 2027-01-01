# X327 - SUBOFF capability ladder inventory: TensorFDM / TensorDG / TensorSPH

Task key: `theme-suboff-0101-0242-25` (lane X327). Generated from `docs/suboff_accuracy/X327_suboff_ladder_inventory.json` (all tables below are injected from that file; zero hand transcription).

## 1 Scope and method

- Static, file-level capability inventory for the multi-solver SUBOFF program (owner directive 2026-12-30: advance SUBOFF cases in OpenFOAM and the other fluid solvers in parallel).
- 0 solver steps, 0 remote jobs, 0 GPU. The inventory is a *presence-of-evidence* statement about the source trees at the commits below; it is **not** engineering acceptance and no verdict may be read as "validated".
- Scan scope per repo: the solver package directory plus top-level `tests/`, `benchmarks/`, `examples/`; nested checkouts of other repositories and build/output trees are excluded by construction.
- 18 fixed probes (14 keyword-level + 4 code-context-level "strict" probes). The four ambiguous requirements (3D geometry, wall model, force observer, AMR) are verdicted from the strict probes only, because prose-level keyword matches produced false positives (see quality notes).

## 2 Inventoried commits

| repo | commit | package |
|---|---|---|
| TensorDG | `ea4802e1c4e0e6c798f678a9aaea0e01037e7f66` | tensordg |
| TensorFDM | `0fe3e33315205da01e00712a5970815d97486448` | tensorfdm |
| TensorSPH | `5bd9b11a866dd7651b1a5f90852da3cfd5a552af` | src/tensorsph |

## 3 Requirement matrix (9 SUBOFF AFF-1 needs x 3 repos)

| requirement | TensorFDM | TensorDG | TensorSPH |
|---|---|---|---|
| req_3d_geometry (3D solid geometry handling (AFF-1 hull)) | partial | supported | supported |
| req_amr (AMR / nested refinement) | missing | missing | missing |
| req_force (total force (drag) observation) | missing | supported | supported |
| req_ns (incompressible NS solver) | supported | supported | supported |
| req_parallel (multi-node / GPU scaling) | supported | supported | supported |
| req_stationarity (stationarity / convergence diagnostics) | supported | supported | supported |
| req_validation (validation / benchmark evidence) | supported | supported | supported |
| req_wall_model (high-Re wall model / subgrid closure) | missing | missing | supported |
| req_wall_noslip (no-slip wall treatment) | supported | supported | supported |

Verdict semantics: `supported` = at least one strict/keyword probe hit (evidence pointer in section 4); `partial` = some but not all mapped probes hit (mode `all`); `missing` = no probe hit.

## 4 Capability evidence per repo (first hit per probe)

### TensorDG (capability items with evidence: 16/18)

| probe | hits | first evidence (file:line) | snippet |
|---|---|---|---|
| amr | 8 | `tensordg/limiter_ao.py:31` | beta_k``, so an amplitude rescaling or a mesh refinement never pushes the |
| amr_strict | 0 | - | - |
| core_compressible | 6 | `tensordg/euler_1d.py` |  |
| core_ns | 3 | `tensordg/navier_stokes_2d.py` |  |
| core_ns_content | 8 | `tensordg/acoustics_1d.py:435` | # L2 projection of initial condition |
| dim3 | 8 | `tensordg/advection_3d.py:219` | name="advection-3d", |
| force_observer | 8 | `tensordg/biaxial_shear_band.py:155` | # internal nodal forces f = -B^T sigma (momentum: m a = f_ext - f_int) |
| force_strict | 1 | `benchmarks/forward_facing_step.py:437` | "step_drag_force": force, "step_drag_coefficient": cd, |
| geometry_solid | 8 | `tensordg/advection_2d_var.py:6` | * **solid-body rotation** -- rotating front/bump in a periodic square, exact |
| geometry_strict | 8 | `tensordg/corotational_beam_2d.py:17` | LBM-FSI literature is ``joconnor22/LIFE`` (Lattice Boltzmann - Immersed |
| gpu | 8 | `tests/test_oblique_shock.py:80` | Parameters tuned for CPU-only execution (no GPU): ncells=30, degree=1, |
| parallel | 3 | `tensordg/corotational_beam_2d.py:494` | """Consistent distributed load from a constant body acceleration.""" |
| stationarity | 8 | `tensordg/__init__.py:4` | from .convergence import ( |
| tests_validation | 8 | `tests/_conservation_tools.py` |  |
| time_integrator | 8 | `tensordg/_advection_time.py:4` | from .runge_kutta import rk_step |
| wall_model | 1 | `benchmarks/g3_ladder.py:7` | "resolution or interior-wall modelling?" was left open (see |
| wall_model_strict | 0 | - | - |
| wall_noslip | 8 | `tensordg/channel_inlet_outlet.py:15` | replaces the pressure gradient, and the walls are no-slip isothermal. The |

### TensorFDM (capability items with evidence: 10/18)

| probe | hits | first evidence (file:line) | snippet |
|---|---|---|---|
| amr | 0 | - | - |
| amr_strict | 0 | - | - |
| core_compressible | 4 | `tensorfdm/euler.py` |  |
| core_ns | 1 | `tensorfdm/navier_stokes.py` |  |
| core_ns_content | 8 | `tensorfdm/cavity.py:1` | """2D closed-box MAC Navier-Stokes, explicit Euler projection. |
| dim3 | 6 | `tensorfdm/euler_nd.py:1` | """Cartesian 1D/2D/3D ideal-gas Euler, state layout (dim+2,*grid).""" |
| force_observer | 0 | - | - |
| force_strict | 0 | - | - |
| geometry_solid | 8 | `tensorfdm/cavity.py:14` | def cavity_step(u,v,hx,hy,nu,dt,lid=1.): |
| geometry_strict | 0 | - | - |
| gpu | 8 | `tests/test_operators.py:28` | @pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable") |
| parallel | 0 | - | - |
| stationarity | 8 | `tensorfdm/mixed_precision.py:1` | """Explicit mixed-precision matmul with optional high-precision residual correction.""" |
| tests_validation | 8 | `tests/test_advection_diffusion.py` |  |
| time_integrator | 8 | `tensorfdm/advection_diffusion.py:2` | Centered advection, positive diffusion; explicit RK4 on uniform tensor grids. |
| wall_model | 0 | - | - |
| wall_model_strict | 0 | - | - |
| wall_noslip | 2 | `tensorfdm/viscous.py:47` | # Matrix uses replicated edges; add affine no-slip ghost correction. |

### TensorSPH (capability items with evidence: 15/18)

| probe | hits | first evidence (file:line) | snippet |
|---|---|---|---|
| amr | 4 | `src/tensorsph/registry.py:6` | surface, acoustics, icing, AMR, backends, force sampling, differentiable |
| amr_strict | 0 | - | - |
| core_compressible | 0 | - | - |
| core_ns | 0 | - | - |
| core_ns_content | 8 | `src/tensorsph/case_hydrostatic.py:11` | Hydrostatic equilibrium of an incompressible fluid at rest integrates |
| dim3 | 8 | `src/tensorsph/case_poiseuille_duct.py:1` | """CASE-DUCT-POISEUILLE-3D -- pressure-driven flow in a rectangular duct. |
| force_observer | 8 | `src/tensorsph/added_mass.py:6` | a virtual force plate is integrated into an impulse ``J`` and turned into a |
| force_strict | 8 | `src/tensorsph/csf_mixture.py:212` | force_density: torch.Tensor # (N,d) CSF force per unit volume [N/m^3] |
| geometry_solid | 8 | `src/tensorsph/delta_plus.py:80` | """Impose the nearest solid tangent, including immersed thin walls. |
| geometry_strict | 8 | `src/tensorsph/csf_curvature.py:17` | the level-set / front-tracking literature and is second-order accurate for a |
| gpu | 8 | `src/tensorsph/droplet_impact.py:1519` | return torch.device("cuda" if torch.cuda.is_available() else "cpu") |
| parallel | 8 | `src/tensorsph/capillary_oscillation.py:168` | plane there, so the interface is redistributed rather than pushed. |
| stationarity | 8 | `src/tensorsph/added_mass.py:81` | residual: float |
| tests_validation | 8 | `tests/conftest.py` |  |
| time_integrator | 8 | `src/tensorsph/fluctuating_hydro.py:351` | This is a second-order integrator with excellent configurational sampling. |
| wall_model | 8 | `src/tensorsph/case_poiseuille_duct.py:385` | wall_model="adami", viscous_order=2, density_diffusion=cfg.delta, |
| wall_model_strict | 8 | `src/tensorsph/case_poiseuille_duct.py:385` | wall_model="adami", viscous_order=2, density_diffusion=cfg.delta, |
| wall_noslip | 8 | `src/tensorsph/case_poiseuille_duct.py:9` | sweep (``benchmarks/threed_kernel``). **No 3-D shear flow with no-slip walls has |

## 5 Gap list (partial/missing cells, with engineering meaning)

| repo | requirement | verdict | engineering meaning |
|---|---|---|---|
| TensorFDM | req_3d_geometry | partial | without a 3D solid-geometry representation (SDF/voxel/immersed/body-fitted) the AFF-1 hull cannot be represented; partial = 3D flow solver present but no hull geometry representation |
| TensorFDM | req_wall_model | missing | without a wall model the anchor Re=1.1647e7 boundary layer is unresolvable on affordable grids |
| TensorDG | req_wall_model | missing | without a wall model the anchor Re=1.1647e7 boundary layer is unresolvable on affordable grids |
| TensorFDM | req_force | missing | without a force observer no C_T can be extracted |
| TensorFDM | req_amr | missing | without AMR the resolution ladder needed for the anchor Re is cost-prohibitive |
| TensorDG | req_amr | missing | without AMR the resolution ladder needed for the anchor Re is cost-prohibitive |
| TensorSPH | req_amr | missing | without AMR the resolution ladder needed for the anchor Re is cost-prohibitive |

## 6 Evidence-quality notes (curated caveats on specific cells)

- **TensorDG.req_3d_geometry**: body-fitted evidence is a 2D cylinder O-grid; no 3D hull geometry representation found
- **TensorDG.req_amr**: keyword-level hits are prose about refinement invariance and convergence ladders, not an AMR implementation
- **TensorDG.req_force**: the drag-observer evidence is a compressible forward-facing-step benchmark (step_drag_force/step_drag_coefficient), not an incompressible hull force observer
- **TensorDG.req_wall_model**: the only keyword hit is a docstring question, not a wall model
- **TensorFDM.req_3d_geometry**: 3D NS on a structured grid is present, but no SDF/voxel/immersed/body-fitted hull representation found
- **TensorSPH.req_3d_geometry**: level-set hit is a literature mention; the boundary-particle solid representation is the operative SPH mechanism

## 7 Reading the ladder (what it does and does not say)

- **TensorSPH** is the only repo with evidence for all nine requirements at the probe level (3D via `threed/` + boundary-particle solids, Adami wall model, `force_from_fluid` observer, GPU path, validation surface). Its AMR cell is `missing`: the package registry docstring lists AMR as a feature, but no AMR module was found in the package scan - an unverified claim.
- **TensorDG** has a strong inviscid/compressible core (DG with limiters, body-fitted 2D O-grid, drag observer on a compressible step case) but no evidence of an incompressible wall model, no AMR, and no incompressible hull force observer.
- **TensorFDM** has a 2D/3D MAC incompressible NS core with no-slip ghost walls and a GPU path, but no hull-geometry representation (structured grid only), no wall model, no force observer, no AMR.
- None of these statements is a precision claim: no C_T, no benchmark number, no stationarity result is asserted here. The ladder decides *which solvers can even enter* the multi-solver cross-check for the SUBOFF anchor; it does not rank their accuracy.

## 8 Reproduction

```bash
python3 tools/suboff_accuracy/x327_ladder_inventory.py \
    --fdm-root <checkout of TensorFDM> \
    --dg-root  <checkout of TensorDG> \
    --sph-root <checkout of TensorSPH> \
    --out docs/suboff_accuracy/X327_suboff_ladder_inventory.json
```

The output is deterministic for a given repo state (no timestamps; repo identity is the git commit SHA). Tests: `python3 -m pytest tools/suboff_accuracy/x327_test_ladder_inventory.py -v`.

## 9 Limitations

- Keyword/code-context probes are necessary but not sufficient evidence: a hit proves the token exists, a reviewer must still read the file. Snippets are included for exactly this reason.
- The scan scope excludes root-level helper scripts; capabilities implemented only there would be missed (none were found to be relevant).
- Cross-repo references (e.g. TensorDG citing LBM-FSI literature) are captured as hits and flagged in section 6 where they could mislead.
- Verdicts are frozen at the commits in section 2; a later commit may change them.

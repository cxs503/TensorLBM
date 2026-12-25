# LBM-SPHERE-DRAG-SN-SWEEP

Sphere drag coefficient vs the Schiller-Naumann correlation, Re sweep 10-400.
Mission 35084, round 1.

## Physics

Uniform flow past a 3D sphere at sub-critical Reynolds number. The total drag
coefficient

    Cd = Fx / (0.5 * rho * U^2 * pi R^2)

is compared against the Schiller-Naumann (1933) correlation
`Cd = 24/Re * (1 + 0.15*Re^0.687)` (valid 0.1 < Re < 1000; cross: Clift,
Grace & Weber 1978, Fig. 2.4) at Re = 10, 50, 100, 200, 400. Tolerance:
|rel_error| <= 8% per arm.

## Configuration (spec-faithful where the engine allows)

| item | value |
|---|---|
| lattice / collision | D3Q19 / BGK |
| wall | half-way bounce-back (GeneralSimEngine's only wall; the spec's BFL interpolated wall lives in the separate sparse-kernel route — ecosystem friction, see case.json) |
| sphere diameter | D = 40 lattice units |
| domain | 80x80x80 (0.5D padding per side; spec's "~1.6% blockage" claim is inconsistent with 80^3+D=40 — 19.6% area blockage; far-field BCs are free-stream, so no Faxen confinement correction applies) |
| steps | 16000 |
| Re control | viscosity = 1/Re per arm (inlet_velocity = reference_length = 1.0), u_lb = 0.05, tau = 0.5 + 3*u_lb*D/Re — Re locked exactly |
| force | primary = wet-node momentum exchange (spec `momentum_exchange_wet_node`); cross-check = pressure + friction integration, same run (ForceMethod.BOTH) |
| scoring | mean of the last 20% of force samples (same window rule as benchmarks/verified/sphere_re100 and sphere_re200) |

## One-key repro (one Re per invocation; cluster-shardable)

    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 10  --out runs/sn_sweep_re10.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 50  --out runs/sn_sweep_re50.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 100 --out runs/sn_sweep_re100.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 200 --out runs/sn_sweep_re200.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py --re 400 --out runs/sn_sweep_re400.json

## Verdict / figures (zero hand-copy)

    python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_verdict.py \
        --runs runs/sn_sweep_re10.json runs/sn_sweep_re50.json runs/sn_sweep_re100.json \
               runs/sn_sweep_re200.json runs/sn_sweep_re400.json \
        --out benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/verdict.json
    python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_figures.py \
        --runs runs/sn_sweep_re10.json runs/sn_sweep_re50.json runs/sn_sweep_re100.json \
               runs/sn_sweep_re200.json runs/sn_sweep_re400.json \
        --outdir benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/figures

## Predecessor evidence (why all arms are run fresh)

* `LBM-SPHERE-DRAG-SN-RE50` R2 "PASS" (Cd=1.512) is not reusable: its
  run.py physics config yields engine Re=100 (inlet_velocity=1e-4,
  viscosity=1e-6, reference_length=1), and the R3 independent audit
  (`audit.json`, m30963) rerun diverged at step 2736 with Cd trending to
  ~0.83.
* `LBM-SPHERE-DRAG-SN-RE400` R1 FAIL (m33213): root cause (a) solid
  initialized in free stream — fixed in the engine (`ux0[solid]=0`,
  regression test `tests/test_wet_node_initial_rest_contract.py` passes);
  (b) wet-node MEM incompatible with BFL interpolated walls — this sweep
  uses bounce-back walls, for which wet-node is the consistent estimator
  (returns exactly 0 on the initial state).
* Verified registers `benchmarks/verified/sphere_re100` (D40, 280x280x320,
  +2.77%) and `sphere_re200` (D16-28 ladder, <=3%) used the sparse-kernel
  BFL route on GPU; they corroborate the reference values but are not the
  spec's engine/wall/force combination, so they are cited as cross-evidence
  only.

## Result (round 1, 2026-12-25): FAIL

| Re | Cd_ref | Cd_wet_node | Cd_pf | rel_err (wet) | within 8% |
|---|---|---|---|---|---|
| 10 | 4.151066 | 8.564731 | 6.499008 | +106.3% | no |
| 50 | 1.538096 | 2.875800 | 2.020300 | +87.0% | no |
| 100 | 1.091731 | 1.963586 | 1.380603 | +79.9% | no |
| 200 | 0.805615 | n/a (lost) | n/a | n/a | no |
| 400 | 0.611897 | n/a (diverged step 1383/529) | n/a | n/a | no |

Root cause: the spec's 80x80x80 domain (0.5D padding) is too small for D=40 — the
lateral Dirichlet free-stream BCs at 0.5D from the sphere clamp the disturbed flow
and inflate Cd systematically (strongest at low Re). The spec's own "~1.6% blockage"
claim is inconsistent with 80^3 (actual 19.6%); 1.6% corresponds to the
280x280x320 register domain, infeasible on the CPU cluster (65h+ per arm).
Secondary: BGK+half-way-BB diverges at tau-0.5<=0.015 (Re=200/400 arms); the engine's
AUTO policy selects MRT for Re<1000 and both verified registers ran MRT stably.
Convergence of the completed arms is clean (window drift < 0.03%), so the bias is
genuine, not a transient. See verdict.json for the full analysis and next steps.

# ADNUM C12 — D2Q9 collision linearization: analytic vs FD vs AD

Parent: [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base `f86c79f8dffe1d834b3bc456ad245af1075b7c09`. No neural-network training.

## Scientific question and method

For a fixed collision operator C, f_post = f - C(f-f_eq(f)), and P = I - C(I-J_eq). The traditional von Neumann operator is A(k) = diag(exp(-i k.c)) P. The existing NumPy analytic stability path remains the default. The new module `collision_linearization` uses the production D2Q9 macro/equilibrium primitives for the forward map, with matched Torch analytic, central finite difference and local batched reverse AD Jacobians. Analytic and FD do not invoke AD. Only derivative construction differs in the timing comparison; all produce the same local 9x9 matrices. No global dense Jacobian, new flow model, or changed stability threshold. Fixed BGK/MRT matrices, positive density above clamp, no forcing/boundaries/state-dependent relaxation rates.

Existing `collision_jacobian`, `amplification_matrix`, `spectrum`, `lambda_max_grid`, `spectral_radius` and `stability_point` accept a keyword `derivative_backend="ad"|"finite_difference"`. NumPy scan and eigenanalysis remain CPU.

## Reproducibility

```bash
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_adnum_c12.py
python examples/adnum_c12.py --device cpu --output c12_evidence.json
python examples/adnum_c12_memory.py
# GPU kernel timing and allocated-memory probe, pending real GPU:
python examples/adnum_c12.py --device cuda --output c12_cuda.json
```

Original CPU JSON (all samples and 20-step histories) is archived losslessly in [adnum_c12_cpu_evidence.json.gz.b64](adnum_c12_cpu_evidence.json.gz.b64). Decode with `base64 -d docs/research/adnum_c12_cpu_evidence.json.gz.b64 | gzip -d > c12_original.json`. SHA-256 of original JSON: `58d07641e5b16f89cbf73492f3fd274deee7627d11288cf0d552c96f27efe426`. CPU memory rows: [adnum_c12_memory.json](adnum_c12_memory.json). Local isolated source replay: exact new module/tests/benchmark hashes match uploaded blobs; relevant base D2Q9 and von Neumann functions plus proposed adapter were reproduced in an isolated package. Not full-checkout or full CI evidence.

Environment: AMD EPYC 9V74, x86_64, one CPU thread, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, FP64. Three warmups, seven measurements each. Nine new targeted tests passed. 18 timing configurations = 126 measured calls.

## Local Jacobian timing (median ms)

| Kind | Cells | Analytic | Centered FD | AD | AD/analytic | FD/AD |
|---|---:|---:|---:|---:|---:|---:|
| BGK | 32 | 0.1399 | 0.3366 | 1.2270 | 8.77 | 0.27 |
| BGK | 256 | 0.3425 | 0.6575 | 1.5577 | 4.55 | 0.42 |
| BGK | 4096 | 4.5244 | 18.4914 | 11.5456 | 2.55 | 1.60 |
| MRT | 32 | 0.1406 | 0.2805 | 1.1102 | 7.90 | 0.25 |
| MRT | 256 | 0.3328 | 0.7179 | 1.4736 | 4.43 | 0.49 |
| MRT | 4096 | 3.3790 | 15.6287 | 11.6268 | 3.44 | 1.34 |

Maximum relative Jacobian difference vs analytic: AD 2.3523e-16; FD 1.6416e-10. Non-equilibrium states and moment conservation verified in the tests. The AD overhead decreases with batch size in these three measured configurations, but analytic remains faster throughout; no claim of universal crossover. The ratios are full-Jacobian ratios, not the project's forward-plus-reverse scalar-gradient 3x target. These timings are not full-flow or whole stability-scan speedups.

## Stability and nonlinear modal replay

24 (BGK/MRT x tau .45/.55/.8/1.2 x Ma 0/.15/.35) scans, 17x17 first-quadrant wavevectors, include zero mode. 6 unstable diagnostics at tau=.45 (outside normal solver tau>.5); remaining 18 non-growing on the sampled grid at original tolerance 1e-9. Three backends agree on all verdicts. Worst absolute spectral-radius difference over the entire grid: AD vs analytic 7.3275e-15, FD vs analytic 3.1437e-10. This is a finite-grid linear stability comparison, not proof of general nonlinear stability. Diagnostic tau=.45 is never passed to the production flow solver.

Six nonlinear periodic replays: BGK/MRT, 16/32/64 squared grids, tau=.8, base ux=.05, perturbation amplitude 1e-6, 20 collide-stream steps with independent roll streaming. Compare complex Fourier coefficient to AD-linearized eigenmode evolution. Maximum relative Fourier-vector difference 2.9918e-10. The replay uses the same nonlinear collision primitives, not an independent physical experiment. Eigenmode selection is from predicted eigenvectors; does not establish full stability boundary.

## CPU RSS probe

One independent process per configuration; small 32-cell warmup followed by one target call. Linux ru_maxrss high-water baseline and final peak, not exact tensor allocator or full simulation peak. One sample per configuration.

| Cells | Backend | baseline MiB | peak MiB | increment MiB |
|---:|---|---:|---:|---:|
|4096|analytic|254.41|266.62|12.21|
|4096|FD|254.54|286.21|31.68|
|4096|AD|312.89|337.46|24.57|
|32768|analytic|256.40|350.16|93.76|
|32768|FD|256.52|511.40|254.88|
|32768|AD|314.65|520.04|205.39|

All methods return the same 648 bytes/cell FP64 output. At 32768 cells the AD increment is 2.19x analytic and below FD, but the absolute AD process peak exceeds FD owing to the higher warmed runtime baseline. Do not infer steady-state peak or GPU memory.

## Limits and remaining acceptance

CPU replay is complete for this local scope; full package CI, independent rerun, GPU timing/allocated peak, larger scales, FP32 and production collide_bgk/collide_mrt integration regression must be checked. Existing solver parity and physics gates remain unchanged. No forced use of AD in explicit production stepping; use the new backend when stability/linearization is needed. Future C13 should handle differentiated boundary operators, C12 extension should include state-dependent collision models. This case supports derivative-correctness and measured implementation-cost claims only, not engineering qualification or paper submission readiness.

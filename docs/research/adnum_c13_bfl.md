# ADNUM C13 — fixed-topology BFL boundary and D2Q9 sensitivity

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorLBM 91dd4d98cce79f52d7710974ab72b3e21a194829. Classical numerical methods only.

## Scope and algorithm

Opt-in BFLLinearization gathers only cut links from a fixed 2-D mask, then applies the existing alpha_bfl and post-stream solid-side rewrite. Geometry q=s_f/(s_f-s_s), half-way fallback for missing behind-fluid node on q<.5, clipping [.05,.95], alpha=2 below/equal half and 1/q above. Reflected value=(-1+alpha*(.5+q))*f_i_pre+(1-alpha/2)*f_opp_pre+(1-alpha*q)*f_i_stream-alpha*e_minus, e_minus=3*w_i*c_i dot u_w, fixed wall density one. Preserve production D2Q9 W (float32 rounded table) for wall coefficient parity, W_EXACT for equilibrium. Analytic directional derivative applies product/quotient rule including dq=(s_f*ds_s-s_s*ds_f)/(s_f-s_s)^2 and the active clipping/fallback branch. AD applies jvp to identical packed map. FD rejects any changed mask or interpolation regime. At exact q=.5 analytic/AD choose original low branch; not a unique classical derivative. No topology/remeshing derivative, other alpha schemes, postcollision correction, moving geometry kinematics, 3D, or production default change.

The short rollout uses the repository D2Q9 macroscopic/equilibrium, BGK in fluid cells, preserved solid postcollision states, periodic streaming and BFL rewrite (same order as existing Couette verification). Analytic forward sensitivity differentiates BGK density/momentum/velocity/equilibrium and the boundary action; AD propagates jvp of each step; FD uses two perturbed forward paths and baseline. This is a single directional derivative, not full gradient or reverse scalar loss timing. Positive density and fixed tau; no forcing, open boundaries or turbulence. Circle radius perturbation changes SDF within fixed mask. Couette wall speed anchor includes initial profile derivative, explicitly analytic in final script.

## Reproduction and provenance

CPU FP64 one thread, Python 3.13.5, torch 2.10.0+cpu. Isolated replay, not full checkout (GitHub DNS unavailable). Existing D2Q9 primitives replayed from C12 archive with original W/OPPOSITE tables added; original BFL forward subset reconstructed from the retrieved 3baa301e2b4a2feecec07e7159ffa667906d9415 source, including original uncut division. Not a byte-identical full original source file. In real checkout tests import original interpolated_bounce_back_2d. All four new Git blobs match executed files. Initial timing benchmark used AD only to initialize the separate Couette analytic reference derivative; after replacing it with explicit formula, Couette anchors and 11 tests rerun. Timing loops unchanged. 11 targeted tests pass; original full suite/CI unverified.

```sh
python -m pip install -e .
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_bfl_linearization.py
python -m examples.adnum_c13
python -m examples.adnum_c13_diagnostics
base64 -d docs/research/adnum_c13_cpu_evidence.json.gz.b64 | gzip -d > c13_archive.json
```

Lossless JSON-value archive includes all timing samples, Couette anchors, diagnostic paths and memory. Decoded compact SHA256 d5b9d089b5a32fa6b06420bfe146e3a7cf9651b21692029a1f6bab65bba5439a. Original pretty c13_evidence.json SHA256 89e5ddb0581947c0a7c4f25d3f4fd8efec29fcf9c1b911f7362f6520c415318e, c13_diagnostics.json 1476e4cc7adff6e3fd63490888506d840e0cae3c47dd1105e38732c6a2638a33.

## Actual measurements

16/32/64 squared periodic grids, 70/138/276 cut links of an off-center circle. 63 local action timings (7 repeats after warmup). Max cut-link relative error AD/analytic 1.204e-16, FD 8.913e-10; checked rewritten links separately, not masked by unchanged bulk. Tests compare original-map FD and reverse dot identity, q=.5 one-sided disagreement, clip and fallback, mask rejection, non-AD route. Local median ms analytic/FD/AD: 16 .532/.854/3.286; 32 .471/1.388/3.139; 64 1.031/2.638/3.708.

45 complete 12-step circle paths, 3 sizes x 3 methods x 5 repeats; all pass derivative/value gates (1e-6/1e-12). Max final AD sensitivity relative error 4.928e-15, FD 5.099e-8. Original subset forward replay across 12 steps matches packed values exactly at all sizes; independent FD of original replay agrees to <=5.099e-8. All methods have same fluid mass drift on each size: 2.57058e-4/6.75961e-5/1.85797e-6. These are observed numerical defects, not exact mass conservation or a continuum convergence study. Geometry changes across sizes. No drag validation claim.

|Grid|Analytic ms|FD ms|AD ms|
|---|---:|---:|---:|
|16x16|18.116539|18.822677|85.398923|
|32x32|23.763769|26.462250|94.638977|
|64x64|45.756726|49.075121|130.288368|

AD overhead at 64x64 2.85x analytic, no net time benefit. Separate plane Couette exact velocity/wall-speed derivative anchor (8 fluid rows, 3 columns, 400 steps, tau=.8, wall speed .02): at delta=.3 relative velocity/derivative errors 6.70707e-6 each; delta=.7 2.81121e-5 each. Initialized with exact linear profile, verifies preservation/derivative of that state, not startup convergence from rest.

## Noncut denominator audit and memory

For constant SDF strips the original forward subset divides over every cell, including 0/0 on uncut links, before masking. Reverse gradient of summed output has 36/36 nonfinite SDF cells in local reconstructed subset; packed map zero nonfinite. Actual production file contains the same uncut division; run diagnostics on full checkout before claiming original package defect independently reproduced. This PR adds a safe opt-in alternative, does not silently modify old production operator. At q=.5 tests show different one-sided derivatives and FD rejection. Branch-specific derivative only; no claim of smoothness at switches.

Six independent RSS probes for one full output directional action. At 256x256 analytic/FD/AD peak KiB 297052/342944/358568, increments 0/46076/0. Output 4718592 bytes. Zero high-water increment reflects prior allocation/reuse, not zero storage. AD still largest absolute process peak. One probe per config, not trajectory/GPU memory.

## Remaining gates

Full repository CI, independent full source replay, accurate general moving boundary/topology-change sensitivities, force objectives and experimental curved-wall validation, mass conservation correction, GPU/SDAA, scalable kernel optimization. No claim of general engineering accuracy or final paper qualification.

# TensorLBM 3-D RTI GPU mission — dispatch runbook

Branch `research/rti3d-yin2026-pilot-20261220`, PR #3623. Use the exact commit
supplied by the research lead, record `git rev-parse HEAD`, and pin CUDA/PyTorch.
No CPU fallback, no mock data, no scientific pass solely from runnable code.
Run from repository root. Ensure CUDA torch, NumPy, pytest installed; install
TensorLBM per repository instructions (or export PYTHONPATH=src).

## G0 — CUDA preflight (required)

```bash
export PYTHONPATH=src
B=benchmarks/pending/rti3d_yin2026
python -m pytest -q tests/test_rti3d_dsm.py tests/test_rti3d_cac.py
nvidia-smi
python "$B/gpu_preflight.py" --device cuda:0 --dtype fp64 --out /scratch/rti/g0-fp64
# Only if fp64 passed; FP32 is optional, compared against CPU FP64 here:
python "$B/gpu_preflight.py" --device cuda:0 --dtype fp32 --out /scratch/rti/g0-fp32
```

Nine deterministic runs: flat, stable, Re100, zero-g Re500, Re5000 TRT+DSM,
MRT blend .05, three static drops. Receipt verifies same step, sampled health,
CPU-vs-GPU Mach and final amplitude, mixing width, surface tension when present.
If optional experimental MRT fails, report it, do not switch silently; TRT-only
screening may proceed only with explicit approval. Restart from a checkpoint
with identical model, configuration, precision and Torch version.
CPU and CUDA random number sequences are not assumed identical.

## G1 — scale ladder, matched time window (CAC comparator only)

After G0, run NL=16,25,50 sequentially at At=.5 Re=5000, TRT+DSM, FP64.
Each runs t*=1.5 (75 NL steps). The following is an executable shell loop.
Use unique paths and absolute output directory appropriate for your GPU node.

```bash
set -e
B=benchmarks/pending/rti3d_yin2026
for NL in 16 25 50; do
  python "$B/run_cac.py" --device cuda:0 --dtype fp64 --nl "$NL" \
    --atwood .5 --re 5000 --case linear --collision trt --dsm \
    --tile-z 8 --steps "$((75*NL))" --every "$NL" \
    --field-every "$((15*NL))" --volume-stride 2 \
    --checkpoint-every "$((25*NL))" --out "/scratch/rti/g1-nl$NL"
done
```

At NL=50 compare FP32 and FP64 at exactly the same settings before any FP32
production. Pre-register <=1% difference on final and complete common-time
histories of front displacements, mixing width, amplitude and kinetic energy
(use stated nonzero norm/floor); investigate nonconvergence, not just stability.
FP32 screening tolerance does not reduce the paper accuracy threshold.

## G2 — paper-resolution comparator, gated by G1 + resource review

Grid shape (z,y,x)=(7NL,2NL,2NL), 28NL^3 cells. For NL=50/100/150/200:
3.5/28/94.5/224 million cells. With tile_z=8 the conservative estimate at NL150
is ~81 GiB FP64 or ~40.4 GiB FP32 (includes working-set allowance, excludes host
checkpoint storage). The runner refuses estimates above 80% of free VRAM.
An 80 GiB single GPU is **not** sufficient for this FP64 plan. Multiple GPUs
cannot be pooled automatically; domain partition/MPI/NCCL is not implemented.
This is a Torch baseline, not a tuned CUDA kernel; measure MLUPS, allocated
and reserved peak, then estimate node hours.

Proceed 50→100→150→200 one stage at a time only after matched-time comparisons,
actual memory profiling and successful precision checks. In addition run
random perturbation at At=.1 (fixed seed, no assumption of exact paper initial
field) and paired DSM-on/off, then the Re sweep 100/500/1000/5000 at At=.5,
At sweep .1/.3/.5/.7 at Re1000. Do not launch 200000 steps until stability and
run budget are supported. Example short NL150 window, FP32 only if validated:

```bash
python "$B/run_cac.py" --device cuda:0 --dtype fp32 --nl 150 \
  --case random --atwood .1 --re 1000 --collision trt --dsm --seed 20261220 \
  --tile-z 8 --steps 11250 --every 150 --field-every 750 --volume-stride 4 \
  --checkpoint-every 2250 --out /scratch/rti/g2-nl150-at01
# Resume example: repeat EXACT options and append
# --resume /scratch/rti/g2-nl150-at01/state.pt
```

Output config.json, history.csv, result.json, sampled slice_*.npz (phi, rho,
ux, uy, uz, pressure; central y plane), profile (phi, rho, p, mean speed vs z),
optional volume_*.npz phase (stride=1 exact full grid; stride>1 subsampled
cell centers, not interpolation), state.pt (single most recent checkpoint).
Use data storage for large NPZ/checkpoints, not Git; return their SHA256,
units in lattice and derived nondimensional variables, frame indices, and
artifact URIs. Record GPU model, CPU/GPU timings, peak allocation/reservation,
MLUPS incl diagnostics/IO, exact seed, dtype, command and commit.
Never reinterpret a sampling failure as a pass; use tighter diagnostic cadence
if approaching gate limits. Current gate Ma<=.1, positive density,
phase [-.01,1.01], mass relative error <=1e-9 FP64 or <=1e-4 FP32.

## G3 — scientific promotion (not yet authorized)

Original SC-MRT-DSM route remains specifically blocked: lock pseudopotential,
coupling/coexistence state, chemical potential/pressure, initial phase purity,
viscosity/moment rates, boundary and DSM coefficient/filter and reference curves
from paper/supplement/source. Do not tune to desired pictures; establish
gravity-off equilibrium then static drop/test surface tension, hydrostatic
rest, linear RTI growth and reference digitization, then reproduce same
initial conditions, time definitions and Reynolds/Atwood numbers. Compare
spike/bubble heights, mixing width, velocity/PIV profiles, kinetic energy
and DSM on/off, including error bars and grid convergence. CAC may be published
as a distinct independent comparator with documented configuration;
only SC with locked equations may be called the strict replication.
No verified promotion unless external benchmark criteria and repository
<=3% + convergence gates (or an explicitly preregistered owner-approved
scientific criterion) are satisfied. Return failed runs too; CI in a repo
does not substitute for scientific validation.

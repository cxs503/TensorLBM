# RTI3D GPU ladder: execution evidence

Execution of `GPU_MISSION.md` at commit `7b3d8631c5f1814f288dcb0e7987308c9ab0836a` on a single consumer GPU. Code and run configuration are the mission's (`run_cac.py`, `gpu_preflight.py`, deterministic CPU receipts under `evidence/p1/`); only the post-processing scripts in `scripts/` were added.

All numbers below are read from the archived files by `scripts/readme_gen.py`. `scientific_verified` is `false` in every run receipt: these are numerical experiments with the mission's acceptance gates, not a verified physical result (gate G3 is not authorised).

## 1. Scope: what was executed and what was refused

| Gate | Mission item | Status |
|---|---|---|
| G0 | `pytest tests/test_rti3d_dsm.py tests/test_rti3d_cac.py` | done: 12 passed |
| G0 | FP64 CUDA preflight (9 deterministic cases, NL=8) | done: preflight_pass=True, scientific_verified=False |
| G0 | FP32 CUDA preflight (optional) | done: preflight_pass=False, scientific_verified=False — stopped at the first failing case: 6 of 9 cases run, 5 pass, `mrt5000_b.05` fails the health gate (failures ['lowMach@510'], max Ma 0.1114 at step 510); the 3 cases after it were run separately: 3 pass |
| G1 | g1-nl16 (FP64, TRT+DSM, t*=1.5) | done: health=True, 1200 steps (t*=1.50) |
| G1 | g1-nl25 (FP64, TRT+DSM, t*=1.5) | done: health=True, 1875 steps (t*=1.50) |
| G1 | g1-nl50 (FP64, TRT+DSM, t*=1.5) | done: health=True, 3750 steps (t*=1.50) |
| G1 | NL=50 FP32 vs FP64 comparison (pre-registered <=1%) | done, see section 4 |
| G2 | Resource review + fail-closed guard records | done: 5 refusals, see section 5 |
| G2 | NL=100 FP32 ladder stage (precision caveat) | **stopped by the runner** at step 4600/7500 (t*=0.92): health=False, failures ['mass@4600'] |
| G2 | NL=50 variants (DSM pair, Re sweep, At sweep) | done: 8/8 runs |
| G2 | NL=100 FP64, NL=150 FP32/FP64, NL=200 FP32/FP64 | **refused** by the runner (memory) |
| G2 | random perturbation NL=150 (seed 20261220), Re/At sweeps at NL=150 | **not run** (NL=150 does not fit) |
| G3 | scientific promotion | not authorised, not attempted |

## 2. Environment (from `environment.json`)

| item | value |
|---|---|
| commit | `7b3d8631c5f1814f288dcb0e7987308c9ab0836a` |
| GPU | NVIDIA GeForce RTX 3090 (capability [8, 6], 23.561 GiB) |
| PyTorch / CUDA runtime / cuDNN | 2.11.0+cu130 / 13.0 / 91900 |
| Python / Triton / NumPy / SciPy | 3.12.3 / 3.6.0 / 2.5.5 / 1.18.1 |
| CPU / RAM | Intel(R) Xeon(R) Silver 4214R CPU @ 2.40GHz, 24 logical CPUs; MemTotal:       32473468 kB |
| OS / kernel | not recorded / 6.8.0-147-generic |
| TF32 allowed for matmul | False |
| `nvidia-smi` | rc=18; `Failed to initialize NVML: Driver/library version mismatch NVML library version: 595.112` — the NVML library and the loaded kernel driver disagree on this host, so `nvidia-smi` fails while CUDA runs; GPU memory readings are therefore taken from PyTorch (`gpu_peak_allocated` / `gpu_peak_reserved`) and the device free memory reported by the runner's planner. No driver reload or reboot was attempted.

## 3. G0: CUDA preflight

### 3.1 FP64: `preflight_pass=True`, `scientific_verified=False`

| case | steps | wall s | MLUPS | max Ma | mode amplitude | mixing width h/w | sigma rel. error | issues |
|---|---|---|---|---|---|---|---|---|
| flat | 300 | 4.12 | 1.044 | 8.875e-07 | 0.000000 | 0.250103 | None | [] |
| stable | 300 | 4.07 | 1.056 | 2.687e-06 | 0.000000 | 0.250103 | None | [] |
| linear100 | 600 | 7.90 | 1.089 | 6.881e-03 | 0.780056 | 0.282175 | None | [] |
| linear500g0 | 600 | 7.94 | 1.083 | 3.006e-04 | 0.176330 | 0.251943 | None | [] |
| linear5000dsm | 600 | 18.36 | 0.469 | 1.161e-02 | 0.990658 | 0.299903 | None | [] |
| mrt5000_b.05 | 600 | 19.09 | 0.451 | 1.161e-02 | 0.990415 | 0.299875 | None | [] |
| drop6 | 300 | 2.37 | 1.748 | 7.146e-05 | nan | nan | +0.0201273 | [] |
| drop8 | 300 | 2.64 | 2.497 | 7.537e-05 | nan | nan | -0.0062183 | [] |
| drop10 | 300 | 2.59 | 3.800 | 7.964e-05 | nan | nan | -0.0038368 | [] |
| total | | 69.1 | | | | | | |

### 3.2 FP32 (optional): `preflight_pass=False`, `scientific_verified=False`

| case | steps | wall s | MLUPS | max Ma | mode amplitude | mixing width h/w | sigma rel. error | issues |
|---|---|---|---|---|---|---|---|---|
| flat | 300 | 4.09 | 1.051 | 8.801e-07 | -0.000000 | 0.250071 | None | [] |
| stable | 300 | 4.00 | 1.076 | 2.640e-06 | -0.000001 | 0.250074 | None | [] |
| linear100 | 600 | 8.08 | 1.065 | 6.880e-03 | 0.779949 | 0.282119 | None | [] |
| linear500g0 | 600 | 8.09 | 1.064 | 3.006e-04 | 0.176279 | 0.251894 | None | [] |
| linear5000dsm | 600 | 18.08 | 0.476 | 1.161e-02 | 0.990546 | 0.299845 | None | [] |
| mrt5000_b.05 | 510 | 17.25 | 0.424 | 1.114e-01 | 0.735182 | 0.278318 | None | ['runner failed or health gate', 'exit 2'] |
| total | | 59.6 | | | | | | |

`gpu_preflight.py` stops at the first case that reports issues, so this receipt covers 6 of the 9 cases in the preflight order (flat, stable, linear100, linear500g0, linear5000dsm, mrt5000_b.05, drop6, drop8, drop10). The receipt is kept as produced; nothing was re-run to hide the failure.

### 3.2b Supplementary FP32 receipts for the three droplet cases (`g0-fp32-droplets/`)

Because the FP32 preflight stopped before them, `drop6`, `drop8` and `drop10` were run afterwards with `scripts/fp32_droplets.py`, which calls the unmodified pinned `gpu_preflight.py` on that subset only (same command construction, same CPU reference receipts, same tolerances). This completes the FP32 record; it is not the G0 preflight. `preflight_pass=True`.

A first launch of this wrapper stopped before any simulation step: the wrapper had not exported `PYTHONPATH=src` as the mission command requires, so `run_cac.py` failed on import (cases reached: ['drop6']; issues ['runner failed or health gate', 'exit 1']). That attempt is kept in `g0-fp32-droplets-attempt1/` and `logs/rti_g0_fp32_droplets_attempt1.log`; it is a launch error, not a numerical result, and the corrected launcher is the one in `scripts/`.

| case | steps | wall s | MLUPS | max Ma | final sigma rel. error | issues |
|---|---|---|---|---|---|---|
| drop6 | 300 | 2.22 | 1.870 | 7.148e-05 | +0.0201447 | [] |
| drop8 | 300 | 2.61 | 2.526 | 7.522e-05 | -0.0062043 | [] |
| drop10 | 300 | 2.67 | 3.678 | 8.017e-05 | -0.0038015 | [] |

The optional experimental MRT case (`mrt5000_b.05`) passed the FP64 preflight (issues: empty); production runs stay with TRT+DSM as the mission prescribes; no silent switch was made.

**Negative result (FP32).** The same case run in FP32 was stopped by the runner at step 510 of 600 with failures ['lowMach@510'] (max Ma 0.1114 > 0.1, phase-mass error 1.178e-05, health_pass=False). Mach number at the last samples (step: max Ma): 360: 0.0045; 390: 0.0059; 420: 0.0102; 450: 0.0216; 480: 0.0511; 510: 0.1114. The experimental MRT blend is therefore not usable in FP32 at this setting; this is reported, not switched, and no production run of this ladder uses MRT.

### 3.3 GPU receipts versus the deterministic CPU receipts (`evidence/p1/`)

Full output of `scripts/g0_cpu_compare.py` in `g0/gpu_vs_cpu_receipts.txt`; verbatim:

```
== g0-fp64: dtype fp64 preflight_pass True scientific_verified False
flat           steps 300/300 health True; max|dMa| 1.183e-16 (tol 1e-06, |d|/tol 1.18e-10); mode_amplitude 2.6645352591e-15 vs 1.66533453694e-15 (|d|/tol 9.99e-10); mixing_width_over_w 0.250103291179 vs 0.250103291179 (|d|/tol 2.3
               worst |d|/tol 2.353e-09; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic +1.453e-24, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
stable         steps 300/300 health True; max|dMa| 0.000e+00 (tol 1e-06, |d|/tol 0.00e+00); mode_amplitude 1.7763568394e-15 vs 2.77555756156e-15 (|d|/tol 9.99e-10); mixing_width_over_w 0.250103195161 vs 0.250103195161 (|d|/tol 1.6
               worst |d|/tol 1.687e-09; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -1.324e-24, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear100      steps 600/600 health True; max|dMa| 5.079e-13 (tol 1e-06, |d|/tol 5.08e-07); mode_amplitude 0.780056063789 vs 0.780056094704 (|d|/tol 3.96e-03); mixing_width_over_w 0.282175362803 vs 0.282175362792 (|d|/tol 4.10e-06
               worst |d|/tol 3.963e-03; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -2.232e-18, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear500g0    steps 600/600 health True; max|dMa| 1.805e-17 (tol 1e-06, |d|/tol 1.81e-11); mode_amplitude 0.176330125174 vs 0.176330125174 (|d|/tol 3.78e-10); mixing_width_over_w 0.251943326743 vs 0.251943326743 (|d|/tol 8.81e-11
               worst |d|/tol 3.778e-10; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic +4.291e-24, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear5000dsm  steps 600/600 health True; max|dMa| 5.684e-12 (tol 1e-06, |d|/tol 5.68e-06); mode_amplitude 0.99065787932 vs 0.990657842303 (|d|/tol 3.74e-03); mixing_width_over_w 0.299903140209 vs 0.299903140226 (|d|/tol 5.66e-06)
               worst |d|/tol 3.737e-03; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -6.612e-17, c_dsm -5.107e-11, nu_t_max -9.053e-14; issues []
mrt5000_b.05   steps 600/600 health True; max|dMa| 6.307e-10 (tol 1e-06, |d|/tol 6.31e-04); mode_amplitude 0.990414841387 vs 0.990414850906 (|d|/tol 9.61e-04); mixing_width_over_w 0.299875421529 vs 0.299875421601 (|d|/tol 2.39e-05
               worst |d|/tol 9.611e-04; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic +1.841e-15, c_dsm +8.751e-11, nu_t_max -1.245e-11; issues []
drop6          steps 300/300 health True; max|dMa| 6.206e-08 (tol 1e-06, |d|/tol 6.21e-02); sigma_relative_error 0.0201273009314 vs 0.0201272871742 (|d|/tol 1.38e-02)
               worst |d|/tol 6.206e-02; GPU-CPU final deltas: kinetic +1.707e-14, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp +4.586e-12, sigma_recovered +1.376e-11; issues []
drop8          steps 300/300 health True; max|dMa| 1.414e-07 (tol 1e-06, |d|/tol 1.41e-01); sigma_relative_error -0.00621826474723 vs -0.0062181495695 (|d|/tol 1.15e-01)
               worst |d|/tol 1.414e-01; GPU-CPU final deltas: kinetic +2.032e-13, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp -2.879e-11, sigma_recovered -1.152e-10; issues []
drop10         steps 300/300 health True; max|dMa| 4.633e-07 (tol 1e-06, |d|/tol 4.63e-01); sigma_relative_error -0.00383682709536 vs -0.00383678946785 (|d|/tol 3.76e-02)
               worst |d|/tol 4.633e-01; GPU-CPU final deltas: kinetic +5.133e-14, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp -7.526e-12, sigma_recovered -3.763e-11; issues []
== g0-fp32: dtype fp32 preflight_pass False scientific_verified False
flat           steps 300/300 health True; max|dMa| 7.341e-09 (tol 2e-04, |d|/tol 3.67e-05); mode_amplitude -4.76837158203e-07 vs 1.66533453694e-15 (|d|/tol 4.77e-04); mixing_width_over_w 0.250070780516 vs 0.250103291179 (|d|/tol 1
               worst |d|/tol 1.300e-02; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic +1.221e-16, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
stable         steps 300/300 health True; max|dMa| 4.653e-08 (tol 2e-04, |d|/tol 2.33e-04); mode_amplitude -9.53674316406e-07 vs 2.77555756156e-15 (|d|/tol 9.54e-04); mixing_width_over_w 0.250073969364 vs 0.250103195161 (|d|/tol 1
               worst |d|/tol 1.169e-02; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic +4.675e-16, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear100      steps 600/600 health True; max|dMa| 4.308e-07 (tol 2e-04, |d|/tol 2.15e-03); mode_amplitude 0.779949188232 vs 0.780056094704 (|d|/tol 1.37e-02); mixing_width_over_w 0.282118886709 vs 0.282175362792 (|d|/tol 2.00e-02
               worst |d|/tol 2.001e-02; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -2.674e-11, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear500g0    steps 600/600 health True; max|dMa| 3.086e-08 (tol 2e-04, |d|/tol 1.54e-04); mode_amplitude 0.176279067993 vs 0.176330125174 (|d|/tol 2.90e-02); mixing_width_over_w 0.251894026995 vs 0.251943326743 (|d|/tol 1.96e-02
               worst |d|/tol 2.896e-02; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -4.261e-14, c_dsm +0.000e+00, nu_t_max +0.000e+00; issues []
linear5000dsm  steps 600/600 health True; max|dMa| 5.025e-07 (tol 2e-04, |d|/tol 2.51e-03); mode_amplitude 0.990545749664 vs 0.990657842303 (|d|/tol 1.13e-02); mixing_width_over_w 0.299844712019 vs 0.299903140226 (|d|/tol 1.95e-02
               worst |d|/tol 1.948e-02; GPU-CPU final deltas: spike_z_over_w +0.000e+00, bubble_z_over_w +0.000e+00, kinetic -4.981e-11, c_dsm -8.491e-07, nu_t_max -1.756e-09; issues []
mrt5000_b.05   steps 510/600 health False; max|dMa| 9.979e-02 (tol 2e-04, |d|/tol 4.99e+02); mode_amplitude 0.735181808472 vs 0.990414850906 (|d|/tol 2.58e+01); mixing_width_over_w 0.278318047523 vs 0.299875421601 (|d|/tol 7.19e+0
               worst |d|/tol 4.989e+02; GPU-CPU final deltas: spike_z_over_w +6.250e-02, bubble_z_over_w -6.250e-02, kinetic +2.971e-05, c_dsm +4.258e-01, nu_t_max +1.400e-02; issues ['runner failed or health gate', 'exit 2']
== g0-fp32-droplets: dtype fp32 preflight_pass True scientific_verified False
drop6          steps 300/300 health True; max|dMa| 8.110e-08 (tol 2e-04, |d|/tol 4.05e-04); sigma_relative_error 0.0201446712017 vs 0.0201272871742 (|d|/tol 1.74e-02)
               worst |d|/tol 1.738e-02; GPU-CPU final deltas: kinetic -3.275e-14, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp +5.795e-09, sigma_recovered +1.738e-08; issues []
drop8          steps 300/300 health True; max|dMa| 5.863e-09 (tol 2e-04, |d|/tol 2.93e-05); sigma_relative_error -0.00620430707932 vs -0.0062181495695 (|d|/tol 1.38e-02)
               worst |d|/tol 1.384e-02; GPU-CPU final deltas: kinetic +2.211e-14, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp +3.461e-09, sigma_recovered +1.384e-08; issues []
drop10         steps 300/300 health True; max|dMa| 6.354e-08 (tol 2e-04, |d|/tol 3.18e-04); sigma_relative_error -0.00380149483681 vs -0.00383678946785 (|d|/tol 3.53e-02)
               worst |d|/tol 3.529e-02; GPU-CPU final deltas: kinetic +1.019e-13, c_dsm +0.000e+00, nu_t_max +0.000e+00, dp +7.059e-09, sigma_recovered +3.529e-08; issues []
```

## 4. G1: scale ladder NL=16 / 25 / 50 (FP64) and the FP32 gate

Settings: At=0.5, Re=5000, linear perturbation, TRT + DSM, t*=1.5 (75*NL steps), `--tile-z 8`, history every NL steps, slices every 15*NL steps, volumes every 15*NL steps with stride 2.

### 4.1 Run record and acceptance gates

| run | NL | cells (nz,ny,nx) | dtype | steps | wall s | ms/step | MLUPS | est GiB | peak alloc GiB | peak resv GiB | health | failures | max Ma | mass rel err | phi min / max | rho min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1-nl16 | 16 | 114,688 (112, 32, 32) | fp64 | 1200 | 69.4 | 57.81 | 1.984 | 0.115 | 0.083 | 0.105 | True | [] | 2.04e-02 | 1.02e-13 | -4.5e-08 / 1.000107 | 0.33333 |
| g1-nl25 | 25 | 437,500 (175, 50, 50) | fp64 | 1875 | 166.9 | 89.04 | 4.914 | 0.413 | 0.277 | 0.311 | True | [] | 2.49e-02 | 1.58e-13 | -2.0e-07 / 1.000142 | 0.33333 |
| g1-nl50 | 50 | 3,500,000 (350, 100, 100) | fp64 | 3750 | 983.6 | 262.29 | 13.344 | 3.111 | 2.039 | 2.215 | True | [] | 2.94e-02 | 3.17e-13 | -5.8e-07 / 1.000169 | 0.33333 |
| g1-nl50-fp32 | 50 | 3,500,000 (350, 100, 100) | fp32 | 3750 | 655.6 | 174.82 | 20.021 | 1.556 | 1.028 | 1.129 | True | [] | 2.94e-02 | 8.40e-05 | -5.8e-07 / 1.000264 | 0.33333 |
| g2-nl100-fp32 | 100 | 28,000,000 (700, 200, 200) | fp32 | 4600 | 4655.2 | 1011.99 | 27.668 | 12.064 | 7.929 | 8.703 | False | ['mass@4600'] | 9.95e-03 | 1.01e-04 | -1.6e-09 / 1.000167 | 0.33333 |

Gates (mission): Ma <= 0.1, positive density, phase in [-0.01, 1.01], mass relative error <= 1e-9 (FP64) / <= 1e-4 (FP32). `health_pass` is false for g2-nl100-fp32 (the runner stopped this run at the failing gate; see section 5.2). Max mass relative error at NL=50: 3.2e-13 (FP64) vs 8.4e-05 (FP32).

| run | dtype | first sample: step, mass rel err | last sample: step, mass rel err | growth per step | steps until the dtype's gate (1e-9 / 1e-4) |
|---|---|---|---|---|---|
| g1-nl16 | fp64 | 16, 8.88e-16 | 1200, 1.02e-13 | 8.54e-17 | 11,706,393 |
| g1-nl25 | fp64 | 25, 1.11e-15 | 1875, 1.58e-13 | 8.50e-17 | 11,759,576 |
| g1-nl50 | fp64 | 50, 1.78e-15 | 3750, 3.17e-13 | 8.52e-17 | 11,738,865 |
| g1-nl50-fp32 | fp32 | 50, 2.18e-07 | 3750, 8.40e-05 | 2.26e-08 | 4,415 |
| g2-nl100-fp32 | fp32 | 100, 4.51e-07 | 4600, 1.01e-04 | 2.23e-08 | 4,484 |

The phase-mass relative error grows linearly with the step count in every run, at a rate that depends on the dtype but not on the grid size: g1-nl16 8.54e-17, g1-nl25 8.50e-17, g1-nl50 8.52e-17, g1-nl50-fp32 2.26e-08, g2-nl100-fp32 2.23e-08 per step. Per cell this is 0.10 machine epsilon (FP32) and 0.19 machine epsilon (FP64) per step, i.e. round-off accumulation of the phase populations (stored as 19 populations per cell in the run dtype), not a grid-dependent transport error; the mechanism was not investigated further. In FP32 the mission's gate (1e-4) therefore caps any run at about 4,415 steps whatever the NL, whereas the ladder needs 75*NL steps for t*=1.5 (NL=60 already needs 4500); in FP64 the same gate (1e-9) allows more than 1e7 steps.

### 4.2 Pre-registered FP32-vs-FP64 gate at NL=50 (identical settings, tolerance 1%)

| quantity | worst relative difference over common times | at step | final relative difference |
|---|---|---|---|
| spike front z/w | 0.000e+00 | 0 | 0.000e+00 |
| bubble front z/w | 0.000e+00 | 0 | 0.000e+00 |
| mixing width h/w | 2.848e-03 | 1900 | 1.753e-03 |
| mode amplitude | 5.467e-05 | 3750 | 5.467e-05 |
| mean kinetic energy | 1.087e-04 | 3750 | 1.087e-04 |

Gate result: **PASS** (all listed quantities within 1% at every common sample time and at the final state). FP32 was therefore allowed for the NL=100 stage; the gate was verified at NL=50 only and is extrapolated, not re-verified, at NL=100 (no FP64 reference exists there, see section 5). The NL=100 FP32 stage did not reach t*=1.5: the runner stopped it at step 4600 when the FP32 mass gate was exceeded (section 5.2), so this gate was never applied there.

### 4.3 Final diagnostics

| run | t* | spike front z/w | bubble front z/w | mixing width h/w | mode amplitude | mean kinetic energy | c_DSM | nu_t,max | growth t* 0.5-1.0 | growth t* 1.0-1.5 | inviscid sqrt(2 pi At) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g1-nl16 | 1.50 | 1.5781 | 1.8906 | 0.2554 | 2.9381 | 1.013e-06 | 2.209e-02 | 4.393e-05 | 1.3823 | 1.5386 | 1.7725 |
| g1-nl25 | 1.50 | 1.5500 | 1.9300 | 0.2566 | 5.1476 | 1.326e-06 | 3.230e-02 | 6.423e-05 | 1.4780 | 1.6081 | 1.7725 |
| g1-nl50 | 1.50 | 1.5150 | 1.9350 | 0.2643 | 11.1804 | 1.626e-06 | 3.364e-02 | 7.225e-05 | 1.5513 | 1.6507 | 1.7725 |
| g1-nl50-fp32 | 1.50 | 1.5150 | 1.9350 | 0.2638 | 11.1798 | 1.626e-06 | 3.365e-02 | 7.225e-05 | 1.5512 | 1.6507 | 1.7725 |
| g2-nl100-fp32 | 0.92 | 1.6625 | 1.8325 | 0.1018 | 8.7541 | 2.147e-07 | 3.342e-02 | 2.144e-05 | n/a | n/a | 1.7725 |

Growth rates are two-point logarithmic slopes of the mode amplitude per unit t*. Over t* 0.5-1.0 the FP64 ladder gives 1.382 (NL=16) -> 1.478 (NL=25) -> 1.551 (NL=50) against the inviscid estimate sqrt(2 pi At) = 1.772: the rate increases monotonically with NL and stays below the inviscid estimate at NL=50.

### 4.4 Pairwise differences at the last common sample time (coarser run relative to the finer run)

| pair | t* | spike front | bubble front | mixing width | mode amplitude | kinetic energy |
|---|---|---|---|---|---|---|
| g1-nl16 vs g1-nl25 | 1.50 | 1.8% | 2.0% | 0.5% | 42.9% | 23.6% |
| g1-nl25 vs g1-nl50 | 1.50 | 2.3% | 0.3% | 2.9% | 54.0% | 18.5% |
| g1-nl50 vs g2-nl100-fp32 (finer run FP32, stopped at t*=0.92) | 0.92 | 0.2% | 0.4% | 4.7% | 51.1% | 6.4% |

Successive-refinement differences at t*=1.5, NL 16->25 then 25->50: spike front 1.8% -> 2.3% (not decreasing); bubble front 2.0% -> 0.3% (decreasing); mixing width 0.5% -> 2.9% (not decreasing). The mode amplitude is not normalised identically across NL and is not a convergence measure here. Grid convergence of the nonlinear stage is **not demonstrated** by this ladder; the FP32 NL=100 row is shown for context only.

`analysis/analysis_ladder.txt` (per-sample diagnostics, memory, gate check) and `analysis/convergence.txt` (pairwise differences between neighbouring NL) are included verbatim.

## 5. G2: resource review, guard refusals and the NL=100 stage

### 5.1 Fail-closed memory guard (runner refuses estimates above 80% of free VRAM)

| run | NL | dtype | cells | planner estimate GiB | device free GiB | outcome |
|---|---|---|---|---|---|---|
| g2-nl100-fp64 | 100 | fp64 | 28,000,000 | 24.13 | 23.29 | RuntimeError before the first step; no result |
| g2-nl150-fp32 | 150 | fp32 | 94,500,000 | 40.29 | 23.29 | RuntimeError before the first step; no result |
| g2-nl150-fp64 | 150 | fp64 | 94,500,000 | 80.57 | 23.29 | RuntimeError before the first step; no result |
| g2-nl200-fp32 | 200 | fp32 | 224,000,000 | 94.99 | 23.29 | RuntimeError before the first step; no result |
| g2-nl200-fp64 | 200 | fp64 | 224,000,000 | 189.97 | 23.29 | RuntimeError before the first step; no result |

The planner estimate scales with the cell count times the dtype size; it is calibrated on the measured peaks of the executed runs (measured peak / estimate 0.66-0.72). With 23.29 GiB free the largest admissible plan of this mission is NL=100 in FP32; NL=100 FP64 and everything at NL>=150 require a GPU with roughly 4x the memory (an 80 GiB device is still insufficient for NL=150 FP64 / NL=200 FP64). The mission's multi-GPU option is not implemented in the runner; no CPU fallback or reduced gate was used.

### 5.2 NL=100 FP32 (28,000,000 cells, 7500 steps requested)

Health False (failures ['mass@4600']), 4600 steps executed, wall 4655 s (1012 ms/step, 27.67 MLUPS including diagnostics and I/O), peak allocated 7.929 GiB, peak reserved 8.703 GiB, max Ma 9.946e-03, max mass relative error 1.01e-04 (FP32 gate 1e-4).

**Negative result.** The runner stopped this stage before the requested end: the FP32 mass gate (relative phase-mass error <= 1e-4) was exceeded from t*=0.92 on (worst 1.01e-04), and the runner aborts the run at the first failing sample instead of continuing (per-step drift law: section 4.1). The partial history up to t*=0.92 and the field files written before the stop (section 9) are kept; no diagnostics at t*=1.5 exist for NL=100, so the NL=100 point is absent from the t*=1.5 comparisons. The gate was not relaxed and the run was not re-run in a different precision (FP64 at NL=100 does not fit, section 5.1).
Up to the last common sample with NL=50 (t*=0.92) the run can still be compared with NL=50 (section 4.4 and `analysis/convergence.txt`); this comparison is FP32 against FP64 and inherits both caveats.

### 5.3 NL=50 variants (FP64)

| run | perturbation | At | Re | DSM | steps | wall s | MLUPS | health | max Ma | mass rel err | spike z/w | bubble z/w | h/w | amplitude | kinetic | c_DSM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1-nl50 | mode | 0.5 | 5000 | on | 3750 | 984 | 13.344 | True | 2.94e-02 | 3.2e-13 | 1.5150 | 1.9350 | 0.2643 | 11.1804 | 1.626e-06 | 3.364e-02 |
| g2-nl50-random-at01-re1000-dsm | random | 0.1 | 1000 | on | 3750 | 979 | 13.404 | True | 2.11e-05 | 3.2e-13 | 1.7550 | 1.7450 | 0.0400 | 0.0000 | 6.750e-15 | 3.048e-02 |
| g2-nl50-random-at01-re1000-nodsm | random | 0.1 | 1000 | off | 3750 | 546 | 24.049 | True | 2.11e-05 | 3.2e-13 | 1.7550 | 1.7450 | 0.0400 | 0.0000 | 6.750e-15 | 0.000e+00 |
| g2-nl50-at05-re100 | mode | 0.5 | 100 | on | 3750 | 977 | 13.430 | True | 1.29e-02 | 3.1e-13 | 1.6050 | 1.8850 | 0.1760 | 7.4159 | 4.434e-07 | 3.534e-02 |
| g2-nl50-at05-re500 | mode | 0.5 | 500 | on | 3750 | 978 | 13.415 | True | 2.28e-02 | 3.2e-13 | 1.5450 | 1.9250 | 0.2387 | 10.1215 | 1.176e-06 | 4.498e-02 |
| g2-nl50-at05-re1000 | mode | 0.5 | 1000 | on | 3750 | 977 | 13.429 | True | 2.55e-02 | 3.2e-13 | 1.5350 | 1.9350 | 0.2516 | 10.6611 | 1.387e-06 | 4.374e-02 |
| g2-nl50-at01-re1000 | mode | 0.1 | 1000 | on | 3750 | 977 | 13.430 | True | 1.55e-03 | 3.2e-13 | 1.7050 | 1.7950 | 0.0681 | 2.3893 | 8.807e-09 | 4.145e-03 |
| g2-nl50-at03-re1000 | mode | 0.3 | 1000 | on | 3750 | 977 | 13.431 | True | 9.38e-03 | 3.2e-13 | 1.6450 | 1.8550 | 0.1368 | 5.6664 | 2.308e-07 | 2.251e-02 |
| g2-nl50-at07-re1000 | mode | 0.7 | 1000 | on | 3750 | 977 | 13.429 | True | 5.10e-02 | 3.2e-13 | 1.3950 | 2.0050 | 0.3885 | 16.2026 | 4.627e-06 | 4.667e-02 |

Paired comparisons are in `analysis/analysis_dsm_pair.txt`, `analysis_re_sweep.txt`, `analysis_at_sweep.txt`; figures in `figures/`.

## 6. Figures

- `figures/cost_scaling.png`
- `figures/fp32_vs_fp64.png`
- `figures/group_at_sweep_re1000.png`
- `figures/group_at_sweep_re1000_fields.png`
- `figures/group_dsm_on_off.png`
- `figures/group_dsm_on_off_fields.png`
- `figures/group_re_sweep_at05.png`
- `figures/group_re_sweep_at05_fields.png`
- `figures/ladder_3d.png`
- `figures/ladder_fields.png`
- `figures/ladder_hist.png`
- `figures/ladder_profiles.png`

## 7. Cost summary

| run | dtype | cells | wall s | ms/step | MLUPS (incl. diagnostics/IO) | est GiB | peak alloc GiB | peak resv GiB |
|---|---|---|---|---|---|---|---|---|
| g1-nl16 | fp64 | 114,688 | 69.4 | 57.81 | 1.984 | 0.115 | 0.083 | 0.105 |
| g1-nl25 | fp64 | 437,500 | 166.9 | 89.04 | 4.914 | 0.413 | 0.277 | 0.311 |
| g1-nl50 | fp64 | 3,500,000 | 983.6 | 262.29 | 13.344 | 3.111 | 2.039 | 2.215 |
| g1-nl50-fp32 | fp32 | 3,500,000 | 655.6 | 174.82 | 20.021 | 1.556 | 1.028 | 1.129 |
| g2-nl100-fp32 | fp32 | 28,000,000 | 4655.2 | 1011.99 | 27.668 | 12.064 | 7.929 | 8.703 |
| g2-nl50-random-at01-re1000-dsm | fp64 | 3,500,000 | 979.2 | 261.13 | 13.404 | 3.111 | 2.039 | 2.215 |
| g2-nl50-random-at01-re1000-nodsm | fp64 | 3,500,000 | 545.8 | 145.54 | 24.049 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at05-re100 | fp64 | 3,500,000 | 977.3 | 260.61 | 13.430 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at05-re500 | fp64 | 3,500,000 | 978.4 | 260.90 | 13.415 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at05-re1000 | fp64 | 3,500,000 | 977.4 | 260.64 | 13.429 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at01-re1000 | fp64 | 3,500,000 | 977.3 | 260.62 | 13.430 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at03-re1000 | fp64 | 3,500,000 | 977.2 | 260.59 | 13.431 | 3.111 | 2.039 | 2.215 |
| g2-nl50-at07-re1000 | fp64 | 3,500,000 | 977.4 | 260.63 | 13.429 | 3.111 | 2.039 | 2.215 |
| total (ladder + variants) | | | 232.0 min | | | | | |

Pre-flight receipts and refused launches add the times in sections 3 and 5.1; `timing/` holds the shell wall times.

## 8. Failures, negative results and limitations (complete list)

1. NL=100 FP64, NL=150 FP32/FP64 and NL=200 FP32/FP64 were refused by the fail-closed memory guard on this 24 GiB GPU (section 5.1); the mission's NL=150 comparator (paper resolution) and its random-perturbation / Re / At sweeps at NL=150 were therefore **not executed**.
2. The NL=100 FP32 stage was **stopped by the runner** at step 4600 of 7500 (t*=0.92): the phase-mass relative error reached 1.01e-04, above the FP32 gate of 1e-4 (section 5.2). The NL=100 ladder point therefore has no t*=1.5 state, and no FP64 reference exists at NL=100.
3. Grid convergence of the nonlinear stage (front positions, mixing width, amplitude) is not demonstrated between NL=16/25/50 (section 4.4); the linear growth rate increases with NL (below the inviscid estimate at NL=50, section 4.3).
4. `scientific_verified` is false for every run; G3 was not authorised and not attempted.
5. `nvidia-smi` fails on the host (NVML/driver version mismatch); all GPU memory figures come from PyTorch and the runner planner.
6. FP32 mass conservation is the binding limitation at scale: the maximum phase-mass relative error is 3.2e-13 (FP64) versus 8.4e-05 (FP32) at NL=50 and 1.01e-04 at NL=100, where it crosses the FP32 gate.
7. The DSM coefficient shows an early transient from rest before the mixing layer develops (see `c_dsm` columns in `history.csv`); the early-time mixing width is dominated by the diffused initial interface and is not a physical mixing-layer measurement.
8. No multi-GPU run: the runner has no distributed implementation. No A100 was available for this mission (the device was out of service).
9. The experimental MRT case passed the required FP64 preflight but was not used for production (mission rule). In the optional FP32 preflight the same case failed the low-Mach gate (section 3.2), which stopped that preflight early; the three droplet cases were completed separately (section 3.2b). The MRT path is not usable in FP32 at this setting, and FP32 is not a production path of this ladder anyway (item 6).

## 9. Data archive

| run | files | total MiB | what is in Git (`receipts/<run>/`) | what stays in the data archive |
|---|---|---|---|
| g0-fp64 | 81 | 1.7 | drop10.log, drop10/config.json, drop10/history.csv, drop10/result.json, drop6.log, drop6/config.json, drop6/history.csv, drop6/result.json, drop8.log, drop8/config.json, drop8/history.csv, drop8/result.json, flat.log, flat/config.json, flat/history.csv, flat/result.json, linear100.log, linear100/config.json, linear100/history.csv, linear100/result.json, linear5000dsm.log, linear5000dsm/config.json, linear5000dsm/history.csv, linear5000dsm/result.json, linear500g0.log, linear500g0/config.json, linear500g0/history.csv, linear500g0/result.json, mrt5000_b.05.log, mrt5000_b.05/config.json, mrt5000_b.05/history.csv, mrt5000_b.05/result.json, preflight.json, stable.log, stable/config.json, stable/history.csv, stable/result.json | drop10/slice_00000000.npz, drop10/slice_00000300.npz, drop10/volume_00000000.npz, drop10/volume_00000300.npz, drop6/slice_00000000.npz, drop6/slice_00000300.npz, drop6/volume_00000000.npz, drop6/volume_00000300.npz, drop8/slice_00000000.npz, drop8/slice_00000300.npz, drop8/volume_00000000.npz, drop8/volume_00000300.npz, flat/slice_00000000.npz, flat/slice_00000300.npz, flat/volume_00000000.npz, flat/volume_00000300.npz, linear100/slice_00000000.npz, linear100/slice_00000300.npz, linear100/slice_00000600.npz, linear100/volume_00000000.npz, linear100/volume_00000300.npz, linear100/volume_00000600.npz, linear5000dsm/slice_00000000.npz, linear5000dsm/slice_00000300.npz, linear5000dsm/slice_00000600.npz, linear5000dsm/volume_00000000.npz, linear5000dsm/volume_00000300.npz, linear5000dsm/volume_00000600.npz, linear500g0/slice_00000000.npz, linear500g0/slice_00000300.npz, linear500g0/slice_00000600.npz, linear500g0/volume_00000000.npz, linear500g0/volume_00000300.npz, linear500g0/volume_00000600.npz, mrt5000_b.05/slice_00000000.npz, mrt5000_b.05/slice_00000300.npz, mrt5000_b.05/slice_00000600.npz, mrt5000_b.05/volume_00000000.npz, mrt5000_b.05/volume_00000300.npz, mrt5000_b.05/volume_00000600.npz, stable/slice_00000000.npz, stable/slice_00000300.npz, stable/volume_00000000.npz, stable/volume_00000300.npz |
| g0-fp32 | 55 | 0.5 | flat.log, flat/config.json, flat/history.csv, flat/result.json, linear100.log, linear100/config.json, linear100/history.csv, linear100/result.json, linear5000dsm.log, linear5000dsm/config.json, linear5000dsm/history.csv, linear5000dsm/result.json, linear500g0.log, linear500g0/config.json, linear500g0/history.csv, linear500g0/result.json, mrt5000_b.05.log, mrt5000_b.05/config.json, mrt5000_b.05/history.csv, mrt5000_b.05/result.json, preflight.json, stable.log, stable/config.json, stable/history.csv, stable/result.json | flat/slice_00000000.npz, flat/slice_00000300.npz, flat/volume_00000000.npz, flat/volume_00000300.npz, linear100/slice_00000000.npz, linear100/slice_00000300.npz, linear100/slice_00000600.npz, linear100/volume_00000000.npz, linear100/volume_00000300.npz, linear100/volume_00000600.npz, linear5000dsm/slice_00000000.npz, linear5000dsm/slice_00000300.npz, linear5000dsm/slice_00000600.npz, linear5000dsm/volume_00000000.npz, linear5000dsm/volume_00000300.npz, linear5000dsm/volume_00000600.npz, linear500g0/slice_00000000.npz, linear500g0/slice_00000300.npz, linear500g0/slice_00000600.npz, linear500g0/volume_00000000.npz, linear500g0/volume_00000300.npz, linear500g0/volume_00000600.npz, mrt5000_b.05/slice_00000000.npz, mrt5000_b.05/slice_00000300.npz, mrt5000_b.05/volume_00000000.npz, mrt5000_b.05/volume_00000300.npz, stable/slice_00000000.npz, stable/slice_00000300.npz, stable/volume_00000000.npz, stable/volume_00000300.npz |
| g0-fp32-droplets | 25 | 0.4 | drop10.log, drop10/config.json, drop10/history.csv, drop10/result.json, drop6.log, drop6/config.json, drop6/history.csv, drop6/result.json, drop8.log, drop8/config.json, drop8/history.csv, drop8/result.json, preflight.json | drop10/slice_00000000.npz, drop10/slice_00000300.npz, drop10/volume_00000000.npz, drop10/volume_00000300.npz, drop6/slice_00000000.npz, drop6/slice_00000300.npz, drop6/volume_00000000.npz, drop6/volume_00000300.npz, drop8/slice_00000000.npz, drop8/slice_00000300.npz, drop8/volume_00000000.npz, drop8/volume_00000300.npz |
| g1-nl16 | 16 | 37.1 | config.json, history.csv, result.json, slice_00000000.npz, slice_00000240.npz, slice_00000480.npz, slice_00000720.npz, slice_00000960.npz, slice_00001200.npz, volume_00000000.npz, volume_00000240.npz, volume_00000480.npz, volume_00000720.npz, volume_00000960.npz, volume_00001200.npz | state.pt |
| g1-nl25 | 16 | 140.4 | config.json, history.csv, result.json, slice_00000000.npz, slice_00000375.npz, slice_00000750.npz, slice_00001125.npz, slice_00001500.npz, slice_00001875.npz, volume_00000000.npz, volume_00000375.npz, volume_00000750.npz, volume_00001125.npz, volume_00001500.npz, volume_00001875.npz | state.pt |
| g1-nl50 | 16 | 1115.4 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g1-nl50-fp32 | 16 | 555.3 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl100-fp32 | 12 | 4409.9 | config.json, history.csv, result.json | slice_00000000.npz, slice_00001500.npz, slice_00003000.npz, slice_00004500.npz, state.pt, volume_00000000.npz, volume_00001500.npz, volume_00003000.npz, volume_00004500.npz |
| g2-nl50-random-at01-re1000-dsm | 16 | 1113.2 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-random-at01-re1000-nodsm | 16 | 1113.2 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at05-re100 | 16 | 1115.0 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at05-re500 | 16 | 1115.3 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at05-re1000 | 16 | 1115.3 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at01-re1000 | 16 | 1114.5 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at03-re1000 | 16 | 1115.0 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |
| g2-nl50-at07-re1000 | 16 | 1115.6 | config.json, history.csv, result.json | slice_00000000.npz, slice_00000750.npz, slice_00001500.npz, slice_00002250.npz, slice_00003000.npz, slice_00003750.npz, state.pt, volume_00000000.npz, volume_00000750.npz, volume_00001500.npz, volume_00002250.npz, volume_00003000.npz, volume_00003750.npz |

Archive URI scheme: `archive:rti3d-gpu-ladder/<run>/<file>` resolves to the single copy kept on the GPU workstation's data volume; `manifest.sha256` lists the SHA256 of every archived and committed file, `manifest.json` adds sizes, array keys, shapes, dtypes and frame indices. Large NPZ volumes, slices of NL>=50 and all `state.pt` checkpoints are not committed to Git. Field units and the axis convention are in `manifest.json` (`conventions`).

## 10. Reproduction

```bash
export PYTHONPATH=src; B=benchmarks/pending/rti3d_yin2026
python -m pytest -q tests/test_rti3d_dsm.py tests/test_rti3d_cac.py
python "$B/gpu_preflight.py" --device cuda:0 --dtype fp64 --out /scratch/rti/g0-fp64
for NL in 16 25 50; do python "$B/run_cac.py" --device cuda:0 --dtype fp64 --nl "$NL" --atwood .5 --re 5000 --case linear --collision trt --dsm --tile-z 8 --steps "$((75*NL))" --every "$NL" --field-every "$((15*NL))" --volume-stride 2 --checkpoint-every "$((25*NL))" --out "/scratch/rti/g1-nl$NL"; done
python "$B/run_cac.py" --device cuda:0 --dtype fp32 --nl 50 ... --out /scratch/rti/g1-nl50-fp32   # FP32 gate
bash scripts/g2.sh        # guard records, NL=100 FP32, NL=50 variants (edit the work-dir variables at the top)
bash scripts/post_gpu.sh   # FP32 preflight + NL=200 guard records (after G2)
bash scripts/fp32_droplets.sh   # the three droplet cases in FP32 that the stopped preflight did not reach
bash scripts/finalize.sh   # analysis, figures, manifest, bundle
python scripts/readme_gen.py bundle README.md
```

`scripts/` contains the exact batch scripts used (`g0.sh`, `g1.sh`, `g2.sh`, `post_gpu.sh`, `fp32_droplets.sh`, `finalize.sh`) and the post-processing tools (`rti_analyze.py`, `rti_tables.py`, `rti_plots.py`, `rti_manifest.py`, `g0_cpu_compare.py`, `finalize_env.py`, `fp32_droplets.py`, `readme_gen.py`). `logs/` are the console logs of every run and the pytest output.


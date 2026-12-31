# X298 - resolution audit of the X04 longitudinal lattice-phase claim

## Scope and independence

- Independent exposed-face walk (chunked three-dimensional boolean differences); the X04 and X121 metric functions are not called.
- Shared inputs: production bare-hull mask builder and the X01 analytic profile plus archived analytic volume and area references.
- No solver step, force history, C_T or stationarity result; the enumeration is deterministic and is executed through the compute queue.

## Reproduction of the committed X04 x-only rows

- Rows compared: 160 fields (L=40 and L=60, 8 x-phases each, 10 fields per row).
- Maximum relative difference: 1.538e-15 (gate 1e-12).

- X01 ladder replay at the baseline phase: 7 lengths, maximum relative difference 8.871e-15.

## x-phase sweep (y=z=0)

| L | metric | baseline | baseline abs err | best phase x | best abs err | improvement | spread |
|---:|---|---:|---:|---:|---:|---:|---:|
| 40 | volume_ratio | 1.160511 | 0.160511 | 0.875 | 0.158666 | 0.001845 | 0.029520 |
| 40 | area_proj_ratio | 1.099899 | 0.099899 | 0.625 | 0.089748 | 0.010151 | 0.012525 |
| 40 | area_face_ratio | 1.421152 | 0.421152 | 0.625 | 0.413235 | 0.007917 | 0.015835 |
| 60 | volume_ratio | 0.975805 | 0.024195 | 0.375 | 0.018181 | 0.006013 | 0.008747 |
| 60 | area_proj_ratio | 1.015045 | 0.015045 | 0.125 | 0.010478 | 0.004567 | 0.010974 |
| 60 | area_face_ratio | 1.328344 | 0.328344 | 0.125 | 0.324826 | 0.003519 | 0.014075 |
| 120 | volume_ratio | 0.975054 | 0.024946 | 0.875 | 0.024468 | 0.000478 | 0.002460 |
| 120 | area_proj_ratio | 1.051553 | 0.051553 | 0.625 | 0.049376 | 0.002177 | 0.003703 |
| 120 | area_face_ratio | 1.370130 | 0.370130 | 0.500 | 0.367491 | 0.002639 | 0.005278 |
| 180 | volume_ratio | 1.005812 | 0.005812 | 0.375 | 0.005386 | 0.000425 | 0.000729 |
| 180 | area_proj_ratio | 1.002426 | 0.002426 | 0.625 | 0.000829 | 0.001597 | 0.002962 |
| 180 | area_face_ratio | 1.329126 | 0.329126 | 0.625 | 0.327171 | 0.001955 | 0.003910 |
| 240 | volume_ratio | 0.996212 | 0.003788 | 0.250 | 0.003387 | 0.000401 | 0.000820 |
| 240 | area_proj_ratio | 1.026220 | 0.026220 | 0.875 | 0.025996 | 0.000224 | 0.001476 |
| 240 | area_face_ratio | 1.349787 | 0.349787 | 0.875 | 0.349567 | 0.000220 | 0.001759 |

## Pre-registered verdicts

- reproduction: True
- M1 (L=240 spread below 0.005): True
- M2 (L=240 spread <= 0.5 x L=60 spread): True
- M3 (L=240 baseline-to-best improvement below 0.005): True
- M4 volume_ratio: exponent 2.0859 (>= 1: True)
- M4 area_proj_ratio: exponent 1.1889 (>= 1: True)
- M4 area_face_ratio: exponent 1.1965 (>= 1: True)
- disposition: supported: the X04 material magnitude does not generalise to the L=240 grid

## Exploratory cross-reference: transverse phase lever at L=240

Not pre-registered; added after the sweep to place the longitudinal result in context.  The committed X94 8x8 y/z grid at L=240 is cross-referenced and only its two extreme rows are replayed here.

- X94 rows: 64; normal-corrected area ratio range 0.985309 .. 1.026220 (spread 0.040911).
- X94 volume ratio range 0.992641 .. 1.006726 (spread 0.014085).
- Baseline phase (0,0,0) area ratio 1.026220 (replayed here: 1.026220); the baseline row is the grid maximum: True.
- Maximum relative difference of the two replayed extreme rows: 8.871e-15.

## Exploratory robustness (not pre-registered)

Added after the pre-registered sweep to test whether the L=240 bound is an artefact of the 8-point phase sampling or of the y=z=0 choice.

| sweep | metric | spread | baseline abs err | best abs err |
|---|---|---:|---:|---:|
| 32-phase x sweep L=120 | volume_ratio | 0.003553 | 0.024946 | 0.023921 |
| 32-phase x sweep L=120 | area_proj_ratio | 0.006645 | 0.051553 | 0.048073 |
| 32-phase x sweep L=120 | area_face_ratio | 0.008797 | 0.370130 | 0.365731 |
| 32-phase x sweep L=240 | volume_ratio | 0.000820 | 0.003788 | 0.003387 |
| 32-phase x sweep L=240 | area_proj_ratio | 0.001803 | 0.026220 | 0.025670 |
| 32-phase x sweep L=240 | area_face_ratio | 0.002199 | 0.349787 | 0.349127 |
| 8-phase x sweep L=240 at y=0.125, z=0.625 | volume_ratio | 0.000222 | 0.003446 | 0.003284 |
| 8-phase x sweep L=240 at y=0.125, z=0.625 | area_proj_ratio | 0.000741 | 0.000506 | 0.000022 |
| 8-phase x sweep L=240 at y=0.125, z=0.625 | area_face_ratio | 0.000990 | 0.326255 | 0.325815 |

## Interpretation limits

- Geometry diagnostics bound the geometric lever only; they do not establish a C_T change, which would need a solver experiment at matched stationarity.
- The sweep holds y=z=0; the transverse phases at L>=120 are covered by X94 and are not re-audited here.
- Status: pending independent review.

## Reproduction commands

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x298_phase_resolution_audit.py --out docs/suboff_accuracy/X298_phase_resolution_audit.json --md docs/suboff_accuracy/X298_phase_resolution_audit.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x298_phase_resolution_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x298_test_phase_resolution_audit.py
```

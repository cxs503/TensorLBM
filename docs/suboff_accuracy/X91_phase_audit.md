# X91 - adversarial 2D axis-phase audit of X01

Reviewed X01 commit: `1202951e13c29b5898c745b9d7f9e5aa2e1f2edb`.

## Scope and independence

- Replayed all 12 archived diagonal phase rows at L=40/120/240 with independent face enumeration.
- Enumerated 64 y/z phases at each of L=40 and L=120.
- Shared with X01: production mask path, analytic profile/slope, and archived analytic area/volume.
- Independent here: exposed-face walk, phase grid, best-phase search, and claim disposition.
- Same-agent review; no external reviewer. No solver run, force history, C_T, or stationarity result.

## Predeclared gates

| gate | result | key number |
|---|---|---:|
| archive reproduction <= 1e-12 | True | 0.000e+00 |
| 64 phases at both lengths | True | 2/2 |
| >= 2 counterexample combinations | True | 6 |
| >= 2 improvements >= 0.001 | True | 5 |
| all grid metrics finite | True | true |

## Baseline versus full-grid optimum

| L | metric | (0.25,0.25) value | baseline abs error | best phase | best value | best abs error | improvement | counterexample |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 40 | volume_ratio | 0.992615534819 | 0.00738447 | (0.125, 0.375) | 0.998150565682 | 0.00184943 | 0.00553503 | True |
| 40 | midbody_radius_ratio | 0.996782375843 | 0.00321762 | (0, 0.25) | 0.996782375843 | 0.00321762 | 0 | False |
| 40 | area_proj_ratio | 1.0464746576 | 0.0464747 | (0, 0.375) | 0.967423233764 | 0.0325768 | 0.0138979 | True |
| 40 | area_face_ratio | 1.37364877127 | 0.373649 | (0.375, 0.375) | 1.1559234617 | 0.155923 | 0.217725 | True |
| 120 | volume_ratio | 1.00054224568 | 0.000542246 | (0, 0.5) | 1.0001322434 | 0.000132243 | 0.000410002 | True |
| 120 | midbody_radius_ratio | 1.00003452927 | 3.45293e-05 | (0, 0.5) | 1.00003452927 | 3.45293e-05 | 0 | False |
| 120 | area_proj_ratio | 0.997646792445 | 0.00235321 | (0.125, 0.625) | 0.999442656088 | 0.000557344 | 0.00179586 | True |
| 120 | area_face_ratio | 1.32482552003 | 0.324826 | (0, 0.25) | 1.29007744032 | 0.290077 | 0.0347481 | True |

## Phase spread

| L | metric | min | max | max-min |
|---:|---|---:|---:|---:|
| 40 | volume_ratio | 0.942800257049 | 1.16051147101 | 0.217711 |
| 40 | midbody_radius_ratio | 0.967020946201 | 1.10786167114 | 0.140841 |
| 40 | area_proj_ratio | 0.851798785722 | 1.09989923349 | 0.2481 |
| 40 | area_face_ratio | 1.1559234617 | 1.42115247517 | 0.265229 |
| 120 | volume_ratio | 0.975053770228 | 1.00997229827 | 0.0349185 |
| 120 | midbody_radius_ratio | 0.983666246782 | 1.00650731224 | 0.0228411 |
| 120 | area_proj_ratio | 0.970566875682 | 1.05155320099 | 0.0809863 |
| 120 | area_face_ratio | 1.29007744032 | 1.37012997839 | 0.0800525 |

## Disposition

**request changes to the X01 phase recommendation.**

The diagonal four-phase sample is not a complete two-dimensional phase design. The table above identifies whether the specific quarter-cell diagonal recommendation is dominated by another sampled phase and by how much.

## Interpretation limits

- Geometry ratios are deterministic voxel accounting, not hydrodynamic errors.
- The 8 x 8 grid is finite; a best sampled phase is not proven to be the continuous global optimum.
- No pressure/friction decomposition is used.
- Status: pending independent review.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py --out docs/suboff_accuracy/X91_phase_audit.json --md docs/suboff_accuracy/X91_phase_audit.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x91_phase_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x91_test_phase_audit.py
```

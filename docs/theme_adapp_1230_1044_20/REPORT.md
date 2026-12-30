# Production Spalding wall-model implicit AD

## 1. Case and physical scope

The production exchange wall model solves Spalding's unified law at a sampled wall-normal location and assimilates the modelled tangential velocity at a curved boundary. The probe uses one flat-wall boundary node on a 5x7x9 lattice with genuine non-equilibrium populations. D3Q19 and D3Q27 exercise the direct wall model; D3Q19 also exercises the production BFL wrapper because that wrapper is D3Q19-specific.

Parameters: lattice viscosity `nu=1e-4`, non-equilibrium scale `s=0.5`, exchange distance `2.0`, and FP64 arithmetic. No experimental drag reference is used; this is an AD correctness and integration audit, not a SUBOFF resistance accuracy claim.

## 2. Method

The former forward bisection is retained bit-for-bit. Custom backward passes apply the implicit function theorem to `R(x)=x f(y x/nu)-u=0` and to the inverse Spalding law. Central finite differences use `h=1e-5*|parameter|`. A local copy of the former bisection-only AD path is the negative control.

## 3. Numerical results

- Forward root maximum absolute difference: `0`; bitwise equal: `True`.
- Forward inverse maximum absolute difference: `0`; bitwise equal: `True`.
- Zero-flow viscosity gradient: `0`.
- Legacy negative control: nu AD=`0`, nu FD=`7.9796482668065263`.
- AD/FD cases within `1e-5`: `6/6`.

| path | q | parameter | loss | AD | central FD | relative error |
|---|---:|---|---:|---:|---:|---:|
| direct | 19 | nu | 0.15808601732572 | 0.23772165564707054 | 0.23772162016655327 | 1.492524e-07 |
| direct | 19 | nonequilibrium_scale | 0.15808601732572 | -0.014444544030615866 | -0.014444544027547577 | 2.124185e-10 |
| direct | 27 | nu | 0.15851154128514794 | 1.0639653216165652 | 1.0639645137144882 | 7.593318e-07 |
| direct | 27 | nonequilibrium_scale | 0.15851154128514794 | -0.028828228594459909 | -0.028828228595956237 | 5.190494e-11 |
| bfl_wrapper | 19 | nu | 0.1565127151714146 | 0.27352570117725661 | 0.27352563269911201 | 2.503537e-07 |
| bfl_wrapper | 19 | nonequilibrium_scale | 0.1565127151714146 | -0.0050782350950989014 | -0.0050782350935474341 | 3.055131e-10 |

## 4. Figure

No committed field image is produced because the deliverable format is JSON/Markdown evidence and the audit varies scalar parameters rather than computing a physical field. The AD-versus-FD table is the decision figure; the external progress report may embed a generated comparison chart.

## 5. Findings and limitations

The former production path differentiates Boolean bisection selections. On the real boundary state its viscosity gradient is zero while the finite-difference derivative is nonzero, so geometry/wall-parameter optimization can follow an invalid direction. The fix changes only backward differentiation; forward values remain bitwise identical in the probe.

The BFL wrapper is D3Q19-specific, so no D3Q27 wrapper result is claimed. Double-backward `gradgradcheck` is covered by the regression suite; full second-order optimization, GPU execution, long rollouts, production-resolution SUBOFF, and experimental drag accuracy were not evaluated. This software evidence does not replace legally required professional review or sign-off.

## 6. Error judgement and reproduction

Yes — every measured AD/FD relative error is below 3%: `7.593318e-07` maximum. The predeclared software gate is stricter at `1e-5`; `6/6` cases meet it. No experimental baseline is in scope, so the engineering resistance question '<3%' is not applicable. Independent verification remains pending.

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 tools/theme_adapp_1230_1044_20_spalding_probe.py \
  --output docs/theme_adapp_1230_1044_20/results.json \
  --report docs/theme_adapp_1230_1044_20/REPORT.md
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_1044_20_spalding_implicit.py
```

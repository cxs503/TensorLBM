# theme-adapp-0102-0027-64 · objective-level $dC_d/dC_s$ (cumulant Smagorinsky SGS)

Scenario: `infra-for:suboff` — turbulence/SGS model-coefficient calibration readiness
of the differentiable drag objective (pending engineering card).

## 1. Case

- Bare-hull SUBOFF soft geometry (revolved envelope, `SuboffAdGeometry`), D3Q19 LBM, `collision="cumulant"` with the Smagorinsky SGS coefficient `C_s` handed as a 0-dim leaf tensor.
- Grid (nz, ny, nx) = (25, 25, 72), L = 12.0, fp64, relaxation time tau = 0.50216.
- Objective: window-mean drag coefficient `C_d` = Ladd momentum-exchange force on the solid weight `1 - w`, normalised by `0.5 rho0 u_in^2 pi D L`.

## 2. Method

- Forward/backward: `differentiable_step_gemm` (GEMM collision form, fp64 reverse pass) inside `tensorlbm.suboff_ad.rollout`; `C_s` is one 0-dim leaf tensor, so `dC_d/dC_s` is one autograd path over the full rollout.
- Reference: central finite difference of the same forward objective, step `h = h_rel * C_s` with `h_rel = 1e-3` (the finite-difference rows are independent forward evaluations).
- Gate (declared before the run, fail-closed): `|AD - FD| / max(|AD|, |FD|) <= 1e-4`, gradient finite, non-zero, and `sign(AD) == sign(FD)`.
- Third check: forward-only curve `C_d(C_s)` on `C_s` in the JSON `curve` field, least-squares fitted by `C_d = y0 + a C_s^2`; the fit slope `2 a C_s` is compared with the AD gradient.
- Wall-model connectivity: AST import-closure walk from `suboff_ad` / `suboff_ad_shard` / `suboff_shape_opt` / `gemm_step` for wall-law symbols (`wall_law`, `u_tau`, `spalding`, `reichardt`, `van_driest`, `kappa`, `nu_floor`), with a positive control on the wall-law module.

## 3. Results

| steps | C_s | C_d | dC_d/dC_s (AD) | dC_d/dC_s (FD) | rel err | sign | gate | AD wall (s) |
|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| 8 | 0.05 | 19.267091 | 8.867751e-02 | 8.867751e-02 | 2.367331e-09 | True | True | 6.81 |
| 8 | 0.10 | 19.273728 | 1.765988e-01 | 1.765988e-01 | 5.795184e-09 | True | True | 6.31 |
| 16 | 0.05 | 13.834283 | 1.017266e-01 | 1.017266e-01 | 1.603014e-09 | True | True | 14.56 |
| 16 | 0.10 | 13.841892 | 2.023430e-01 | 2.023430e-01 | 7.123303e-09 | True | True | 13.26 |

- probe (steps=[16], C_s=[0.05, 0.1]): all_gate_ok=True, max_rel_err=7.123303e-09, rel_tol=1e-04
- probe (steps=[8], C_s=[0.05, 0.1]): all_gate_ok=True, max_rel_err=5.795184e-09, rel_tol=1e-04

- quadratic fit `C_d = 19.264905 + 0.878367 C_s^2`, 7 curve points, max abs residual 5.822e-05
  - C_s=0.05: fit slope 8.783669e-02 vs AD 8.867751e-02 (rel 9.482e-03)
  - C_s=0.10: fit slope 1.756734e-01 vs AD 1.765988e-01 (rel 5.240e-03)
- wall-model link audit: import closure 38 modules, wall-symbol hits 0, objective-level wall-parameter gradient paths 0; positive control on `theme_adapp_1229_1948_43_wall_law_hardened.py`: 209 hits (detector_fires=True)
- chain differentiable parameters: r_over_l, sail_scale, fin_scale, l_over_d_mult, nose_len_mult, stern_len_mult, sail_x_mult; config fields matching wall/SGS patterns: ['wall_method']

## 4. Figure

`cs_objective_curve.png` — left: forward objective curve with the AD tangents at the
two measurement points; right: AD gradient and AD-vs-FD relative error per row.

## 5. Notes and limits

- Scope of the gradient: `C_s` enters the cumulant collision as an eddy viscosity (`C_s^2`-proportional), measured on a bare hull at L=12 with 8/16 steps — a small-scale probe, not the L=120 confirmation case; the absolute values of `C_d` are laminar-scale numbers, only the derivative consistency and sign are claimed.
- `C_s` is the only model coefficient wired in at the objective level; wall-model parameters `kappa / b / nu_floor` have **no** objective-level gradient path: no wall-law symbol is reachable from the differentiable drag chain (the merged wall-model AD work differentiates the wall-law inversion function, not the drag objective). Making them learnable would require a wall-modelled viscosity field entering the step operator, which today accepts only a scalar `tau` (0-dim) or one cumulant SGS coefficient.
- `SuboffAdConfig` exposes `wall_method` only as a domain-boundary selector (`periodic` / `free-slip` / `freestream`), not a differentiable parameter.
- Deviation statement (no acceptance claim): AD vs central-FD relative deviation of the derivative is at the 1e-9 level for all four rows, i.e. below the 1e-4 gate; the finite difference is the reference here and its own truncation error is not quantified beyond the `h_rel` sweep implied by the two step counts.
- Window dependence of the derivative at C_s=0.05: 8.867751e-02 (8 steps) -> 1.017266e-01 (16 steps), relative change 1.283e-01 (transient, not an AD error: AD and FD agree to ~1e-9 inside each window).
- Window dependence of the derivative at C_s=0.10: 1.765988e-01 (8 steps) -> 2.023430e-01 (16 steps), relative change 1.272e-01 (transient, not an AD error: AD and FD agree to ~1e-9 inside each window).

## Reproduction

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-0102-0027-64_cs_objective_grad.py
PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_cs_objective_grad.py \
  --steps 8 --cs 0.05 0.10 --curve-steps 8 \
  --out docs/evidence/theme-adapp-0102-0027-64/probe_8.json
PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_cs_objective_grad.py \
  --steps 16 --cs 0.05 0.10 \
  --out docs/evidence/theme-adapp-0102-0027-64/probe_16.json
PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_report.py --dir docs/evidence/theme-adapp-0102-0027-64
```

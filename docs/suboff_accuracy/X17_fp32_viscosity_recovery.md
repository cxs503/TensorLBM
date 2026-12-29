# X17 -- fp32 vs fp64 viscosity recovery of the production GEMM BGK collision

Generated from `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` (payload_sha256 `6be538fc73494c7e`); every number below is injected from that file, which `tools/suboff_accuracy/x17_fp32_viscosity_recovery.py --out ... --md ...` reproduces deterministically (two consecutive runs give the same payload hash).

## 1. What is measured (and what is not)

- Operator: `tensorlbm.gemm_step.collide_gemm` (the packed GEMM form `f_col = M @ [f; rho; J; K]`, `M = [(1 - 1/tau) I | A/tau]`, built in fp32 when the state is fp32), i.e. the collision used by the SUBOFF fast path (`tensorlbm.suboff_fast_cpu`, fp32 populations).
- Case definition: tau = 0.5 + 3 * u_in * L / Re;  nu_lattice = (tau - 0.5) / 3.
- Probe: a deviation with zero mass/momentum moment and unit shear-stress moment (`stress_xy = 1.0`, `max|h| = 0.25`) added to a uniform equilibrium field on a 1-cell box. Because the moments are unchanged, the collision is *exactly* multiplication of that deviation by `c = 1 - 1/tau`; `tau_eff = 1/(1 - c_eff)`, `nu_eff = (tau_eff - 0.5)/3`, `e = nu_eff/nu_intended - 1`. No streaming, no geometry, no Chapman-Enskog step.
- Not measured here: any hull drag. **No C_T is reported and the reference C_T is not used**; the error labels are viscosity-recovery errors of the operator, not drag errors.

## 2. Config table (SUBOFF production tau ladder)

`e_param` is the fp32 cast of `c = 1 - 1/tau` alone (what `build_mats` stores); `e32`/`e64` are the measured operator errors at deviation-stress amplitude 3e-2 and 1e-2; `eps_floor` is the smallest amplitude whose fp32 error is still <= 5 % (bisection, `status` in the JSON); the last column is `eps_floor * 4 delta * max|h| / ulp(f_eq)`.

| config | Re | L | tau-0.5 | e_param % | e_fp64 % | e_fp32@3e-2 % | e_fp32@1e-2 % | eps_floor | floor*c | label |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bench_res1e5_L40 | 1e+05 | 40 | 7.200e-05 | -0.003 | +0.00000 | -0.003 | -0.019 | 7.174e-05 | 0.69 | PASS_1PCT |
| bench_res1e5_L120 | 1e+05 | 120 | 2.160e-04 | -0.002 | +0.00000 | -0.009 | -0.017 | 2.102e-05 | 0.61 | PASS_1PCT |
| bench_res1e5_L240 | 1e+05 | 240 | 4.320e-04 | -0.000 | +0.00000 | -0.002 | -0.006 | 1.869e-05 | 1.08 | PASS_1PCT |
| res2e6_L40 | 2e+06 | 40 | 3.600e-06 | +0.170 | +0.00000 | +0.312 | +0.728 | 3.989e-03 | 1.93 | PASS_1PCT |
| anchor_L40 | 1.165e+07 | 40 | 6.182e-07 | -1.171 | +0.00000 | -0.658 | -0.680 | 5.134e-03 | 0.43 | PASS_1PCT |
| anchor_L60 | 1.165e+07 | 60 | 9.273e-07 | -0.367 | +0.00000 | -1.066 | -4.749 | 1.113e-02 | 1.38 | PASS_5PCT |
| anchor_L120 | 1.165e+07 | 120 | 1.855e-06 | -0.367 | +0.00000 | -2.120 | +0.769 | 4.641e-03 | 1.16 | PASS_5PCT |
| anchor_L240 | 1.165e+07 | 240 | 3.709e-06 | +0.035 | +0.00000 | -0.157 | +1.931 | 1.455e-03 | 0.72 | PASS_1PCT |
| h2re12e6_L60 | 1.2e+07 | 60 | 9.000e-07 | -0.659 | +0.00000 | +1.296 | -15.205 | 6.177e-03 | 0.75 | PASS_5PCT |
| lowre_1e3_L60 | 1000 | 60 | 1.080e-02 | +0.000 | +0.00000 | +0.000 | +0.000 | 2.483e-07 | 0.36 | PASS_1PCT |
| lowre_1e5_L60 | 1e+05 | 60 | 1.080e-04 | -0.003 | +0.00000 | -0.010 | -0.013 | 5.390e-05 | 0.78 | PASS_1PCT |
| lowre_1e6_L60 | 1e+06 | 60 | 1.080e-05 | +0.033 | +0.00000 | +0.124 | +0.330 | 3.313e-04 | 0.48 | PASS_1PCT |

## 3. Amplitude ladder and the ulp stall floor

`e_fp32` per deviation amplitude `eps` (stress-moment amplitude; entries are `max|h| * eps`):

**bench_res1e5_L40** (tau-0.5 = 7.200e-05): eps=0.03 -> -0.00%, eps=0.01 -> -0.02%, eps=0.003 -> +0.02%, eps=0.001 -> +0.07%, eps=0.0003 -> -0.19%, eps=0.0001 -> +0.86%, eps=3e-05 -> +3.43%, eps=1e-05 -> -100.00%, eps=1e-06 -> -100.00%

**anchor_L60** (tau-0.5 = 9.273e-07): eps=0.03 -> -1.07%, eps=0.01 -> -4.75%, eps=0.003 -> +17.93%, eps=0.001 -> -100.00%, eps=0.0003 -> -100.00%, eps=0.0001 -> -100.00%, eps=3e-05 -> -100.00%, eps=1e-05 -> -100.00%, eps=1e-06 -> -100.00%

- Scaling fit over the bracketed floors: `log10(eps_floor) = -1.061 * log10(delta) -8.529`, r2 = 0.980, n = 12.
- Entry-level law `eps_floor * 4 delta * max|h| / ulp(f_eq) = 1`: measured min/median/max = 0.36 / 0.74 / 1.93 over 12 configs.

## 4. Full-step shear-wave diagnostic (physical deviation amplitude)

| tau-0.5 | nx | dtype | max|f-feq| in fp32 ulps | stress-mode amplitude | amplitude/floor | envelope tail ratio |
|---:|---:|---|---:|---:|---:|---:|
| 7.200e-05 | 8 | float64 | 133563 | 5.160e-03 | 71.93 | 0.9133 |
| 7.200e-05 | 8 | float32 | 133570 | 5.160e-03 | 71.93 | 0.9133 |
| 7.200e-05 | 16 | float64 | 60082 | 2.612e-03 | 36.41 | 0.9839 |
| 7.200e-05 | 16 | float32 | 60084 | 2.612e-03 | 36.41 | 0.9839 |
| 7.200e-05 | 32 | float64 | 36328 | 1.304e-03 | 18.18 | 0.9948 |
| 7.200e-05 | 32 | float32 | 36362 | 1.304e-03 | 18.18 | 0.9948 |
| 9.273e-07 | 8 | float64 | 140017 | 5.223e-03 | 0.47 | 0.9152 |
| 9.273e-07 | 8 | float32 | 140097 | 5.223e-03 | 0.47 | 0.9152 |
| 9.273e-07 | 16 | float64 | 62600 | 2.617e-03 | 0.24 | 0.9848 |
| 9.273e-07 | 16 | float32 | 62580 | 2.617e-03 | 0.24 | 0.9848 |
| 9.273e-07 | 32 | float64 | 37782 | 1.309e-03 | 0.12 | 0.9949 |
| 9.273e-07 | 32 | float32 | 37743 | 1.309e-03 | 0.12 | 0.9949 |

The deviation entries in a real shear wave are 3.6e4..1.4e5 fp32 ulps, i.e. the fp32 state carries them comfortably; the stall floor applies to the *stress-mode* component (the amplitude listed above), not to the deviation entries. The velocity-amplitude tail decay in this diagnostic is not `nu k^2` (escalating with tau-0.5 -> 0: the over-relaxation regime is oscillatory), so the full-step decay is reported as an observation only and **no viscosity is claimed from it** (WITHHELD).

## 5. Verdict

- fp64 control: max |e| over all 12 configs = 1.234e-10 (exact algebra recovered).
- fp32 parameter rounding only: |e_param| <= 1.171 % over all configs.
- fp32 measured operator error at amplitude 3e-2: worst |e| = 0.312 % on the resolved-Re benchmark configs (Re=1e5/2e6) and 2.120 % on the main-anchor-Re configs (Re=1.1647e7 / 1.2e7).
- configs whose fp32 error exceeds 1 % at amplitude 1e-2: anchor group [anchor_L60, anchor_L240, h2re12e6_L60]; benchmark group [none].
- Below the floor the fp32 stress relaxation stalls (measured e -> -100 %, i.e. the encoded viscosity collapses to zero) while the fp64 arm at the same amplitude stays exact; the floor follows `~ ulp(f) / (4 delta max|h|)`.
- Consequence for the SUBOFF accuracy campaign: for the resolved-Re=1e5 benchmark configurations (tau-0.5 = 7.2e-5 and larger) the fp32 operator error at amplitude 3e-2 is <= 0.312 % and the shear-wave stress-mode amplitude is 18.2-71.9x above the floor -> **fp32 viscosity recovery is ruled out as an error source there**. For a collision tau set directly from the main-anchor Re (tau-0.5 = 6.2e-7..3.7e-6), the fp32 error reaches up to 2.12 % at amplitude 3e-2 (and 1-15 % at 1e-2) and the shear-wave stress-mode amplitude falls *below* the floor (0.12-0.47x) -> the same configuration cannot recover viscosity in fp32 populations; it needs fp64 or a wall-model/excess-viscosity formulation that keeps tau-0.5 >= ~1e-4.

## 6. Limitations

- The probe is a pure stress-mode relaxation on a uniform box: it isolates the collision coefficient `c = 1 - 1/tau`, not the full collision+streaming+wall-model error chain.
- `eps_floor` depends on the window length and the bisection grid (factor <= ~2 between 500- and 1000-step windows; both are recorded in the JSON).
- Whether the SUBOFF hull flow reaches stress amplitudes above or below the floor is estimated from a periodic shear wave (`u_y = 0.02 sin(kx)`), not from a hull field dump.


# T10 mixed-precision AD gradient error bound: bf16 backward within 4.2e-3 of FP64 at 40 steps

## 1. Case introduction

The production SUBOFF differentiable chain keeps the D3Q19 GEMM collision
forward in FP64 and approximates the constant-left GEMM vector-Jacobian
product (VJP) in a lower precision.  This task quantifies, for the first
time on the full multi-step chain, how far the FP32 and BF16 backward arms
drift from the FP64 reference gradient, and whether the drift stays bounded
as the rollout length doubles (long-term stability).

| item | value |
|---|---|
| geometry | L=12 SUBOFF bare hull, 25x25x72 cells |
| physics | Re=1000, u_in=0.06, tau=0.50216, free-slip walls, equilibrium inlet / copy outlet |
| forward | FP64 GEMM (`differentiable_step_gemm`, `checkpoint=True`) |
| backward arms | FP64 (reference) / FP32 / BF16 (FP32 accumulation via `bf16_mm_fp32`, result cast to FP64) |
| parameters | r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult |
| rollout lengths | 20 and 40 steps |
| reference check | central finite difference, relative step 1e-6, FP64 |

The BF16 arm runs on the CPU runner through the new explicit opt-in
`TENSORLBM_BF16_CPU=1`; the default contract (CPU BF16 rejected with the
public error) is unchanged and covered by the pre-existing test
`test_public_bf16_cpu_contract_is_unchanged`.

## 2. Method

Each of the 6 arms (3 precisions x 2 step counts) and each of the 16 FD
evaluations (4 parameters x 2 signs x 2 step counts) runs in a fresh child
process, so no cache or allocator state leaks between arms.  The gradient
vector stacks the four shape-parameter gradients; the error metric is the
relative L2 distance to the FP64 reference.  Gates were predeclared in the
test file before any result was inspected:

* FP32 arm: rel <= 1e-4 at both lengths;
* BF16 arm: rel <= 5e-2 at both lengths;
* stability: rel(40) <= 2*rel(20) + 1e-6 per arm;
* reference: FP64 AD vs central FD rel <= 1e-5 at both lengths.

Reproduce:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-0019-40_bf16_bound.py --out docs/theme-adapp-1230-0019-40
PYTHONPATH=src python3 tools/theme-adapp-1230-0019-40_bf16_bound.py --check docs/theme-adapp-1230-0019-40/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0019-40_bf16_bound.py
```

## 3. Calculation results

| steps | arm | loss | rel vs FP64 | gate | pass |
|---:|---|---:|---:|---:|:---:|
| 20 | fp64 (ref) | 12.31110645 | 0 (reference) | - | - |
| 20 | fp32 | 12.31110645 | 5.260e-08 | <=1e-4 | yes |
| 20 | bf16 | 12.31110645 | 2.153e-03 | <=5e-2 | yes |
| 20 | FD (ref check) | - | 4.816e-07 | <=1e-5 | yes |
| 40 | fp64 (ref) | 8.321493746 | 0 (reference) | - | - |
| 40 | fp32 | 8.321493746 | 1.166e-07 | <=1e-4 | yes |
| 40 | bf16 | 8.321493746 | 4.237e-03 | <=5e-2 | yes |
| 40 | FD (ref check) | - | 6.685e-07 | <=1e-5 | yes |

The forward is FP64 in every arm, so the drag loss is identical across arms
(bit-level, asserted at 1e-12 relative in the test).

Per-parameter gradients (FP64 / FP32 / BF16 / FD):

| steps | param | fp64 | fp32 | bf16 | fd |
|---:|---|---:|---:|---:|---:|
| 20 | r_over_l | -145.78478 | -145.78477 | -146.09821 | -145.78478 |
| 20 | l_over_d_mult | -5.3805823 | -5.3805828 | -5.3600961 | -5.3806526 |
| 20 | nose_len_mult | -0.1755571 | -0.17555712 | -0.17477038 | -0.1755571 |
| 20 | stern_len_mult | -0.44980112 | -0.44980118 | -0.44758318 | -0.44980113 |
| 40 | r_over_l | -103.68183 | -103.68181 | -104.12046 | -103.68183 |
| 40 | l_over_d_mult | -3.5752655 | -3.5752663 | -3.5461027 | -3.5753349 |
| 40 | nose_len_mult | -0.10531775 | -0.10531778 | -0.10401972 | -0.10531776 |
| 40 | stern_len_mult | -0.26820073 | -0.26820081 | -0.26577236 | -0.26820074 |

Long-term stability (predeclared rel(40) <= 2*rel(20) + 1e-6):

* fp32: 1.166e-07 vs 2*5.260e-08 + 1e-6 = 1.152e-06 -> pass (via the 1e-6 floor; raw ratio 2.22)
* bf16: 4.237e-03 vs 2*2.153e-03 + 1e-6 = 4.307e-03 -> pass (raw ratio 1.97)

All 8 gates passed (8/8).  Raw numbers: `results.json` (zero hand-copy).

## 4. Figure

![Relative L2 gradient error of the FP32 and BF16 backward arms versus the FP64 reference at 20 and 40 steps, with the predeclared gates](bf16_bound.png)

Bars are the measured relative L2 errors (log scale); dashed lines are the
predeclared gates.  This is a backend AD audit, so no flow-field cloud is
applicable; the figure is the comparison against the FP64 reference.

## 5. Notes and limitations

* The BF16 VJP on the CPU runner uses the exact-promotion fallback of
  `bf16_mm_fp32` (BF16-quantized operands, FP32 accumulation); on the
  accelerator the `out_dtype=fp32` kernel is used.  Both quantize the same
  operands, so the bound applies to the quantization error, which dominates
  over the accumulation difference.
* The bound is measured on one grid (L=12), one Reynolds number, and the
  four bare-hull shape parameters; it is a chain-level error bound for this
  configuration, not a universal BF16 guarantee.
* The stability gate passed for BF16 with a small margin (ratio 1.97 vs the
  allowed 2.0); the FP32 arm passed via the predeclared 1e-6 floor.  If
  longer rollouts are needed, re-profile before extrapolating.
* Independent review is pending.

## 6. Error judgment

| quantity | reference | maximum error | <3%? |
|---|---|---:|:---:|
| FP32 backward gradient | FP64 backward | 1.166e-07 | yes |
| BF16 backward gradient | FP64 backward | 4.237e-03 (0.42%) | yes |
| FP64 reference gradient | central FD (h=1e-6 rel) | 6.685e-07 | yes |
| drag loss across arms | FP64 arm | 0 (bit-identical forward) | yes |

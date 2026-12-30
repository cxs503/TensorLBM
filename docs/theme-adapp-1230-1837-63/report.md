# Public `band_plan` input-contract hardening

## 1. Case and engineering motivation

`band_plan(s)` converts a solid-weight field into the bounding-box and shifted-weight payloads used by the differentiable GEMM step and by SUBOFF soft-geometry paths. The public function previously assumed a valid tensor without checking it. Because geometry selection starts with `s.detach() > 0`, NaN, infinity, and negative values could be silently interpreted as an empty identity geometry; sparse inputs leaked backend-specific exceptions.

The regression case uses a D3Q19 state on a `(4, 4, 4)` grid, relaxation time `tau = 0.8`, and empty, mixed, and corner-full solid fields. Both FP32 and FP64 controls are included, together with a non-contiguous strided view and graph-connected weights.

## 2. Method

1. Predeclare 16 invalid inputs: non-tensor, wrong rank, three zero-size axes, boolean/integer/complex dtypes, NaN/positive infinity/negative infinity, below/above-range values, sparse COO layout, and quantized storage.
2. Run the unmodified implementation and archive raw failure modes in `pre_fix_results.json`.
3. Add a detached validation gate before geometry selection. It requires a positive-sized 3D dense strided real floating tensor, rejects meta storage, and checks finite values in `[0, 1]` within the existing `1e-3` numerical tolerance.
4. Re-run the same 16 cases and nine valid controls. Compare plan, forward, sampled-field, objective, and gradient hashes against the pre-fix baseline.
5. For graph-connected FP64 mixed/full controls, compare the scale gradient from autograd with a centered finite difference.

Reproduction commands:

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_1837_63_band_plan_input.py --phase pre-fix \
  --out docs/theme-adapp-1230-1837-63/pre_fix_results.json \
  --markdown docs/theme-adapp-1230-1837-63/pre_fix_results.table.md
PYTHONPATH=src python3 tools/theme_adapp_1230_1837_63_band_plan_input.py --phase fixed
PYTHONPATH=src python3 tools/theme_adapp_1230_1837_63_band_plan_input.py --phase fixed --check
PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_1837_63_band_plan_input.py
PYTHONPATH=src:. pytest -q tests/test_gemm_step.py \
  tests/test_theme_adapp_1229_2041_84_band_plan_contract.py \
  tests/test_theme_adapp_1229_2327_10_band_plan_payload.py \
  tests/test_theme_adapp_1230_0850_71_roll_step.py tests/test_stream_autograd.py
```

## 3. Numerical results

| Metric | Pre-fix | Fixed |
|---|---:|---:|
| Invalid inputs | 16 | 16 |
| Silently accepted | 11 | 0 |
| Accepted or backend-leaking | 14 | 0 |
| Declared `TypeError`/`ValueError` contract | 0/16 | 16/16 |
| Finite valid controls | 9/9 | 9/9 |
| Bitwise match to pre-fix valid controls | — | 9/9 |
| Maximum AD/FD relative error | 3.0891111474036193e-09 | 3.0891111474036193e-09 |

The fixed evidence verifier returns `PASS`. The dedicated regression file reports `28 passed`; the related existing GEMM, BandPlan, roll-stream, and streaming-autograd suite reports `170 passed`.

## 4. Figures

No field cloud map is included because this task validates an input contract rather than a physical flow field. The relevant evidence is the raw per-case table in `pre_fix_results.table.md` and `results.table.md`, backed by the JSON rows and SHA256 hashes.

## 5. Limitations and notes

- The range tolerance remains `1e-3` to preserve centered finite-difference perturbations at hard zero/one boundaries; the standard was not relaxed.
- Dense non-contiguous strided views remain valid. Sparse, nested, meta, quantized, complex, boolean, and integer inputs are rejected before geometry selection.
- The change is local to the public `band_plan` entry point. It does not claim that a semantically wrong but well-formed precomputed `BandPlan` can be detected without provenance.
- No remote compute was used. All tests are CPU microcases.

## 6. Error judgment

- Invalid-input contract: 16/16 fixed cases meet the declared exception type and message fragment; the pre-fix implementation met 0/16.
- Valid-control preservation: all nine plan/forward/sampled/objective/gradient hashes match the pre-fix baseline exactly.
- Gradient check: maximum relative AD/FD error is `3.0891111474036193e-09`, below the predeclared `1e-6` gate and below 3%.
- No experimental or reference `C_T` value is used in this task, so no SUBOFF engineering-accuracy claim is made. The result is limited to input trustworthiness and preservation of existing numerical behavior.

Independent review is pending.

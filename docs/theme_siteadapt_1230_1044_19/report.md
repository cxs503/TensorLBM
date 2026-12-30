# DONE — implementation complete, pending independent verification — BF16 out-alias gate rejects 6/6 cases

## Task and scope

`theme-siteadapt-1230-1044-19` fixes a silent-corruption path in
`bf16_mm_fp64_out`: an FP64 output can share storage with a BF16 input through
a PyTorch dtype view.  The previous implementation cleared the output before
reading the inputs, so an exact alias returned an all-zero matrix.

This is a numerical API correctness fix for the BF16/FP64 reference operator.
It protects the SUBOFF `C_T` evidence chain from contaminated reference values;
it does **not** claim a change to any physical `C_T` result or complete an
engineering acceptance.

## Method

The reproducer builds six aliases: input `A` or `X`, each with an exact,
shifted, or transposed dtype-view layout.  It snapshots both inputs and the
output by SHA-256 of their raw bytes, computes the non-aliased reference, then
calls the direct-output API.  The fixed contract requires `ValueError` before
any write.  Twelve legal cases cover four shapes and three K-chunk sizes and
require bitwise equality with `bf16_mm_fp64`.

The fix adds a conservative same-storage check before `out.zero_()`.

## Results

| quantity | before | after |
|---|---:|---:|
| exact `A` alias max absolute error | 5.36838150024414 | rejected before write |
| exact `X` alias max absolute error | 3.55005550384521 | rejected before write |
| maximum error across six alias cases | 6.61580657958984 | not applicable; outputs unchanged |
| alias cases failing closed | 0/6 | 6/6 |
| legal cases bitwise equal | 12/12 | 12/12 |
| maximum legal-path absolute error | 0 | 0 |

Raw evidence: `before.json` and `after.json`.  The before record is bound to
source commit `5811bfa2cf4ce16dd9ab8d00ab4d18124bb307cc` and operator SHA-256
`04af211586d3e98ce9b07a61d6547888b056aa1db299388b1a9e2b5b31004aad`; the after record is bound to
`5811bfa2cf4ce16dd9ab8d00ab4d18124bb307cc` and operator SHA-256
`99fd3f75dccd88dd17682598520515453c366da733fb3d8e44c143ecef0cd593`.

## Verification

```text
PYTHONPATH=$PWD/src pytest -q \
  tests/test_theme_siteadapt_1230_1044_19_bf16_out_alias.py \
  tests/test_theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py \
  tests/test_theme_siteadapt_1229_1646_02_bf16_fp64_benchmark.py \
  tests/test_theme_siteadapt_1229_2030_78_bf16_fp64_gemm_audit.py \
  tests/test_theme_siteadapt_1230_0141_74_bf16_gemm_equiv.py \
  tests/test_theme_siteadapt_1229_1835_87_bf16_fp64_equiv.py \
  tests/test_sme_bf16_gemm.py
0 exit code; 192 passed, 104 skipped
python3 tools/theme_siteadapt_1230_1044_19_bf16_out_alias.py --check --expect fixed --out docs/theme_siteadapt_1230_1044_19/after.json
0 exit code
```

The skipped cases require an optional compiled instruction-set kernel that is
unavailable in this environment; they are not counted as passes.  Full output
is in `pytest.txt`.

## Error judgment and limitations

There is no experimental or physical reference in this task, so the question
"is the error below 3%?" is not applicable.  The applicable criterion is the
predeclared API contract: 6/6 aliases rejected without mutation and 12/12 legal
outputs bitwise equal to the non-aliased operator; the measured legal-path
maximum absolute error is 0.

The storage check is conservative for tensors sharing one PyTorch storage.
Externally constructed overlapping allocations with distinct storage objects
were not evaluated.  No remote compute was used.  The executor is not an
independent verifier; engineering acceptance remains pending independent
review.

## Site-information gate

Every added or modified source, test, tool, and evidence file scanned with the
strict gate returned `[]`; see `site_gate.json`.

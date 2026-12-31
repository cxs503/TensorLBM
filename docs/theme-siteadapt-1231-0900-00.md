# Task: MRT/Cumulant GEMM Forward Consistency Verification

## Task Key
`theme-siteadapt-1231-0900-00`

## Theme
SITE_ADAPT (Deep Supercomputer Application Adaptation)

## Topic
T06 - MRT/Cumulant GEMM Forward Verification

## Description
The GEMM-based collision kernels (`collide_mrt_gemm`, `collide_cumulant_gemm`) in `tensorlbm.gemm_collision` are optimized paths for native CPU execution. While gradient equivalence was tested in `test_ad_mrt_cumulant_gemm_m35967.py`, **forward numerical consistency** against the eager implementations (`collide_mrt3d`, `collide_cumulant_d3q19`) has not been rigorously verified for D3Q19.

This task implements a forward consistency test that:
1. Generates random positive population tensors `f` (D3Q19).
2. Runs both GEMM and eager kernels with identical `tau` and rates.
3. Compares results with `torch.testing.assert_close` (rtol=1e-6 for FP32, rtol=1e-12 for FP64).
4. Verifies gradient equivalence (rtol=1e-6).

## Why This Matters
MRT and Cumulant collision models are critical for turbulence and complex flow simulations in SUBOFF production runs. The GEMM path is the fast execution route. Any numerical drift between GEMM and eager paths could silently degrade solution accuracy. Independent verification ensures the GEMM path is a drop-in replacement.

## Sources Checked for Duplication
- `CLAIMS.jsonl`: No recent SITE_ADAPT tasks covering MRT/Cumulant GEMM forward consistency.
- Recent commits: m37364 (T10 GEMM consistency audit) focused on BGK.
- Existing tests: `test_ad_mrt_cumulant_gemm_m35967.py` covers gradients only, not forward values.

## Acceptance Criteria
- pytest passes with 0 failures/skips.
- Forward relative error ≤ 1e-6 (FP32) / ≤ 1e-12 (FP64).
- Gradient relative error ≤ 1e-6.
- `site_gate` scan returns `[]` (no site/platform info leakage).

## Budget
- 0 remote jobs (container-only micro-benchmark).
- Wall clock < 5 minutes.

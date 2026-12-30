DONE — BandPlan payload gate rejects 18/18 invalid cases; 221 tests pass

# Precomputed BandPlan numerical payload contract

## Task registration

- Task key: `theme-adapp-1229-2327-10`
- Topic: T03-supplement (precomputed BandPlan numerical payload contract)
- Title: 加固可微 GEMM 步预计算 BandPlan 数值合同：复现 NaN/Inf/越界/不互补权重被接受，拒绝全部非法载荷并保持合法计划前向与 AD/FD 不变
- Acceptance: 当前 main 确定性复现 18/18 类非法 BandPlan 载荷被接受（覆盖 w_bb/s_bb/s_shift 的 NaN/±Inf/越界、不互补及 full 计划）；修复后 18/18 fail-closed；合法 mix/full 计划 auto/precomputed 前向与 weight 梯度逐位一致且 FP64 AD/FD<=1e-6；pytest>=24 通过；一键 JSON --check PASS；全部新增文件 site_gate=[]

## 1. Case introduction

The differentiable D3Q19 GEMM step accepts a precomputed `BandPlan` so callers can reuse soft-solid geometry metadata. The plan carries fluid and solid weights for the bounce-back band and shifted solid weights for the post-stream mix. Existing validation checked metadata but not the numerical payload, allowing NaN/Infinity, out-of-range weights, and non-complementary fluid/solid weights to change the physics silently.

| parameter | value |
|---|---|
| lattice | D3Q19 |
| grid | 4 x 4 x 4 |
| dtype | float64 |
| relaxation time tau | 0.8 |
| mix geometry | solid weight 0.4 on the interior 2 x 2 x 2 box |
| full geometry | solid weight 1.0 at one corner cell |
| centered-FD step | 1e-6 |
| AD/FD relative-error limit | 1e-6 |
| weight range tolerance | 1e-3 |

## 2. Method

1. Capture the pre-fix behavior on base commit `d7ba4e576` with 18 predeclared invalid payloads: NaN, positive/negative infinity, values below/above the physical range, non-complementary `w_bb`/`s_bb`, and a full-plan NaN case.
2. Add local validation in `_validate_band_plan`: finite values, `[0, 1]` within the existing numerical-tolerance policy, `w_bb + s_bb = 1` within tolerance, and the same finite/range contract for every `s_shift[q]`.
3. Re-run the identical 18 cases and require fail-closed `ValueError` contracts.
4. Check valid mix/full plans against `band="auto"`: output, probe objective, and weight gradient must be bitwise identical.
5. Check a scalar solid-scale direction against centered finite differences for both valid plan types.

## 3. Calculation results

| metric | pre-fix | fixed |
|---|---:|---:|
| invalid payloads accepted | 18/18 | 0/18 |
| expected fail-closed contracts | 0/18 | 18/18 |
| valid forward bitwise | true | true |
| valid gradient bitwise | true | true |
| maximum AD/FD relative error | 5.111993749978e-09 | 5.111993749978e-09 |

| valid plan | AD/FD relative error | limit | pass |
|---|---:|---:|---:|
| full | 5.111993749978e-09 | 1.0e-06 | True |
| mix | 3.237408068350e-09 | 1.0e-06 | True |

### Test evidence

| command | exit code | result |
|---|---:|---|
| `PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2327_10_band_plan_payload.py --check` | 0 | {"pass": true, "problems": [], "summary": {"ad_fd_limit": 1e-06, "invalid_accepted": 0, "invalid_contract_pass": 18, "invalid_total": 18, "max_ad_fd_relative_error": 5.111993749977755e-09, "pass": true, "valid_cases": 2, "valid_finite": true, "valid_forward_bitwise": true, "valid_gradient_bitwise": true}} |
| `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1229_2327_10_band_plan_payload.py` | 0 | 29 passed, 1 warning in 4.76s |
| `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_differentiable_step_equivalence.py tests/test_stream_autograd.py` | 0 | 54 passed, 1 warning in 91.48s (0:01:31) |
| `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1229_2041_84_band_plan_contract.py tests/test_gemm_step.py tests/test_theme_adapp_1229_2015_66_fluid_weight_contract.py` | 0 | 91 passed, 1 warning in 8.94s |
| `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_suboff_ad.py tests/test_theme_adapp_1229_2204_51_full_vjp_fd.py` | 0 | 47 passed, 1 warning in 111.43s (0:01:51) |

Total: **221 passed** across the new and related suites; no failures or skips.

## 4. Figures

No field map or convergence curve is included because this task is a numerical-contract audit, not a new flow simulation. The relevant visual evidence is the accepted/rejected payload table and the bitwise valid-control comparison in `results.table.md`.

## 5. Notes and limitations

- The fix validates internal BandPlan numerical invariants. It does not prove that a manually supplied plan was derived from the exact `weight` field passed in the same call; that stronger provenance check is outside this task.
- The accepted range and complement tolerance are both `1e-3`, preserving small centered-FD perturbations at hard zero/one boundaries.
- Validation scans only band payload tensors, not the full population field. No performance claim is made because this change was not benchmarked as a performance optimization.
- The pytest warnings are existing collection/deprecation warnings; they do not affect the reported pass counts.

## 6. Error judgment

- Maximum valid-control AD/FD relative error is **5.111993749978e-09**, below the predeclared `1e-6` limit and therefore **<3%: yes**.
- Invalid-payload rejection is **18/18 after the fix**, versus **18/18 accepted before the fix**.
- No experimental reference is used, so no experimental-error percentage is claimed.
- Independent review is pending; the executor does not self-approve.

## Deduplication

Checked all AD_APP entries in the claims ledger, the latest 60 claims, the worktree latest 30 commits, `git log --all` for BandPlan-related work, and the open GitHub pull-request list. Existing BandPlan work covers metadata/shape compatibility; no existing task covers numerical payload finiteness, range, or complementarity.

## Resource consumption

- Wall clock from claim registration to numerical verification: about 14 minutes.
- Tool calls through numerical verification: 95.
- Remote jobs: none. GPU jobs: none.
- Reported pytest durations: 4.76 s, 8.94 s, 91.48 s, and 111.43 s for the four batches.

## Completion status

**已实测** for the 18-case reproduction, fix, valid controls, and 221 related tests. **待独立复核**.

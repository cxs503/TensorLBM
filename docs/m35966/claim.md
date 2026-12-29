# Task: Add unit tests for adaptive_prism.py

## Task Key
theme-siteadapt-1229-1527-19

## Theme
SITE_ADAPT

## Topic
T03-adaptive-prism-tests

## Title
为 adaptive_prism.py 新增单元测试：验证 y+ 分层生成、法向计算与边界条件

## Acceptance Criteria
- 新增 pytest ≥ 10 通过
- 验证 y+ 分层单调性
- 验证法向归一化
- 验证 u_tau=0 保护
- 验证层数限制
- 一键 --check 可复现

## Rationale
The `adaptive_prism.py` module provides an adaptive prism-layer generator for LBM simulations, which is critical for near-wall resolution in high-Reynolds-number flows. However, it lacks unit tests to verify its correctness. This task adds comprehensive unit tests to ensure the module behaves as expected under various conditions.

## Sources Checked
- `/root/tp-agent/work/m35966/src/tensorlbm/adaptive_prism.py`
- `/root/tp-agent/work/m35966/tests/test_adaptive_refinement.py` (for style reference)
- `/root/tp-agent/themes/CLAIMS.jsonl` (to avoid duplicates)

## Budget
- Wall clock: ≤ 1 hour
- Remote compute: Not required (unit tests run locally)
- GPU: Not required

## Execution Plan
1. Create `tests/test_adaptive_prism.py` with comprehensive unit tests.
2. Run the tests and verify they pass.
3. Commit the changes.

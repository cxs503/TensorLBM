# Task: T10 残余 — 修复已合并 gemm_vs_eager 测试模块的 import 缺陷

## 具体任务
修复已合并的测试模块 `tests/test_theme-siteadapt-1231-0512-21_gemm_vs_eager_consistency.py` 中的 import 缺陷：该模块使用 `from tensorlbm import gemm_collision`，但 `gemm_collision` 未导出在 `tensorlbm/__init__.py` 的 `__all__` 中。这导致该模块在隔离临时目录（subprocess 复现）中 import 失败（rc=2, ImportError）。

## 为什么值得做
- 已合并的 T10 gemm-vs-eager 测试是 SUBOFF GEMM 快速路径数值可靠性的关键 CI 门
- 该测试因 import 缺陷无法在隔离环境复现，等于该 CI 门形同虚设
- 修复后该测试成为可独立验证的 CI 门，支撑「SUBOFF GEMM 快速路径数值可靠性」工程指标

## 去重检查
- CLAIMS.jsonl：无重复（搜索 gemm_collision import / published module green / gemm_vs_eager green）
- 仓内近 30 条提交：无相关修复
- 未合并 PR：无相关 PR

## 验收
1. `gemm_collision` 加入 `tensorlbm/__all__`
2. `test_theme-siteadapt-1231-0512-21_gemm_vs_eager_consistency.py` 在隔离临时目录 subprocess 跑通 rc=0
3. `test_theme-siteadapt-1231-1057-30_gemm_vs_eager_regimes.py::test_published_module_is_green_on_current_main` 通过
4. 新增/改动文件 site_gate 自检 []

## 预算
- 容器内修改 + 测试，无需远端算力
- 墙钟 < 5 min

# T16 GEMM 接进 SUBOFF 生产快速路径

## 具体任务
把 `suboff_fast_cpu.step()` 的两个碰撞乘积经 `gemm_step._mm`，保留开关、默认行为不变；数值一致性对照（同格子同步数 C_T 差 ≤1e-10）+ 容器 micro 计时表。

## 为什么值得做
GEMM 路径是 SUBOFF 生产快速路径的核心，但专项 H8 车道实测发现共享节点上 A/B on/off 性能波动 0.88–0.99，且随进程数不稳。需要验证快速路径确实经共性 GEMM 模块（`gemm_step._mm`），并建立容器级 micro 计时表与数值一致性基线，为后续性能优化提供可信参照。

## 去重说明
- 查了 `/root/tp-agent/themes/CLAIMS.jsonl` 最近 60 条，无 T16 相关登记。
- 查了 TensorLBM 仓内近 30 条提交，无 GEMM 路径一致性验证单。
- 查了未合并 PR（`GET https://api.github.com/repos/cxs503/TensorLBM/pulls?state=open&per_page=30`），无 T16 相关 PR。

## 验收
- 新增 `tests/test_theme_siteadapt_1231_0740_16_gemm_fastpath.py`。
- 容器内 L=12/16 Re=100 跑通。
- C_T 差 ≤1e-10。
- micro 计时表落盘 JSON。
- 全部新增文件 `site_gate=[]`。

## 预算
- 容器内 micro 基准 ≤10 s。
- 无远端作业。

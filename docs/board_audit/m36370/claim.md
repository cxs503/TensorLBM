# T08 CPU GEMM 吞吐 CI micro 基准

## 具体任务
在 TensorLBM 仓 `benchmarks/` 下新增 `theme_siteadapt_1229_2337_18_t08_micro.py`，实现一个 CI 友好的 CPU GEMM 吞吐 micro 基准：
- 覆盖 FP64 和 BF16 两种精度
- 覆盖 3 种矩阵尺寸（小/中/大）
- 单线程运行总耗时 ≤10 秒
- 输出 JSON 含 schema 版本、配置、环境、每行结果（精度、尺寸、GFLOP/s、相对误差）、摘要
- 附带 schema JSON 文件
- 附带 pytest 测试

## 为什么值得做
SITE_ADAPT 主题 T08 明确要求"给 CPU 性能基准加 CI 友好 micro 版本（≤10 s）+ 结果 json schema 与对照表，防回归"。现有 `benchmarks/t08_cpu_gemm_micro_history/` 是历史产物目录，不是可运行的基准脚本。本任务填补这一缺口。

## 去重检查
- 查了 `/root/tp-agent/themes/CLAIMS.jsonl` 最近 60 条：无 T08 相关登记
- 查了仓内 `benchmarks/` 目录：无 `t08_micro.py` 可运行脚本
- 查了 GitHub 未合并 PR：无重叠

## 验收
- 容器 CPU 1 线程跑通，≤10 s
- 输出 JSON 通过 schema 校验
- FP64/BF16 相对误差界写入结果
- pytest ≥12 通过

## 预算
- 容器内完成，无需远端算力
- 墙钟 ≤1 h

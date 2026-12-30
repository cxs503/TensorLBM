# CPU fast-path wall-clock deadline

- 任务键：`theme-siteadapt-1230-0207-89`
- 场景：`infra-for:suboff`
- 验收卡：`pending-card`（生产算例墙上时间与失败可观测性；不直接改变 C_T 偏差）
- 实现提交：`3ddc92637508`

## 1. 案例与问题

`tensorlbm.suboff_fast_cpu` 用 spawn 启动 P 个 worker，并通过队列等待全部 rank 报告。原实现只有进程退出码检查，没有墙钟截止：worker 在 barrier 或计算中挂死时，父进程会无限等待。该失败会浪费节点机时，且不会产生结构化失败记录。

本单使用微型算例 `L=4, P=2, steps=1`，并注入两种确定性挂死：全部 worker 睡眠、rank 0 报告后其余 worker 睡眠。

## 2. 方法

1. 在修改前用同一探针复现默认路径挂死，外层 1 s 看门狗终止整个进程组。
2. 新增 `SuboffFastConfig.max_wall` 与 CLI `--max-wall`；0 表示禁用，正数表示从驱动启动前开始的墙钟截止。
3. 截止到期后设置 `wall timeout`，终止并回收所有已启动 worker；必要时升级为 kill。
4. 失败路径不复制未完成的 dump；共享内存段在返回前关闭并 unlink。错误记录新增 `reported`、`dead`、`max_wall_s`、`wall_s`。
5. 用合法臂比较默认路径与 `max_wall=30` 路径：比较非计时 SRES 字段和 final dump 的逐位一致性。

## 3. 结果

| 探针 | 修改前外层等待 (s) | 修改后总等待 (s) | rc | nerr | active_children | 共享内存泄漏 |
|---|---:|---:|---:|---:|---:|---:|
| hang-all | 1.019 | 0.717 | 1 | 2 | 0 | 0 |
| hang-after-report | 1.020 | 0.749 | 1 | 1 | 0 | 0 |

- 两个修改后探针均返回 `error="wall timeout after 0.500 s"`。
- 合法臂非计时摘要一致：`True`。
- final dump：shape=`[19, 8, 8, 24]`，dtype=`float32`，逐位一致=`True`。
- 计时字段 `mlups, ms_min, ms_per_step, setup_s_max, wall_s` 不参与逐位比较，因为墙钟计时天然随运行变化。

## 4. 测试与证据

- 新增测试：`23 passed`，见 `docs/evidence/theme-siteadapt-1230-0207-89/pytest_new.txt`。
- 既有 CPU 快速路径测试：`11 passed`，见 `docs/evidence/theme-siteadapt-1230-0207-89/pytest_existing.txt`。
- 一键探针复算：`python3 tools/theme-siteadapt-1230-0207-89_timeout_probe.py --output <report.json> --check`。
- 原始前后证据：`docs/evidence/theme-siteadapt-1230-0207-89/before.json`、`after.json`。
- 所有新增/修改文件 `site_gate=[]`。

## 5. 注意点与适用范围

- 默认 `max_wall=0` 保持旧行为，便于兼容既有生产调用。
- 本单只处理单节点 CPU 多进程驱动；不改变分布式节点间通信、LBM 核或物理模型。
- 共享内存清理覆盖正常返回和墙钟超时；进程启动本身抛出异常时的清理未作为本单验收项。
- 未申请远端机时，未进行真实大规模 SUBOFF 生产跑批。
- 本单为基础设施缺陷修复，不生成场量云图；结果图与物理比较曲线不适用。

## 6. 误差判定与结论

本单没有物理参考值，C_T 或解析解误差判定不适用，因此不能回答“是否 <3%”。基础设施验收项均满足：两个挂死探针在 5 s 内返回、worker 全部回收、共享内存零泄漏、合法臂非计时结果与 final dump 逐位一致。执行者不自批工程可用，待独立复核。

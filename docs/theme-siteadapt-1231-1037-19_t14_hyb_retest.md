# T14 整机混合算力示范（快批复测）：不钉节点复测脚本 + 三列账模板

任务 key: `theme-siteadapt-1231-1037-19` · 仓: TensorLBM · 生成: 2026-12-31T11:32:25+00:00

## 1 背景与欠账
- 主题板 T14：「写不钉节点的复测脚本 + 容器冒烟 + 三列账模板；大算例运行由协调官派」。
- 欠账：HYB-SCALE1 快批复测两次被缰绳杀、未完成（`benchmarks/hyb_scale_fastbatch_history/benchmark_case.json`：
  "Independent hardware replay is outstanding"）。快批优势（有效效率 0.3680 vs 慢批 0.3343，medium 档）
  至今没有独立快批复测支撑。
- 本单交付：复测脚本（不钉节点 + 节点类别自判 + checkpoint 续跑 + 三列账 + arch 字段）+ 容器冒烟 +
  **首个独立快批复测读数**（远端单作业，落快批节点）+ 结构回归测试。
  大算例（多域整机编排）仍由协调官经既有 `examples/hybrid_compute_demo/hyb_scale_run.sh` 派发；
  本脚本的 item 清单与记账口径与其一致，可直接作为复测的记账层。

## 2 三列账定义（与 `examples/hybrid_compute_demo/analyze_scale.py` 完全一致）
| 列 | 定义 |
|---|---|
| utilisation | busy domain-seconds / allocated domain-seconds；busy = item 进程 CPU 时间（子进程用 wait4/RUSAGE_CHILDREN 口径），allocated = domains × cores × window |
| effective efficiency | (T_serial_list / wall) / domains；T_serial_list = 同一清单在单域上的成本 |
| waste | domains × wall − T_serial_list（domain-seconds，超出单域理想的部分） |

标定（slot probe）只当分母；禁矩阵乘填空、禁峰值相加；快/慢批读数不可混比（节点类别自判 + arch 一起写入结果 json）。

## 3 用法
### 容器冒烟
```
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1231-1037-19_t14_hyb_retest.py \
    --out work/t14_retest --items micro --threads 4
```
### 远端复测（协调官派大算例时）
- 提交形态 ≤ 整机独占：脚本无节点指定参数，cores 自动取 min(threads, 作业亲和核数)；调度器落点，不钉节点。
- 作业脚本开头自判节点类别（`tools/siteadapt_node_class.py`），结果写进输出 json 的 `node_class`
  （fast/slow 通用标签）+ `arch`（指令集族），零站点信息。
- checkpoint 续跑：每完成一项落盘 `checkpoint.json`；被缰绳杀后同 `--out` 重跑即从断点续，
  已完成项不重跑（续跑项摘要与 checkpoint 逐位一致，见测试 `test_checkpoint_resume_bit_identical`）。

## 4 结果（程序化注入，零手抄）
### 4.1 容器冒烟（loongarch64，1062 GB，affinity=128，cores=4）
- `arch=loongarch64`，`node_class=slow`（MemTotal=1062.0 GB 十进制）
- **口径警示**：容器是 loongarch64 编辑/冒烟环境，**不是**超算的 aarch64 慢批；其 `node_class=slow`
  是纯内存启发式（≥560 GB→slow）的副产物，不得当作超算慢批读数，也不得与 4.2 的快批读数做「快/慢批」对比
  （架构不同，混淆变量）。本读数只验证脚本与记账口径在容器内端到端可跑。

| item | wall_s | cpu_s | 备注 |
|---|---|---|---|
| suboff_L24_P1_s100 | 10.587 | 29.317 | ms/step=60.641, mlups=5.937, finite=True |
| gemm_fp64_1024 | 16.121 | 16.048 | gflops=6.661 |

三列账（domains=1, cores=4, window=30.372 s）:

| utilisation | 0.3734 |
| effective efficiency | 0.8793 |
| waste (domain-s) | 3.6648 |
| busy (domain-s) | 45.3643 |
| allocated (domain-s) | 121.4885 |
| T_serial (s) | 26.7073 |
| window (s) | 30.3721 |

### 4.2 远端快批复测（首个独立快批读数；aarch64，525 GB，affinity=592，cores=8）
- 作业: job_id=`ts37423_t14_1`，申请 16 cpus / 100GB（≤ 整机独占），timeout=900 s，rc=0，waited_s=91.1，wall_s=127.7
- `arch=aarch64`，`node_class=fast`（MemTotal=525.3 GB 十进制，阈值 560 GB）

| item | wall_s | cpu_s | 备注 |
|---|---|---|---|
| suboff_L24_P1_s100 | 14.862 | 20.002 | ms/step=21.876, mlups=16.457, finite=True |
| gemm_fp64_1024 | 3.083 | 3.055 | gflops=34.826 |

三列账（domains=1, cores=8, window=30.130 s）:

| utilisation | 0.0957 |
| effective efficiency | 0.5956 |
| waste (domain-s) | 12.1844 |
| busy (domain-s) | 23.0569 |
| allocated (domain-s) | 241.0381 |
| T_serial (s) | 17.9453 |
| window (s) | 30.1298 |

### 4.3 同清单跨环境对照（**仅记录，非快/慢批结论**）
| 量 | 容器 loongarch64 | 远端 aarch64 快批 | 比值 |
|---|---|---|---|
| suboff ms/step | 60.641 | 21.876 | 2.77× |
| gemm GFLOP/s | 6.661 | 34.826 | 5.23× |

架构不同（loongarch64 vs aarch64），比值含架构混淆，**不构成**快/慢批优势主张；
快/慢批优势主张需同架构（aarch64）慢批节点的同清单复测，留给协调官派发。

## 5 三列账模板（结果 json schema）
```json
{
  "schema": "tensorlbm.siteadapt.t14-hyb-retest/1",
  "arch": "<instruction-set family, e.g. aarch64>",
  "node_class": "fast|slow",
  "node_class_record": {"node_class": "...", "mem_total_kb": 0, "threshold_kb": 0, "rule": "..."},
  "affinity_cpus": 0,
  "cores": 0,
  "domains": 1,
  "items": [{"id": "...", "type": "suboff|gemm", "cls": "...", "params": {}}],
  "item_summaries": [{"id": "...", "wall_s": 0.0, "cpu_s": 0.0}],
  "ledger": {
    "utilisation": 0.0,
    "effective_efficiency": 0.0,
    "waste_domain_s": 0.0,
    "busy_domain_s": 0.0,
    "allocated_domain_s": 0.0,
    "t_serial_s": 0.0,
    "window_s": 0.0,
    "domains": 1,
    "cores": 0
  },
  "resumed_from_checkpoint": false
}
```

## 6 测试与验证
- `PYTHONPATH=src:tools:benchmarks pytest tests/test_theme-siteadapt-1231-1037-19_t14_hyb_retest.py -v`
  → 9 passed（三列账定义对拍 ×3、item 有限性 ×2、checkpoint 续跑逐位一致、清单失配重置、
  无节点钉定结构门、输出 schema/node_class/arch）。
- 结论口径：偏差 + 参考资格说明；本单交付首个独立快批复测读数（微清单）与记账层，
  **不宣称**快/慢批优势复测完成（同架构慢批对照未跑），工程验收留给异模型验证单。

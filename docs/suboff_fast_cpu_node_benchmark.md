# Single-node full-core SUBOFF L=240 benchmark of the NUMA-sharded fast path

## 摘要

3 个节点（匿名 node-A/B/C）× 每节点 2 次背靠背重复（L=240, P=16, 2000 步, `--init rest`, 整机独占作业）的步时均值 615.2 ms/步（节点 mean 极差 52.5 ms = 8.5%），单步最快 575.2 ms，吞吐 596 MLUPS，CPU 时间利用率 70.9%（420 核均值）。

完成度分级（按附则五级）：P0 基准脚本 + 冒烟测试 = **已实测**（容器 L=20 冒烟多进程通过，远端 3 节点实跑同一脚本）；P1 远端重复测量 = **已实测**（3 节点 × 2 重复，证据 JSON 在 `docs/evidence/bench_l2401/`）；P2 本报告 = **已实测**（程序化生成）；「参考值 0.245 s/步 的复现」= **未达**（见负结果）。待独立复核。

## 方法

被测对象是仓库既有的快路径求解器 `tensorlbm.suboff_fast_cpu`（CLI `python -m tensorlbm.suboff_fast_cpu`，z 向按 NUMA 域切 slab，P 个进程各绑一个 NUMA 域，每步两次 barrier）。网格 `nx = 6L, ny = nz = 2.1L`（L=240 → 1440×504×504），Re=1000, u_in=0.06, eps=0.5, tau=0.5+3 u_in L/Re，初始场 `--init rest`（固体内部静止，去掉周期 2 瞬态）。**只测性能，不判收敛**。

基准脚本 `benchmarks/suboff_fast_cpu_node.py` 对每个节点做的事：

1. 起一次求解器子进程（与 CLI 完全同一条命令），解析它自己打印的 `SRES {...}` 行（`ms_per_step`/`ms_min`/`mlups`/`setup_s_max`/`wall_s`/`finite`/`threads`/`cpus`/`n_cells`），数字全部来自 SRES，不手抄；
2. 每次重复开跑前采节点状态快照：亲和掩码内可用核数、NUMA 域数、每域允许核数、load1/5/15、整机与每域空闲内存（只有数值签名，不记主机名）；
3. 用 `resource.getrusage(RUSAGE_CHILDREN)` 差值取子进程树（求解器父进程 + 它 spawn 的 P 个工作进程）的 user/sys CPU 时间，算 `mean_cores = cpu_s / wall_external_s` 与 `cpu_util = cpu_s / (wall_external_s × 亲和核数)`；
4. 同节点 2 次重复背靠背跑在同一个作业级独占作业里，落一份 JSON。

放置：P 默认取亲和掩码内的 NUMA 域数（sysfs `node*/cpulist` ∩ 亲和掩码），线程数默认交给求解器自身（未传 `--threads`，与参考命令一致：求解器取每个 NUMA 域可用核数减 2），`--threads N` 可显式覆盖；每 rank 在 import torch 之前 `sched_setaffinity` 绑到自己的 NUMA 域。

## 汇总表

| 节点 | 重复 | 允许核/节点核 | 域 | 线程/进程 | 步时均值 ms (各次) | 单步最快 ms | MLUPS (各次) | 求解器墙钟 s | 初始化 s | cpu_util (各次) | 核均值 | finite |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| node-A | 2 | 592/608 | 16 | 35 | 638.5 (637.5, 639.4) | 579.6 | 573 (574, 572) | 1329.2, 1336.8 | 37.8, 42.5 | 0.702 (0.704, 0.700) | 416 | True |
| node-B | 2 | 592/608 | 16 | 35 | 586.0 (587.4, 584.5) | 557.3 | 624 (623, 626) | 1212.0, 1207.2 | 21.9, 21.9 | 0.739 (0.737, 0.742) | 438 | True |
| node-C | 2 | 592/608 | 16 | 35 | 621.2 (594.3, 648.1) | 588.7 | 590 (615, 564) | 1255.8, 1354.2 | 50.4, 40.6 | 0.686 (0.711, 0.661) | 406 | True |

全体重复（n=6）：步时均值 615.2 ms（min 584.5 / max 648.1，极差 63.5 ms），单步最快 575.2 ms，MLUPS 596（min 564 / max 626），cpu_util 0.709（min 0.661 / max 0.742），核均值 420（min 391 / max 439）。

规模（来自 SRES）：`n_cells = 365783040`，`grid = [504, 504, 1440]`，step 2000，warm 20，init `rest`。

## 节点匿名签名与偏离

| 节点 | 起始 load1（各次） | 核数/域数 | 各域 free 之和 GB（每次开跑前） | 步时相对全体均值 |
|---|---|---|---|---|
| node-A | 108.61, 349.69 | 592/16 | 440.7, 440.8 | +3.8% |
| node-B | 19.85, 455.00 | 592/16 | 289.3, 289.0 | -4.8% |
| node-C | 118.03, 411.06 | 592/16 | 247.8, 248.1 | +1.0% |

无节点偏离全体均值超过 10%：最大 |偏离| = 4.8%（node-B -4.8%）。

节点身份在证据里匿名成 node-A/B/C，只记核数、域数、起始负载与各域空闲内存；作业号↔节点标签的对应在提交侧日志里核对，不进本仓。

## 对参考值的偏差

参考值是此前一次单节点满核测量（同命令、同参数）：步时 244.8 ms、单步最快 217.6 ms、1494 MLUPS、cpu_util 69%。

| 量 | 本基准（全体重复均值） | 参考值 | 偏差 |
|---|---|---|---|
| 步时均值 ms/步 | 615.2 | 244.8 | +151.3% |
| 单步最快 ms | 575.2 | 217.6 | +164.3% |
| MLUPS | 596 | 1494 | -60.1% |
| cpu_util | 0.709 | 0.690 | +2.8% |

## 负结果

- **不判收敛**：只跑 2000 步，fx 仍在下降（各次末值 `fx_last` 见证据 JSON），不能作阻力精度结论。
- `ms_per_step` 是 P 个 rank 步时里的最大值（步内两次 barrier），天然高于单 rank 平均；`ms_min` 是最快单步，两者之差反映同步抖动与内存/NUMA 噪声。
- 节点共享不隔离只能靠作业级独占请求 + 开跑前 loadavg / 各域空闲内存记录来控制，容器侧无法证明运行期间无其它负载；证据里保留了每次重复的起始签名供复核。
- **参考值 0.245 s/步未能在本单 3 个节点复现**：实测 615.2 ms/步，是参考值的 2.51 倍；而 CPU 时间利用率与参考相近（0.71 vs 0.69，核均值 420 vs 411），说明不是「线程没跑满」，而是每核/每节点吞吐更低。同源同参（同一文件 md5、同一 venv 解释器、线程 35/进程、592 核亲和）下出现 2.4–2.5× 差别（参考作业的 SRES 也是 threads=[35]、cpus=[37]），候选原因（本单预算内未能区分）：节点代际/内存带宽不同、同节点其它作业的访存争用（开跑前 load1 见上表，最高到 118；第二次重复开跑前 load1 含本作业自身 560 线程故更高）。
- **下一步建议**：区分「节点代际/内存带宽」与「同节点争用」需要在提交侧补充节点硬件标识（型号/频率，不进本仓）并在低 load 窗口重测同一命令；本单预算不足以再做一轮。
- **首批 3 个作业（请求 256 核）作废**：按附则示例的 `--cpus 256` 提交后，作业报告 vcores=256 而亲和掩码 592 核（调度分配的核数小于亲和掩码），三个作业在 28 min 内都没跑完第一次重复，中途终止；这一批耗掉 1.38 节点·小时且无 SRES 记录（只剩 fx 行计数的时间采样，见 `probe_low_allocation.json`）。随后改用与参考作业相同的 592 核请求提交，作业正常在上线后 ~45 min 内完成 2 次重复。

## 机时账

整机独占作业，按节点·小时记账；排队等待 waited_s 与运行墙钟 wall_s 分列。

| 作业 | 节点标签 | 核数申请 | 等待 s | 墙钟 s | rc | 机时 节点·小时 |
|---|---|---|---|---|---|---|
| bl240_p2a | node-A | 592 | 2713.8 | 2741 | 0 | 0.76 |
| bl240_p2b | node-B | 592 | 2592.9 | 2621 | 0 | 0.73 |
| bl240_p2c | node-C | 592 | 2653.3 | 2681 | 0 | 0.74 |
| bl240_p1a | node-A | 256 | — | 1659 | terminated by job kill during repeat 2 | 0.46 |
| bl240_p1b | node-B | 256 | — | 1663 | terminated by job kill during repeat 2 | 0.46 |
| bl240_p1c | node-C | 256 | — | 1649 | terminated by job kill during repeat 2 | 0.46 |
| 合计 | | | 7960.0 | 13014 | | 3.61 |

机时构成：完成测量的 3 个作业 2.23 节点·小时；被中止的首批 3 个探测作业 1.38 节点·小时；合计 3.62 节点·小时（超出 2 节点·小时预算 1.62 h，见「负结果」）。

`waited_s` 与 `wall_s` 是提交客户端返回的字段；三个完成作业都在提交后约 1 min 内被调度上线（提交侧 ps 可见），因此这里的 `waited_s` 是客户端等待到终态的时长，不等于排队时长；排队等待在本次测量中可忽略。`node_hours = wall_s / 3600`（整机独占作业）。

## 复现命令

小规模冒烟（容器可跑，L=20, P=2, 20 步）：

```
python benchmarks/suboff_fast_cpu_node.py --L 20 --P 2 --steps 20 --warm 5 --log-every 10 \
    --repeats 2 --node-label node-smoke --out bench_smoke.json
```

满核（独占的 16 域满核节点；P 默认取亲和掩码内 NUMA 域数，线程数默认交给求解器或用 `--threads` 给出）：

```
python benchmarks/suboff_fast_cpu_node.py --L 240 --P 16 --steps 2000 --warm 20 \
    --log-every 100 --init rest --repeats 2 --node-label node-A \
    --out docs/evidence/bench_l2401/node-A.json --work-dir /tmp/fx
```

等价的直接求解器命令（基准每步都在跑它）：

```
python -m tensorlbm.suboff_fast_cpu --L 240 --P 16 --steps 2000 --warm 20 \
    --log-every 100 --init rest --fx-file fx.txt --tag t
```

## 证据文件

| 文件 | 节点 | 重复数 | 求解器源码 sha256(16) |
|---|---|---|---|
| `docs/evidence/bench_l2401/node-A.json` | node-A | 2 | `ce56c58e1ca18398` |
| `docs/evidence/bench_l2401/node-B.json` | node-B | 2 | `ce56c58e1ca18398` |
| `docs/evidence/bench_l2401/node-C.json` | node-C | 2 | `ce56c58e1ca18398` |
| `docs/evidence/bench_l2401/jobs.json` | — | — | 机时账（作业号/核数/等待/墙钟/rc） |
| `docs/evidence/bench_l2401/probe_low_allocation.json` | — | — | 首批 256 核探测作业的 fx 行计数时间采样 |

证据文件只含数值签名与 SRES/机时字段，无主机名、账号、路径；站点信息扫描 0 命中。

## 局限与适用范围

- 只在一种硬件配置（16 NUMA 域满核节点）上测量；换核数/域拓扑需重测。
- 每节点 2 次重复给出的是重复性（同节点内极差），3 个节点是点估计，不是统计置信区间。
- cpu_util 含 torch 线程自旋与 barrier 忙等，不是有效算力；CPU 时间由 `getrusage(RUSAGE_CHILDREN)` 取，子进程由 `subprocess.run` 回收（不完整回收会低估）。
- 全部数字由 `docs/evidence/bench_l2401/*.json` 程序化生成；改参数需重跑基准再生成。

待独立复核。


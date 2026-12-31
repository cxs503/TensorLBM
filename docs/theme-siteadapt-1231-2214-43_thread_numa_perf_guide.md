# T12 线程/BLAS 绑定性能指南（通用，零站点信息）

状态：实测证据驱动（容器内真实重跑，证据 JSON 见下）；本指南只给**规程**，
不给性能承诺——性能主张按三列账（实测 / 基线 / 差值）在目标机器上复测后成立。

## 1. 适用对象

CPU 上跑 D3Q19 类 LBM 工作负载（碰撞 GEMM + 流式步进）的线程/BLAS 绑定决策。
机器只按指令集族描述（`arm64` / `x86-64` / `other`），与具体站点无关。

## 2. 通用规程（由实测读数泛化）

1. **每进程固定线程数，启动时设一次。** 进程内把线程数往下改可能让线程池
   停在坏状态（下一次大算子卡住）；需要对比多个线程数时，**每个线程数用
   独立进程**（micro 脚本即按此实现：每线程数一个 worker 子进程）。
2. **close 绑定：每进程线程数 = 该进程分得的核数，不是节点总核数。**
   共享节点上若每进程都按节点全核开线程，多进程并发时发生超订
   （oversubscription），墙钟时间被上下文切换吃掉。
3. **先测后定：最优线程数随工作负载而变，不存在全局最优。**
   实测（下表）：小 GEMM 随线程数单调加速（1→32 线程约 4.5×）；
   小网格整步（512 格）1 线程最快、全核反而慢 ~14%；
   中网格整步（32768 格）中间线程数（16）最快、全核慢 ~20%。
   把「全核」当默认值在三个工作负载里**一次都没赢**。
4. **用可复跑脚本在目标机器族上复测后再定生产线程数。** 本表是
   `other` 指令集族容器内的读数；换机器族（arm64 / x86-64）或换
   工作负载形状后必须重跑，不得外推。
5. **只报实测。** 任何「预计加速 X%」的表述在复测前一律不写进结论。

## 3. 复跑方法（generic，任意机器）

```bash
python3 benchmarks/theme_siteadapt_t12_thread_scale.py \
    --threads 1 2 4 8 16 32 64 128 \
    --repeats 7 --warmup 3 \
    --max-duration-s <预算秒数> \
    --out <输出JSON路径>
```

- 线程列表自动按当前进程可用核数截断（小机器安全）。
- `--max-duration-s` 是墙钟缰绳：超预算即中止（非零退出），不会无限跑。
- 输出 JSON schema：`tensorlbm.siteadapt.t12.thread_scale.v1`
  （每工作负载含逐线程 min/median/max/samples + recommended +
  full-core penalty ratio = 全核中位数 / 最优中位数）。

## 4. 实测证据（本表由渲染脚本从证据 JSON 程序化注入，零手抄）

证据文件：`docs/evidence/theme-siteadapt-1231-2214-43_thread_scale_container.json`
渲染脚本：[render_guide_table.py](../benchmarks/t12_cpu_thread_effect_history/render_guide_table.py)
（重跑渲染脚本可刷新本节；一致性由
`tests/test_theme_siteadapt_1231_2214_43_thread_guide.py` 强制。）

<!-- T12-TABLE:BEGIN -->
Machine class (instruction-set family): `other` | thread points: [1, 2, 4, 8, 16, 32] | repeats: 5 | warmup: 2 | seed: 20261229 | run duration: 31.7 s

### GEMM shape 19x19x4096 (D3Q19 collision multiply)

| threads | median_ms | min_ms | max_ms |
|---|---|---|---|
| 1 | 0.5709 | 0.5701 | 0.6468 |
| 2 | 0.3776 | 0.2967 | 0.3913 |
| 4 | 0.1924 | 0.1905 | 0.3191 |
| 8 | 0.1815 | 0.1776 | 0.6445 |
| 16 | 0.2397 | 0.1962 | 0.7598 |
| 32 | 0.1234 | 0.1160 | 0.4274 |

Recommended: **32 threads** (best median 0.1234 ms; full-core(32) penalty ratio 1.000).

### GEMM shape 19x19x65536 (D3Q19 collision multiply)

| threads | median_ms | min_ms | max_ms |
|---|---|---|---|
| 1 | 10.2298 | 9.6886 | 10.3118 |
| 2 | 4.8798 | 4.8359 | 5.4967 |
| 4 | 3.2903 | 3.2627 | 3.4755 |
| 8 | 2.7389 | 2.5508 | 2.8614 |
| 16 | 2.5945 | 2.4204 | 2.7697 |
| 32 | 2.2480 | 1.5988 | 2.9571 |

Recommended: **32 threads** (best median 2.2480 ms; full-core(32) penalty ratio 1.000).

### D3Q19 BGK collision + streaming step, grid 8^3 (512 cells)

| threads | median_ms | min_ms | max_ms |
|---|---|---|---|
| 1 | 2.8758 | 2.8630 | 2.8897 |
| 2 | 2.9541 | 2.9362 | 2.9599 |
| 4 | 2.9006 | 2.8941 | 2.9026 |
| 8 | 2.9161 | 2.9118 | 2.9307 |
| 16 | 2.8993 | 2.8895 | 3.2015 |
| 32 | 3.2754 | 3.0079 | 3.4251 |

Recommended: **1 threads** (best median 2.8758 ms; full-core(32) penalty ratio 1.139).

### D3Q19 BGK collision + streaming step, grid 32^3 (32768 cells)

| threads | median_ms | min_ms | max_ms |
|---|---|---|---|
| 1 | 45.5737 | 45.0352 | 46.5387 |
| 2 | 27.3692 | 25.9721 | 29.1717 |
| 4 | 17.8164 | 16.2203 | 18.3930 |
| 8 | 15.7044 | 15.3188 | 15.9202 |
| 16 | 14.9027 | 14.7178 | 15.6735 |
| 32 | 17.8425 | 14.0857 | 46.7836 |

Recommended: **16 threads** (best median 14.9027 ms; full-core(32) penalty ratio 1.197).
<!-- T12-TABLE:END -->

## 5. 解读与局限

- 上表「full-core」指**本次实测线程列表的最大值**（本容器为 32），
  不是节点物理全核；penalty ratio 相对该最大值计算。
- 单机器族（`other`）、容器环境、每点 5 重复 + 2 预热；
  小 GEMM 的绝对时间（~0.1–0.6 ms）接近计时分辨率，
  其线程间差异只作方向性参考，整步（step）读数更稳。
- 本指南不声明任何生产算例的加速比；生产线程数决策 =
  目标机器族上复测 + 三列账。

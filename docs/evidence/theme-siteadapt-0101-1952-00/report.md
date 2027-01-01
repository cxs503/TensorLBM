# T13 验证欠账：独立复核已合并 m38011 T13 轮子冒烟套件

task_key: theme-siteadapt-0101-1952-00 · repo: TensorLBM · scenario: infra-for:suboff
serves: pending-card —— SUBOFF 生产链在 CPU runner 上的 L0「代码可运行」门置信度

## ① 案例介绍（对象与背景）
被复核对象 = 已合并的 m38011（commit 0ff48dc34）T13 轮子冒烟套件
`benchmarks/theme-siteadapt-0101-1820-79_wheel_smoke.py`：12 项门
（5 import / 2 linalg / 3 gemm / 2 step），fail-closed 语义，用于在候选 torch
轮子上做生产前的 import/linalg/GEMM/单步冒烟。它是 SUBOFF 生产链在 CPU runner
上的 L0「代码可运行」前置门。

本单做三件独立验证（验证欠账，COMMON.md §2 第一优先）：
1. 复现性：本容器 torch 2.7.1 轮子复跑 12 项门，核对归档证据
   `docs/evidence/theme-siteadapt-0101-1820-79_wheel_smoke_container.json`
   的 11 pass / 1 skip / 0 fail。
2. 进程退出码契约（合并测试的缺口）：合并单测只断言 in-process `overall`
   状态，未验证 docstring 声明的进程退出码 pass=0 / fail=1 / harness-error=2
   —— 退出码才是 CI 门控的实际接口。
3. 零共享独立复算 3 项数值断言（不 import 套件 item 函数，自写测量/步逻辑，
   直接调用生产内核）。

## ② 怎么做的（方法与流程）
- 复现性：`PYTHONPATH=src python3 benchmarks/theme-siteadapt-0101-1820-79_wheel_smoke.py
  --out .../rerun_container.json --grid 16 --steps 10`。
- 退出码：`tools/theme-siteadapt-0101-1952-00_exitcode_driver.py --mode
  clean|fail|harness` 加载套件模块、按需注入 item 失败 / harness 异常，
  以 `main()` 返回值退出；`tests/test_theme-siteadapt-0101-1952-00_t13_exitcode.py`
  把它作为真实 subprocess 跑，断言 OS `returncode`。
- 独立复算：`tools/theme-siteadapt-0101-1952-00_independent_recompute.py`
  直接调用生产函数（`linalg_safe.inverse_f64`、`kernels.small_k_gemm.small_k_mm`、
  `kernels.sme_f64_gemm.portable_f64_mm`、`d3q19.{equilibrium3d,macroscopic3d,C}`），
  用本文件自写的 rel_inf / 残差 / BGK 单步逻辑测量；
  `tests/test_theme-siteadapt-0101-1952-00_t13_recompute.py` 以 subprocess 跑并断言容差。
- 工具链：容器 loongarch64 CPU，torch 2.7.1（仅 CPU），pytest。零远端
  （远端队列门关闭：PENDING_JOBS=459>200，不投远端）。

## ③ 计算结果（数字表，程序化注入零手抄）
| 量 | 本单独立值 | 套件归档值 | 容差 | 判定 |
|---|---|---|---|---|
| 复跑 n_pass/n_fail/n_skip | 11/0/1 | 11/0/1 | 一致 | 复现 |
| 复跑 node_class | slow | slow | — | 一致 |
| GEMM small_k rel_inf | 4.4598e-17 | 2.994e-18(Frobenius) | ≤1e-12 | 通过 |
| GEMM portable rel_inf | 4.4598e-17 | 2.994e-18(Frobenius) | ≤1e-12 | 通过 |
| inverse_f64 残差 max\|A@Ainv-I\| | 6.6613e-16 | 6.661e-16 | ≤1e-10 | 通过(逐位一致) |
| BGK 单步质量 rel 变化 | 2.2204e-16 | 2.220e-16 | ≤1e-12 | 通过(逐位一致) |
| 退出码 clean | 0 | (未测) | =0 | 通过 |
| 退出码 注入 fail | 1 | (未测) | =1 | 通过 |
| 退出码 注入 harness | 2 | (未测) | =2 | 通过 |

注：GEMM 两列口径不同（本单 rel_inf=∞范数，套件 Frobenius 范数），故数值不同，
但都远低于 1e-12；inverse 与 BGK 质量两列逐位一致，构成强交叉确认。

## ④ 结果图
纯后端/门控验证任务，无场量云图或物理比较曲线可画（对象是 import/linalg/GEMM/
单步守恒，非流场解）；数字表 + 退出码表即全部证据，故不附 png。

## ⑤ 注意点（坑/局限/适用范围）
- 退出码注入用与合并单测相同的 seam（monkeypatch `_linalg_inverse_item` /
  `run_suite`），验证的是「契约在真实进程里成立」，不是新缺陷复现。
- 独立复算与套件共用同一输入（同 seed/同矩阵构造）以便直接可比；独立性体现在
  测量与步逻辑自写、不 import 套件 item 函数。
- 仅容器 loongarch64 单轮子验证；其它指令集族/轮子未覆盖（需远端，门关闭）。
- 本单不改动套件与合并单测的任何断言；只新增文件。

## ⑥ 误差判定（关键量 vs 基准，逐项是否 <3%）
本单对象是数值门控（容差 1e-12/1e-10），非物理量对标，无 3% 物理基准适用：
- GEMM rel_inf 4.46e-17 ≪ 1e-12（相对容差偏差 ~1e-5 量级，远小于任何工程阈值）。
- inverse 残差 6.66e-16 ≪ 1e-10。
- BGK 质量守恒 2.22e-16 ≪ 1e-12。
- 退出码三路径 0/1/2 全部命中声明契约。
结论口径：偏差 + 参考资格说明 —— 三项数值断言与退出码契约在本容器轮子上
**独立复核一致**；工程验收（跨轮子/跨指令集族泛化）留给异模型验证单，
本单不自证「工程可用」。

## 测试证据
- 命令：`PYTHONPATH=src python3 -m pytest
  tests/test_theme-siteadapt-0101-1952-00_t13_exitcode.py
  tests/test_theme-siteadapt-0101-1952-00_t13_recompute.py
  tests/test_theme_siteadapt_0101_1820_79_wheel_smoke.py -q`
- 结果：15 passed（本单 5 + 合并 10），0 failed，0 skipped。
- 证据落盘：`docs/evidence/theme-siteadapt-0101-1952-00/{rerun_container.json,
  independent_recompute.json}`。
- site_gate 自检：6 个新增文件全部输出 `[]`。

## 完成度（五级如实）
- 复现性：已实测（rerun_container.json）。
- 退出码契约：已实测（subprocess returncode，4 项断言）。
- 独立数值复算：已实测（independent_recompute.json，all_ok=true）。
- 跨轮子/跨指令集族泛化：未做（远端门关闭，留异模型验证单）。
- 执行者不得自批：待独立复核。

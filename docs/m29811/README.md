# lbm-cavity-ghia-re100 · TensorAcademy 案例复算 R1（m29811）

顶盖驱动方腔 Re=100（+Re=400 验证臂）：TensorLBM D2Q9 MRT 对 Ghia, Ghia & Shin (1982)
J. Comput. Phys. 48:387-411 经典表（Table I/II，65x65 网格）的中线速度核验。

## 结论（预注册阈值判定）

**headline: FAIL**（Re=400 验证臂发散；Re=100 两臂全部 PASS）

| variant | 量 | 数值 | 参考 | 阈值 | 判定 |
|---|---|---|---|---|---|
| A_re100_W64 | u_centerline_max_dev | 0.828% | — | ≤3% | PASS |
| A_re100_W64 | u_min_rel | 2.346% | -0.2109 | ≤5% | PASS |
| A_re100_W64 | v_max_rel | 2.572% | 0.17527 | ≤5% | PASS |
| A_re100_W128 | u_centerline_max_dev | 0.595% | — | ≤3% | PASS |
| A_re100_W128 | u_min_rel | 1.886% | -0.2109 | ≤5% | PASS |
| A_re100_W128 | v_max_rel | 2.614% | 0.17527 | ≤5% | PASS |
| A_re400_W64 | u_centerline_max_dev | NaN（发散） | — | ≤5% | FAIL |
| A_re400_W64 | u_min_rel | NaN（发散） | -0.32726 | ≤8% | FAIL |

信息量（无预注册阈值）：Re=100 W64 u(0.5,0.5)=-0.21249（Ghia -0.20581，3.25%）、
v(0.5,0.5)=0.05616（Ghia 0.05454，2.96%）；W128 u(0.5,0.5)=-0.21062（2.34%）、
v(0.5,0.5)=0.05727（5.01%）。

Re=400 W64 失败模式：300000 步（=max_steps）未收敛，resid 自 290000 步起 NaN，
全场速度 NaN。tau=0.5288 贴近 LBM 稳定性下限 0.5，MRT 剪切模 1/tau=1.89 失稳。
honest-FAIL：不修求解器、不放宽容差、不挑工况。

## 提交与入口

- 规格 sourceCommit：`a471bed839f566e1389ff62f505a07e2fbcca006`
- 工作树 HEAD（实际求解器代码）：`2c044cf8af54903b61943f2138f2bb1aa5a1474b`
  —— **两者不等**。按任务令以工作树 HEAD 为准并如实记录。
- 入口 `xval/XVAL-LBM-CAVITY/run_shard.py` 在 HEAD 中已不存在（2026-12-03
  cavity-cpu-baseline-handoff 合并后 xval/ 重组）。处置：从 a471bed83 原样抽出
  runner 到 `runner/`（本目录内），仅改 `cavity_spec.py` 的 `REPO_ROOT` 与
  `party_a_tensorlbm.py` 的 `sys.path` 的 `parents` 索引（2→4）以适配新位置；
  **求解器代码（src/tensorlbm）零改动**。

## 命令

```sh
# 集群作业（>10min 走 cluster_queue，不指定节点；stage_dir 含 src/ + 参考 JSON + runner/）
cd artifacts/academy/lbm-cavity-ghia-re100/runner
python3 run_shard.py --index 1   # A_re100_W64   (cj7169)
python3 run_shard.py --index 0   # A_re100_W128  (cj7170)
python3 run_shard.py --index 3   # A_re400_W64   (cj7171)
# 本地分析（零手抄：全部数字来自 run-*.json 与 ghia_re5000_reference.json）
python3 analyze.py
python3 make_figures.py
```

## 工况矩阵（规格原文）

| variant | Re | W (lattice) | n_nodes | U_lid | tau | max_steps | resid_tol |
|---|---|---|---|---|---|---|---|
| A_re100_W64（校准臂） | 100 | 64 | 66 | 0.06 | 0.6152 | 150000 | 1e-6 |
| A_re100_W128（验证臂） | 100 | 128 | 130 | 0.06 | 0.7304 | 250000 | 1e-6 |
| A_re400_W64（验证臂） | 400 | 64 | 66 | 0.06 | 0.5288 | 300000 | 1e-6 |

tau = 0.5 + 3·U·W/Re（runner 内由 spec 推导，与规格一致）。

## 参考值（一手出处，零手抄）

Ghia, Ghia & Shin (1982) Table I/II 的机器转写
`benchmarks/verified/cavity/re5000/reference/ghia_re5000_reference.json`
（OCR 文本层 sha256 `3637ef9e...`，与规格 locator 一致）。
Re=100 锚点：u_min=-0.2109（Table I）、v_max=0.17527（Table II）、
u(0.5,0.5)=-0.20581、v(0.5,0.5)=0.05454。

## 预注册阈值（2026-12-03T08:10:00Z 注册，未修改）

| 量 | Re=100 | Re=400 |
|---|---|---|
| u_centerline_max_dev（Table I 17 点） | ≤0.03 | ≤0.05 |
| u_min_rel | ≤0.05 | ≤0.08 |
| v_max_rel | ≤0.05 | 未预注册（不评） |

## 工件

- `env.json` 环境（控制面 + 计算节点 + 作业号 + 开工三查）
- `run-<variant>.json` 三工况原始输出（runner runs/<tag>.json 的字节级拷贝）
- `metrics.json` 逐量对照 + 判定
- `curves/*.csv` 中线曲线（computed 与 reference 两列，# 头注明来源）
- `figures/*.png` 比较曲线图
- `log.txt` 过程日志

## 失败模式（如实记录）

- 提交不等：以工作树 HEAD 为准（见上）。
- 入口缺失：从 sourceCommit 抽出 runner（求解器零改动）。
- 开工三查中 knowledge_base 引擎离线、oss_solutions 无 SELECT 权限：如实记录，不阻塞。
- 若任一预注册量超差：honest-FAIL，不修求解器、不放宽容差、不挑工况。

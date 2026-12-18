# LBM-CYL-RE200-VIVSIM-DOI（R1）

2D 自由来流圆柱 Re=200 涡街：Cd_mean 与 Cl_peak 对标 haimingz/vivsim @ fb84b12
源码内嵌的 DOI 参考值（1.389 / 0.718，三篇 DOI 平均；口径 = 力记录后一半的
均值 / max|Cl|，对齐 OSS 源码 197-198 行）。

**R1 判定：PASS**（Cd_mean 误差 9.37%、Cl_peak 误差 14.66%，均 ≤15% 门限；
详见 verdict.json 的 notes——32 线程默认配置在 n330 上 step 500 NaN，
PASS 数字来自 4 线程位级可复现配置）。

## 一键复现

```bash
PYTHONPATH=src python3 benchmarks/LBM-CYL-RE200-VIVSIM-DOI/run.py \
    --D 16 --u 0.1 --threads 4 \
    --out runs/vivsim_re200_t4.json --series runs/vivsim_re200_t4.npz
```

（>10 min 计算走集群队列，不指定节点；4 线程在 n330 与本地 x86 位级一致。
32 线程默认配置在本链 tau=0.524 下失稳，勿用。）

## 文件

| 文件 | 作用 |
|---|---|
| case.json | 案例规格（机器入表，含参考值出处与核对记录） |
| run.py | 薄入口：复用 cross_validation 目录 vivsim_cylinder_re200 已移植链（参数透传） |
| postprocess.py | 从 run JSON 程序化生成 verdict.json 与报告图（零手抄） |
| build_report.py | 生成报告 JSON（数字全部注入自 run JSON） |
| post_report.sh | 登录并 POST 报告（凭据走环境变量） |
| verdict.json | R1 判定（PASS/FAIL + 误差 + 复现命令 + 工件 + notes） |
| figures/ | 报告图（力时程 vs 参考线；涡量场云图 step 2400） |

## 复用链

`benchmarks/cross_validation/vivsim_cylinder_re200/xval_vivsim_cylinder_re200.py`
（m17747 交付：D2Q9 MRT + far-field BC + 下游 sponge + 固体冻结/半步反弹 +
Ladd MEM 测力；本单为其加了可选 `--dump-field` 场快照开关，默认关闭，
11 条既有测试全过）。

## 参考值核对（步骤 0）

对照仓内钉住的 OSS 副本（board_audit m17747 证据目录的
flow_pass_cylinder.py）逐行核对：CD_REF=1.389、CL_REF=0.718（83-84 行），
口径 197-198 行——与设计值一致，无需修正。

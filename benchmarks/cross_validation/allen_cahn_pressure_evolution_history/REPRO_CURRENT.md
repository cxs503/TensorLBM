# repro_cmd — XVAL-LBM-PRESSURE-EVOLUTION-ALLENCAHN-PHASEFIELD (m29176 返修轮2)

## 主判据复现（全量：12 液滴算例 + Taylor-Green + 结构核验 P1-P14）

```bash
cd <TensorLBM 工作树>
PYTHONPATH=src python3 benchmarks/cross_validation/allen_cahn_pressure_evolution_history/run.py
```

- 资源：12 workers 并行，wall ≈ 360 s（12 核）；单核 ≈ 30 min。
- 输出：`artifacts/xval_m18194/{summary.json, run.log, oss_extract.json, fields.npz, fig1_laplace.png, fig2_fields.png, fig3_profiles.png, fig4_taylor_green.png, figures.json}`
- 机器可读判据：`summary.json` 的 `gates` 字段（G1-G4，预注册阈值见
  `benchmarks/cross_validation/allen_cahn_pressure_evolution_history/predeclared_m29176.json`）。
- 退出码：0 = 四门全 PASS；非 0 = 有门 FAIL（honest FAIL，不粉饰）。
- 可选参数：`--quick`（减步数冒烟）、`--workers N`、`--steps N`、`--grid N`。
- OSS 取证：若 `TCLB_ROOT`（默认 /tmp/TCLB）存在 `models/multiphase/d2q9_pf_pressureEvolution/`
  则 live 抽取；否则回退 sha256 锚定恢复（`oss_extract.json` 的 `oss_provenance` 字段标注来源）。

## 单元面

```bash
PYTHONPATH=src python3 -m pytest tests/test_phasefield_pf_pressure_evolution.py -q
# 7 passed（本次运行 37.5 s）
PYTHONPATH=src python3 -m pytest tests/test_phasefield_pf_pressure_evolution_walls.py -q
# 9 条：8 条 <115 s 通过；test_two_row_wall_band_keeps_the_normal_velocity_small 超本机工具时限，
# 已递交集群作业 cj6930 复核（m29176）。
```

## 登记裁判（L4）

`tensor_benchmark_cases` id=195-198（anchor_slug=XVAL-LBM-PRESSURE-EVOLUTION-ALLENCAHN-PHASEFIELD，
status=passed，tolerance 0.15/0.15/1e-10/0.15）。

## 历史路径

已发布报告中的命令对应[迁移前的固定 Git 版本](https://github.com/cxs503/TensorLBM/blob/e406ffdc2858807ccc24f4cda2ed537d86483cb1/scripts/xval_m18194_pf_pressure_evolution.py)。
当前工作树请从仓库根目录使用上面的案例入口。

[迁移前的复现记录](REPRO.md) 保留原始文档校验和。

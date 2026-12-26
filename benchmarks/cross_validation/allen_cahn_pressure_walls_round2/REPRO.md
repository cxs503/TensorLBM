# Allen–Cahn 压力演化壁面验证

从仓库根目录执行：

```sh
python benchmarks/cross_validation/allen_cahn_pressure_walls_round2/run.py --local
```

`--local` 执行缩小的验证矩阵。省略该参数运行完整矩阵。
生成的输出写入调用目录的 `outputs/xval_pf_walls_r2/`。
[已发布报告](../../../docs/XVAL-LBM-PRESSURE-EVOLUTION-ALLENCAHN-PHASEFIELD-R2-WALLS.md)
保留当时的记录及命令。原脚本可在[迁移前的固定 Git 版本](https://github.com/cxs503/TensorLBM/blob/e406ffdc2858807ccc24f4cda2ed537d86483cb1/scripts/xval_pf_pressure_walls_r2.py)查看。
`evidence/summary.json` 保存当时的结果。本次路径迁移尚未复跑物理算例。

# T11: ITTC-1957 摩擦阻力系数与 (1+k) 换算工具及单元测试

## 具体任务
在 TensorLBM 中新增 `src/tensorlbm/ittc1957.py` 模块，提供 ITTC-1957 摩擦阻力系数计算、总阻力系数换算、形状因子 (1+k) 反算及雷诺数逆运算工具，并配套 `tests/test_ittc1957.py` 单元测试。

## 为什么值得做
船舶阻力计算中 ITTC-1957 公式是基准参考，但当前仓库中该公式散落在多个 anchor 脚本和测试中（如 `dtrc_suboff_1989_anchor.py`、`test_suboff_physics.py`），缺乏统一、可复用的标准接口。新建独立模块可消除重复实现，为后续 SUBOFF/船型阻力分析提供单一事实来源（Single Source of Truth）。

## 查了哪些来源确认不重复
- 扫描 `grep -r "ittc" --include="*.py" -l`，发现公式仅在 anchor 脚本和少数测试中硬编码，无独立 utility 模块。
- 检查 `src/tensorlbm/` 目录，无 `ittc*.py` 文件。
- 确认 CLAIMS.jsonl 无重复登记。

## 验收
- `pytest tests/test_ittc1957.py -v` 全部通过。
- 正向计算：Re=1e6~1e8 范围内，$C_F$ 与高精度 Decimal 参考值相对误差 < 1e-9。
- 逆运算：$C_F \rightarrow Re$ 相对误差 < 1e-6。
- 换算一致性：$C_T = C_F(1+k) + C_A$ 与 $1+k = (C_T - C_A)/C_F$ 互为逆运算，误差 < 1e-12。

## 预算
- 本地 pytest 运行，< 1 秒。
- 无远端算力需求。

# X301 — Q6-X52 residual fix proposal: BARE_HULL fail-closed guard for SuboffAMRWallModelConfig.ct_reference

> 预注册 `prereg/X301.json`（kind: audit, target: X52 residual，先于任何运行写入；HYPOTHESES.jsonl 已追加）。
> 0 求解器步、0 远端作业、0 节点·小时（容器内静态回放）。

## 缺陷（X52 钉住，X291 登记残留，current main 仍存活）

`src/tensorlbm/suboff_amr_wallmodel_runner.py`（SHA-256 `2e1125e7b77793ac…`）：
- L236 `ct_reference: float = 0.003667` —— dataclass 默认值是 **AFF-8 全附体锚点**；
- `validate()`（L243 起）对 `hull_type="BARE_HULL"` 无 fail-closed 守卫：裸艇算例忘设
  `ct_reference` 时静默继承 AFF-8 参考值（0.003667 vs AFF-1 锚点 0.003142，
  **+16.7% 系统偏移**，与 X224 在 solver_run.py 修复前记录的 S0-A1 偏差同量级）。
- X52 已证 4/4 归档 S0 工件带 0.003667；X224 修了基准驱动，但库内 config 守卫缺失
  （X291 审计假设，2026-12-31T11:22:06Z 登记）——本单为其最小修复提案。

## 最小修复（8 行插入，0 删除；FIX_DIFF 绑定当前文件）

在 `validate()` 的 hull_type 检查后插入：

```python
        if (
            self.hull_type.upper() == "BARE_HULL"
            and self.ct_reference == 0.003667
        ):
            raise ValueError(
                "BARE_HULL run must set an explicit AFF-1 ct_reference; "
                "the dataclass default 0.003667 is the AFF-8 (full hull) anchor"
            )
```

- `FIX_DIFF` 常量（`tools/suboff_accuracy/x301_x52_amr_reference_fix.py`）对当前 main
  干净应用且编译通过（`fix_diff_matches_stored` = true，
  `fixed_source_compiles` = true）。
- 守卫同时覆盖「继承默认」与「显式误设 0.003667」两种裸艇 AFF-8 参考路径；
  `hull_type` 大小写不敏感（与既有 `.upper()` 检查一致）。

## 反例回放（10 个预声明配置；旧门 = current main 导入，修复门 = 独立重实现）

| 配置 | ct_reference | 旧 validate | 修复 validate |
|---|---:|---|---|
| bare_hull_default_reference | 0.003667 | pass | raise |
| bare_hull_explicit_aff8 | 0.003667 | pass | raise |
| bare_hull_case_insensitive | 0.003667 | pass | raise |
| bare_hull_aff1_reference | 0.003142 | pass | pass |
| full_default_reference | 0.003667 | pass | pass |
| with_sail_default_reference | 0.003667 | pass | pass |
| invalid_hull_type | 0.003667 | raise | raise |
| invalid_mesh_source | 0.003667 | raise | raise |
| invalid_levels | 0.003667 | raise | raise |
| invalid_averaging_window | 0.003667 | raise | raise |

- 裸艇 AFF-8 参考反例：旧门拒绝 **0/3**（缺陷复现，fail-open），
  修复门拒绝 **3/3**（fail-closed）。
- 预声明期望失配：**0/10**（`expected_mismatches` = {}）。
- FULL/WITH_SAIL 默认行为 0 变化；原 validate 的非法配置检查全部保留。

## 验证

- 反例/契约测试：`tools/suboff_accuracy/x301_test_x52_amr_reference_fix.py`，
  容器内 15 passed / 0 failed / 0 skipped（内置 runner；pytest 可选依赖）。
- 自检 CLI：`PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x301_x52_amr_reference_fix.py --selfcheck`
  → `selfcheck_pass` = true（本 JSON 即其输出，零手抄）。
- 远端正式 harness 作业：cj18159（1 核，stage 目录 31 MB，loong64 节点，rc=0，2.13 s：**15 passed, 1 warning**（既有 boundaries.py 转义弃用告警，非本单代码））。

## 严重性与处置

- **HIGH（污染 SUBOFF 主锚 C_T 偏差口径）**：任何 BARE_HULL AMR 壁面模型算例沿用默认
  参考值时，报告的偏差带 +16.7% 系统偏移，且日志无任何告警。
- 处置：request changes —— 合入 `FIX_DIFF`（8 行守卫）；合入后所有裸艇 AMR 算例必须显式
  设置 AFF-1 参考值（0.003142，Table 14 configuration 1，口径同 X224 修复）。
  由协调官决定合入路径；独立复核待异模型验证单。

## 未做与限制

- 无求解器运行、无 C_T 数值、无定常三件（本单只修参考值口径守卫，不产生物理量）。
- 守卫按值匹配 0.003667：若未来 AFF-8 锚点值更新，需同步更新守卫常量（与 X224 同口径）。
- WITH_SAIL 构型的参考值正确性不在本单范围（X291 审计只钉 BARE_HULL 路径）。
- 执行者不得自批：结论为「偏差 + 参考资格说明」，工程验收留给异模型验证单。

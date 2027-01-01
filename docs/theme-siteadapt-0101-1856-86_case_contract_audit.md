# LBM 案例四件套合同完整性审计（theme-siteadapt-0101-1856-86）

## 1 案例介绍（背景/范围/参数）

仓内基准验证单落盘范式规定每个基准案例目录应含四件套合同文件：
`case.json`（案例规格）、`run.py`（一键复跑入口）、`results.json`（零手抄数值源）、
`verdict.json`（PASS/FAIL 裁决）。本单对 `benchmarks/` 下全部 `LBM-*` 案例目录做
文件级合同完整性审计（验证欠账：合同缺口此前从未被量化）。

- 审计根：`benchmarks/`（一级子目录，前缀 `LBM-`）
- 合同文件：`case.json` / `run.py` / `results.json` / `verdict.json`
- 检查项：①四件套存在性；②三个 JSON 文件可解析性（期望 JSON 对象）；
  ③`verdict.json` 的 `verdict`/`status` 字段值（字段名不在集合内时不猜测，
  改报 `verdict_json_keys` 使不匹配可见）
- 状态值：`complete` / `incomplete` / `invalid_json` / `incomplete_and_invalid_json`

## 2 怎么做的（方法/流程/工具链）

- 审计工具（新增）：`tools/theme-siteadapt-0101-1856-86_case_contract_audit.py`
  （纯标准库；CLI：`--root benchmarks --out <json>`；报告确定性：无时间戳、
  键排序、案例排序，两次运行字节一致）
- 测试（新增）：`tests/test_theme-siteadapt-0101-1856-86_case_contract_audit.py`
  （合成树，11 个用例，覆盖 complete/incomplete/invalid_json/
  incomplete_and_invalid_json 四类状态、非 LBM 目录忽略、verdict 字段回退、
  未列字段名经 keys 可见、确定性、缺失根目录）
- 执行命令（容器内，退出码 0）：
  - `python3 -m pytest --noconftest -p no:cacheprovider tests/test_theme-siteadapt-0101-1856-86_case_contract_audit.py -q`
  - `python3 tools/theme-siteadapt-0101-1856-86_case_contract_audit.py --root benchmarks --out docs/theme-siteadapt-0101-1856-86_case_contract_audit_report.json`
  - 确定性复核：对同一树二次运行后 `cmp` 两报告 → 字节一致（DETERMINISTIC-OK）

## 3 计算结果（数字表，全部由报告 json 程序化注入，零手抄）

来源：`docs/theme-siteadapt-0101-1856-86_case_contract_audit_report.json`

| 量 | 值 |
|---|---|
| 案例目录总数 N | 104 |
| complete | 19 |
| incomplete | 85 |
| invalid_json | 0 |
| incomplete_and_invalid_json | 0 |
| 缺 case.json | 3 |
| 缺 results.json | 85 |
| 缺 verdict.json | 5 |
| 缺 run.py | 0 |

缺 `case.json` 的 3 个案例：`LBM-IB3D-MDF-SPHERE-RE100`、`LBM-SPHERE-DRAG-CG`、
`LBM-SPHERE-DRAG-SN-CLOSURE`。
缺 `verdict.json` 的 5 个案例：`LBM-OSC-CYL-INERTIA-CM3`、`LBM-ROTCYL-RE200-MAGNUS`、
`LBM-SPHERE-DRAG-CG`、`LBM-SPHERE-DRAG-COMPREHENSIVE`、`LBM-SPHERE-DRAG-SN-CLOSURE`。

主锚案例 `LBM-SUBOFF-BENCH`：四件套齐全（status=complete），但其 `verdict.json`
的裁决字段名为 `overall`（不在审计字段集 `verdict`/`status` 内），
`verdict_value=None`，`verdict_json_keys` 已如实列出全部 10 个顶层键。
是否将 `overall` 纳入合同字段集，留给协调官/异模型验证单裁决，本单不放宽标准。

## 4 结果图

状态分布与缺失文件分布柱状图（由报告 json 程序化生成）见本单进展报告内嵌图
（仓库证据纪律只收 .json/.txt/.md，png 不入仓）。

## 5 注意点（坑/局限/适用范围）

- 审计是文件级/可解析级检查，不校验文件内容正确性（数值对错归各案例验证单）。
- 85 个缺 `results.json` 的案例多为范式确立前的存量案例；本单只量化缺口，
  不判定哪些案例必须补件（补件优先级由协调官按验收卡排序）。
- `verdict.json` 字段名在仓内不统一（`verdict`/`status`/`overall` 并存）；
  审计对未列字段名不猜测语义，只报 keys。
- 报告确定性依赖「同一树」；树变化后报告随之变化属预期。

## 6 误差判定

本单为文件级审计，无物理量，无基准可比，「是否 <3%」不适用（原因：审计对象是
文件存在性/可解析性，非数值解）。审计工具自身正确性由 11 个合成树测试
（11 passed, 0 failed, 0 skipped）+ 两次运行字节一致复核支撑。
结论口径：偏差 + 参考资格说明——本报告数字全部可经上述命令一键复跑复现，
待独立复核。

# X297 — 边界条件变体敏感度审计

## 任务
X297 边界条件变体敏感度审计：4 臂容器微算例 (L=40/Re=1000/200步) 尾窗时均 fx 相对差

## 为什么值得做
Q4 是 SUBOFF 主题板上明确标注"开放"的未解决问题。H4 原假设（计域 8L 以外与远场边界形式对 C_T 影响 <1%）处于 BLOCKED 状态，sah4_bc prereg 未执行。X297 作为审计单，裁决 BC 变体在 L=40/Re=1000 下是否可忽略，为 H4 归档再分析提供定量依据。

## 去重检查
- CLAIMS.jsonl 尾部 60 条：无 X297 相关登记
- HYPOTHESES.jsonl：X297 已 preregistered (2026-12-31T13:43:00Z)，kind=audit, target=H4/sah4_bc
- findings/：无 X297.md
- 仓内 tools/suboff_accuracy/：无 x297_* 文件
- 未合并 PR：无 X297 相关 PR

## 验收
1. 4 臂全部跑完（arm0=baseline, arm1=inlet_zouhe, arm2=outlet_convective, arm3=walls_freestream）
2. 尾窗时均 fx 相对差逐臂与基线比较
3. 预注册判据 |dA|<5% 裁决
4. 新文件 site_gate 全 []
5. pytest 全绿

## 预算
容器微算例，L=40，200 步/臂，0 远端作业，0 GPU，0 节点·小时

# Q4 边界条件变体敏感度 — 任务登记

## 具体任务
Q4 边界条件变体敏感度：容器内 L=20/Re=1000/u_in=0.06 四臂 BC 因子实验（eq/zouhe × copy/convective），验证 X42 假设（BC 差异 <2%）。

## 为什么值得做
- X42 预注册了 BC 敏感度假设，但尚无 findings（prereg 存在但无运行结果）
- BC 选择是 H4（计域/边界条件误差源）的关键输入
- 容器内可完成（L=20, 1200 步），不依赖远端算力
- 若 BC 差异 >2%，则 BC 选择是 SUBOFF 误差预算中的显著误差源，需要纳入 H4 正式验证

## 去重检查
- 查了 CLAIMS.jsonl 最近 60 条：无 Q4 主题登记
- 查了 blackboard/suboff_acc/findings/：无 X42.md
- 查了 HYPOTHESES.jsonl：X42 prereg 存在（2027-01-02T01:49:30Z），但无 findings
- 查了仓内近 30 条提交：无 Q4 相关
- 查了未合并 PR：无 Q4 相关 PR

## 验收
- 四臂 C_T 两两相对差全部 <2%（X42 假设成立）或任一 >2%（证伪）
- 容器内 L=20/1200 步完成
- site_gate [] 全通过
- 0 远端作业

## 预算
- 容器内运行，无远端作业
- 预计墙钟 < 5 分钟（L=20, 1200 步 × 4 臂）

## 工程成熟化映射
- scenario: suboff
- serves: pending-card（SUBOFF 主锚 C_T 相对实验偏差——BC 误差源量化是误差预算 H4 的关键输入）

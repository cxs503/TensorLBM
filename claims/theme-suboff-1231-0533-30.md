# 任务登记：theme-suboff-1231-0533-30

## 具体任务
执行 X277 软混合稳态偏差假设的区分实验：L=40/Re=1000 容器微算例，mix on vs off 两臂逐步力史与定常三件。

## 为什么值得做
X277 在 HYPOTHESES.jsonl 中预注册了软混合（soft NoDynamics mix: fpost = w*fpost + s*f）作为 H1-H8 未覆盖的新 C_T 误差源假设，但 ledger 中仅有一条 L=12/50 步的 GEMM 等价性冒烟运行，**软混合区分实验从未执行**。该假设若成立，意味着生产快路径的 soft_mix_into 算子引入了稳态偏差，直接影响 H1-H8 所有车道的 C_T 精度评估。

## 去重检查
- 查 `/root/tp-agent/themes/CLAIMS.jsonl`：无重复登记
- 查 `/root/tp-agent/blackboard/suboff_acc/HYPOTHESES.jsonl`：X277 已预注册该假设（kind=hypothesis, target=null），但无对应运行
- 查 `/root/tp-agent/blackboard/suboff_acc/ledger.jsonl`：X277 仅有一条 L=12/50 步 GEMM 等价性微运行，无软混合区分实验
- 查 TensorLBM 近 30 条提交：无相关工作
- 查 GitHub open PRs：无相关 PR

## 验收
两臂时均 fx 相对差 |dA| 在采样窗后半段持续 > 1e-3（确认稳态偏差）或 < 1e-3 且衰减至噪声（证伪纯瞬态），报告明确判定。

## 工程成熟化映射
- scenario: suboff
- serves: pending-card（移动工程成熟度 L2 验证欠账：识别并量化生产快路径 soft mix 引入的稳态偏差）

## 预算
- 容器微算例：L=40, Re=1000, D3Q19 BGK, soft bounce-back, 单进程
- 预计：warmup=200 步 + 采样=800 步 = 1000 步，墙钟 < 5 min
- 0 远端作业（队列门可能关闭，容器微算例不受影响）

## 预注册状态
X277 prereg (`prereg/X277.json`) 已存在，包含完整的盲预测、区分实验设计、证伪条件。本单直接执行该 prereg 中的区分实验。

# LBM-SPHERE-DRAG-SN-R3 进展记录（R3 集群重跑，mission 35553 接力 35437）

> 本文件=过程审计落盘（最终结论以 verdict.json + 报告为准）。
> 更新时间：2026-12-27 07:15（UTC 工作区时间）

## 本轮（m35553）状态

- 上轮（m35437）判级跑 cj16039 的远端孤儿进程已死且**未写出任何结果文件**
  （a100 作业目录仅剩 case.json/run.py；无 results.json/cd_history.json/velocity_slice_midy.npz）。
  结果丢失，必须重跑全量 12000 步。
- **根因（R3 失败）**：全量跑 ~140–200 CPU-h，在 96 核独占下需 88–125 min，
  贴/超集群 7200 s 墙钟上限；ssh 包装超时后队列记 failed，孤儿进程后续被杀，无产出。
  物理实现（BFL 力核 + 8D×7D×7D 域 + tau=0.56）本身在 R2 已修复并经已验证档交叉核对
  （LBM-SPHERE-DRAG-SN-RE100 同配置 Cd=1.122，+2.77%）。
- **本轮修正（案例实现，最小改动）**：run.py 增加 `--ckpt_every` / `--resume` /
  `--out_dir` 检查点续跑机制：
  * 每 N 步原子落盘完整状态（f + hist + target/initial mass + 配置 meta + 边界步力）；
  * resume 时校验物理配置一致（D/Re/tau/nu/u_in/域尺寸/sample/window/tol），
    丢弃子跑 warmup 之前的采样、必要时用边界步力补回边界采样，
    使续跑采样史与连续跑**逐位一致**（回归测试锁定）；
  * 12000 步可拆成 2 个 <7200 s 的集群作业（6000+6000），或单作业 GPU 跑完。
- 回归测试：tests/test_lbm_sphere_drag_sn_r3.py（2 passed；修前 runner 因
  `unrecognized arguments: --ckpt_every/--out_dir` 失败，修后通过）。
- 判级跑：cj16199（GPU 冒烟 300 步，a100）→ 视结果决定单作业 GPU 全量 或
  CPU 6000+6000 拆分续跑。

## 根因（2026-12-27 08:45 定位，证据链完整）

**第一次全量判级跑（cj16215，a100 GPU，12000 步完成）：Cd=0.6966，-36.2% vs 参考
1.0917 → FAIL。** 与已验证档 W8-A（同参数 tau=0.56/u=0.05/nu=0.02、同域
320x280x280、同 BFL 稀疏核、28722 条链）的 Cd=1.1224 相差 38%。

排查（速度场切片 + 几何审计 + 与 W8-A 逐行对照）：
1. 流场本身正常（驻点/回流泡/尾迹都在，非发散），排除数值失稳。
2. **根因 A（主因）：固体掩码与 BFL q 场坐标系约定不一致**。
   run.py 的 build_sphere_solid 用**单元中心**（i+0.5）判固，而
   tensorlbm.interpolated_bc.compute_q_sphere 用**节点位置**（整数 i）判固——
   两个"球面"相差半格。320x280x280 几何下 2173 个表面单元两约定不一致
   （1177 个掩码固/q 场流 + 996 个掩码流/q 场固）：996 个"幽灵"单元被 BFL 链
   当墙、自身却按流体演化 → 边界部分泄漏 → 有效滑移 → 阻力系统性偏低
   （0.697/1.122=0.621，接近 Stokes 自由滑移/无滑移比 2/3，量级吻合）。
   W8-A 的掩码（GeneralSimEngine._build_sphere_solid）与 q 场同为整数节点约定，
   自洽，故其结果正确。
3. **根因 B（次因）：球心位置**。run.py 硬编码 cx=nx/2=160（3.5D/3.5D 前后距），
   而规格 up=3D/down=4D 与 W8-A 均为 cx=up*D+R=140（3D/4D）。
4. 已排除：MRT vs BGK（NS 极限等价，差异 <1%）、NoDynamics 簿记（仅影响固体单元
   静止方向分布，量级 ~0.2%）、IC 差异（仅影响瞬态）、参考值（未动）。

**修正（run.py，物理路径零改动）**：
- build_sphere_solid 改整数节点约定（与 q 场一致）；
- cx = up*D + R（3D/4D 前后距，与 W8-A 几何完全一致）。
- 回归测试新增 test_solid_mask_matches_q_field_convention（修前 mismatch>0 失败，
  修后 0 通过）。

**验证中**：cj16244（3000 步 GPU 冒烟，预期 Cd≈1.15 量级）→ 通过后全量 12000 步。

## 最终结果（2026-12-27 09:45 UTC）

- **cj16244（3000 步冒烟，a100 GPU）：Cd=1.1635**，与 W8-A 同点 1.1612 轨迹一致 → 根因确认。
- **cj16247（全量 12000 步，a100 GPU，25 min）：Cd=1.121914，+2.765% vs 1.091731 → PASS**
  （8% 门内、3% 门内；与 W8-A 已验证值 1.121980 差 0.006%——独立复现）。
- 工件：results.json / cd_history.json / velocity_slice_midy.npz / figures/*.png /
  verdict.json（mission_id=35553, round=3, PASS）已入工作树。
- 报告已发布（/tensor/reports id=38534，含 Cd 收敛曲线 + 中面速度云图）。
- 回归测试 tests/test_lbm_sphere_drag_sn_r3.py：3 passed（修前 2 项失败）。
- 作业史：cj16199（GPU 冒烟 300 步 OK）→ cj16210（派到无 GPU 的 m22，rc=1，
  促成 --device auto）→ cj16212（m22 CPU 慢跑，被 cj16215 取代后 kill）→
  cj16215（a100 GPU 全量，Cd=0.697 FAIL → 触发根因排查）→ cj16244（冒烟 OK）→
  cj16247（a100 GPU 全量，PASS）。

## 参考值核对（沿用 m35437 结论，未改）

- 规格原值 1.087 与其自身给出的 Schiller-Naumann 公式
  24/Re·(1+0.15·Re^0.687) 在 Re=100 的精确值 **1.0917310910948732** 不一致（低 0.43%）。
- 判级用核对值 1.0917310910948732（= 仓内已验证档 LBM-SPHERE-DRAG-SN-RE100
  mission 30330 round 3 PASS 的同一参考值）。两值对 8% 门判级无影响。

## 环境摩擦（如实）

- 开工三查（knowledge_base / negative_knowledge_ledger / oss_solutions）：
  :8010 API 与 curl 被 legacy_ban 拦截；可达 psql 库中无对应表。
  以仓内已验证档 + R2 verdict 替代核对（与 m35437 相同处理）。
- 上轮记录的 TensorPlatform 平台缺陷（假成功/kill 留孤儿/120min 墙钟 vs 工作量）
  本单不修（跨仓），只记录；异步作业车道参数透传缺陷已在平台执行层修复
  （平台执行层 2026-12-26 修复之后）。

## 复现命令

    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-R3/run.py \
        --D 40 --Re 100 --steps 12000 --device cpu --threads 96 \
        --ckpt_every 1000            # 作业 1：--steps 6000
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-R3/run.py \
        --D 40 --Re 100 --steps 12000 --device cpu --threads 96 \
        --ckpt_every 1000 --resume ckpt_step6000.pt   # 作业 2：续跑到 12000

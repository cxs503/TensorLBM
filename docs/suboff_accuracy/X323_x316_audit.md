# X323 — 独立对抗审计 X316/m37604 GEMM 等价性证据的范围（2027-01-01T01:10Z）

审计车道 X323（kind=audit，target=X316；预注册 prereg/X323.json 先于任何运行）。
执行者不自批，待独立复核。

## 1 被审计主张（逐字）
- 合并提交 f4e0c2c79（PR #4724，m37604）：「X316 Q2 生产快速路径接 GEMM 等价包装与微计时验证：fp64 相对场差 2.18e-14、力差 4.74e-15（≤1e-6 门限）」。
- X316.md 结论：「X316 假设 CONFIRMED。GEMM 路径在 fp64 下与 eager 路径数值等价性极高（rel diff ~1e-14），证明 gemm_step._mm 包装的等价 step 可靠。」
- X316 预注册假设（HYPOTHESES.jsonl lane=X316）：「suboff_fast_cpu GEMM arm vs eager arm max rel diff <= 1e-6 at L=12, 50 steps」——**点名 suboff_fast_cpu**。

## 2 方法（零远端作业，容器静态分析 + 微型重跑）
1. 静态分析 `tools/suboff_accuracy/x316_fastpath_gemm.py`（AST）：import 面、suboff_fast_cpu 引用计数、differentiable_step(_gemm) 调用点的关键字参数、SUBOFF 几何/边界关键字（mask/solid/inlet/outlet/walls/soft/weight/band/plan/outlet_prev/collide）使用计数。
2. 容器重跑该工具（L=12、50 步、fp64+fp32），复现登记读数。
3. 对照生产链定义：`src/tensorlbm/suboff_fast_cpu.py` 模块 docstring 逐字给出生产链 8 算子（BGK 碰撞 → soft NoDynamics 混合 → 拉流 → 自由滑移侧壁 → 平衡态入口 → 拷贝出口 → 探针 → soft 反弹）；`autograd_path.differentiable_step` docstring：无 mask/soft/inlet/outlet/walls 时「bit-for-bit the original periodic chain」（仅碰撞+周期拉流）。
4. 覆盖度量化：X316 证据覆盖的生产链算子数 / 8。

## 3 结果（原样引用，零手抄；证据 docs/suboff_accuracy/X323_x316_audit.json）
静态分析：
- `suboff_fast_cpu_refs = 0`（import 面仅 tensorlbm.autograd_path / tensorlbm.gemm_step / tensorlbm.d3q19；无任何 suboff_fast_cpu 名称/属性/字符串引用）。
- `suboff_geometry_kwarg_total = 0`；4 个调用点（2×differentiable_step + 2×differentiable_step_gemm）关键字参数集合均为 {tau}。
重跑（exit 0）：
- fp64：max_rel_diff = 2.18e-14（登记 2.18e-14，ratio 1.0）、force_rel_diff = 4.74e-15（登记 4.74e-15，ratio 1.0）、t_eager 4.887 s、t_gemm 2.979 s。
- 读数可复现性：与登记值逐位一致（同机同路径 fp64 确定性）。
覆盖度：
- 生产链 8 算子中 X316 证据覆盖 2（bgk_collision、streaming），coverage_fraction = 0.25。
- 未覆盖 6 算子：soft_nodynamics_mix、free_slip_walls、equilibrium_inlet、copy_outlet、probe、soft_bounce_back。

## 4 裁决（偏差 + 参考资格说明；禁「验证通过」）
- **读数本身可信**：2.18e-14 / 4.74e-15 在容器内逐位复现，且量级与 suboff_fast_cpu docstring 自述的 GEMM 重结合误差界（fp64 ~1e-14/50 步）一致。参考资格：该读数只证明「纯周期链（碰撞+拉流）上 GEMM 形式与 eager 形式 fp64 等价」。
- **范围缺口（本审计核心发现）**：X316 证据**不覆盖生产构型**。生产 SUBOFF 构型由 soft 几何（SuboffAdGeometry 权重 w）+ 自由滑移侧壁 + 平衡态入口 + 拷贝出口 + 探针 + soft 反弹定义（suboff_fast_cpu docstring 逐字）；X316 工具 0 处引用 suboff_fast_cpu、0 处使用几何/边界参数，只跑纯周期链。预注册假设点名 suboff_fast_cpu，实现未覆盖——预注册与实现范围不一致。
- **对主锚 C_T 验证链的影响**：SP1 确认算与主锚 C_T 相对实验偏差（0.003142 锚）依赖生产快速路径可信。本证据对生产构型的 6/8 算子（含 soft 混合/反弹——SUBOFF 体素阶梯几何的力采样路径）无 GEMM-vs-eager 等价性证据。缺口量化：生产链覆盖 0.25。
- **与同族先例的关系**：X314 已裁决 X277 的 GEMM 等价性为恒真式（0.0 vs 0.0）；本单裁决 X316 的等价性读数真实但范围限于纯周期链。两单合并的口径：GEMM 碰撞算子等价性有证据（纯周期链 fp64 ~1e-14），生产构型整体等价性无证据。

## 5 建议（供协调官派单，本单不执行）
- 补一个生产构型等价性算例：同一 L（≥12）、同一 SDF 权重 w、同一边界，`differentiable_step(soft=SuboffAdGeometry(w))` vs `suboff_fast_cpu` 执行器（或 `differentiable_step_gemm(soft=...)`）逐场/逐力对比，fp64 门 ≤1e-6；覆盖 6 个未覆盖算子。
- 在 X316.md / 相关 SP1 引用处标注证据范围（纯周期链），避免下游把 2.18e-14 当作生产构型等价性证据。

## 6 未完成 / 限制
- 未跑生产构型等价性算例（超出本审计单范围，列为建议派单）。
- 静态分析基于 AST 关键字参数检测；若未来 X316 工具以位置参数传几何（当前无），需扩展检测面（当前 4 个调用点全部为关键字调用，检测面完备）。
- 重跑为同机同路径，未做跨机复现（fp64 确定性下预期一致）。

## 7 资源
- 容器 CPU：静态分析 + L=12×50 步重跑（fp64+fp32），墙钟 <2 min；0 远端作业；0 GPU。
- 文件：docs/suboff_accuracy/X323_x316_audit.md/.json、tools/suboff_accuracy/x323_x316_audit.py、tools/suboff_accuracy/x323_test_x316_audit.py（8 测试全过）。site_gate 全部 []。

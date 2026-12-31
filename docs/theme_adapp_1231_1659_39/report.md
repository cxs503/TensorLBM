# T13 回归门 fail-closed 化（theme-adapp-1231-1659-39）

## 1 案例
已合并的 T13 AD micro-benchmark（`examples/theme-adapp-1231-1231-59_ad_micro_bench.py`，
L=12、Re=1000、10 步、fp64 CPU）是 SUBOFF 可微快速路径的 CI 回归守卫。独立对抗审计
`docs/theme-adapp-1231-1450-03` 裁决 request changes，1 条 blocking：
- **F1 (high)**：门只查 AD-vs-FD 相对误差，对共模缺陷（同时命中 AD 与 FD 路径的改动，
  如 drag 归一化 x2 = SUBOFF 生产链已发生过的 missing-`q*L^2` 缺陷类）全盲；
- **C3**：声明 schema 接受 4 个非法文档中的 2 个（未知字段、负 `total_s`）。
本单只新增文件，把审计的修复演示器落为仓内独立门 + 突变体测试，不改被审工件。

## 2 做法
新门 `src/tensorlbm/theme_adapp_1231_1659_39_ad_bench_gate.py`（CLI 退出码 0/1/2），
6 项检查全过才 PASS：
1. `schema`：闭集字段（未知字段拒绝）、类型、有限值、非负计时、verdict∈{PASS,FAIL}、
   `total_s == forward_s + backward_s`；
2-4. `pinned_cd` / `pinned_ad_grad` / `pinned_fd_grad`：对 committed 参考值
   （cd=17.40521167298014, ad_grad=-8.018154459817154, fd_grad=-8.018166766342816）相对容差 1e-3
   （预声明；审计实测跨运行漂移 2.215e-13，裕量 ~1e9）；
5. `ad_vs_fd`：rel_err < 1e-4（原门保留为一项）；
6. `wall_budget`：total_s <= 10.0 s（T13 规格）。
schema 非法时数值检查不评估（fail-closed）。参考值重钉扎必须显式改 `PINNED` 并评审，
不得为通过放宽。

## 3 结果（数字全部由 JSON 证据注入）
- 突变体矩阵（`mutation_matrix.json`，可复跑 `tools/theme_adapp_1231_1659_39_run_gate_matrix.py`）：
  **14/14 行与预声明期望一致**。

| id | 突变 | 期望 | 实测 | 一致 | 失败检查 | 原门唯一检查(ad_vs_fd) |
|---|---|---|---|---|---|---|
| M0 | control: committed result | PASS | PASS | yes | - | yes |
| M1 | drag normalisation x2 (missing-q*L^2 class, common-mode) | FAIL | FAIL | yes | pinned_cd,pinned_ad_grad,pinned_fd_grad | yes |
| M2 | Reynolds number 5% off (common-mode) | FAIL | FAIL | yes | pinned_cd,pinned_ad_grad,pinned_fd_grad | yes |
| M3 | force functional uses squared solid weight (common-mode) | FAIL | FAIL | yes | pinned_cd,pinned_ad_grad,pinned_fd_grad | yes |
| M4 | AD path detaches solid weight of the loss (AD-only) | FAIL | FAIL | yes | pinned_ad_grad,ad_vs_fd | no |
| M5 | AD path relaxation time offset (AD-only) | FAIL | FAIL | yes | pinned_ad_grad,ad_vs_fd | no |
| M6 | FD reference broken (FD-only) | FAIL | FAIL | yes | pinned_fd_grad,ad_vs_fd | no |
| M7 | weight decoupled from shape parameters (zero gradient, rel_err=0) | FAIL | FAIL | yes | pinned_ad_grad,pinned_fd_grad | yes |
| S1 | unknown field | FAIL | FAIL | yes | schema,pinned_cd,pinned_ad_grad,pinned_fd_grad,ad_vs_fd,wall_budget | no |
| S2 | negative total_s | FAIL | FAIL | yes | schema,pinned_cd,pinned_ad_grad,pinned_fd_grad,ad_vs_fd,wall_budget | no |
| S3 | non-finite cd | FAIL | FAIL | yes | schema,pinned_cd,pinned_ad_grad,pinned_fd_grad,ad_vs_fd,wall_budget | no |
| S4 | illegal verdict string | FAIL | FAIL | yes | schema,pinned_cd,pinned_ad_grad,pinned_fd_grad,ad_vs_fd,wall_budget | no |
| S5 | missing required field fd_grad | FAIL | FAIL | yes | schema,pinned_cd,pinned_ad_grad,pinned_fd_grad,ad_vs_fd,wall_budget | no |
| W1 | total_s over the 10 s budget | FAIL | FAIL | yes | wall_budget | yes |

M1/M2/M3/M7 四行 `ad_vs_fd` 仍为 yes 而门判 FAIL —— 共模盲点关闭的机器证据。
- 容器 fresh run（`fresh_run_result.json`）：cd=17.40521167298014、ad_grad=-8.018154459817154、
  fd_grad=-8.018166766342816、rel_err=1.535e-06、total_s=4.715 s；
  门判 **PASS**（6/6 检查 ok，`fresh_run_verdict.json`）。
  物理量与 committed 值逐位一致（本 runner 上）。
- committed 结果门判 **PASS**（`committed_verdict.json`）。

## 4 测试证据
`PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1231_1659_39_ad_bench_gate.py -q`
→ **19 passed**（含 CLI 退出码 0/1/2 三态）。

## 5 注意点
- 门只判结果文档，不重跑基准；fresh run 证明活体运行也能过门。
- 钉扎容差 1e-3 对跨运行漂移裕量 ~1e9，但换硬件/线程数后若漂移超差，应重钉扎参考值
  （显式改 PINNED + 评审），不得放宽容差。
- 本单不宣称 T13 基准「验证通过」：审计的物理验收口径（physics_acceptance）仍为
  not_evaluated，本单只关闭门自身的 fail-closed 缺陷。

## 6 误差判定
- 门自身正确性：14/14 突变体行与预声明一致（无基准可比的「门判对率」即预声明表本身）。
- fresh run 物理量 vs committed 参考：相对偏差 0.0（逐位一致）< 3%：是。
- 无实验基准（本单对象是回归门，不是物理量）；物理量验收留给异模型验证单。

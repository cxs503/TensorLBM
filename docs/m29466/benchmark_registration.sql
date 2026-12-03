-- m29466: 注册锚点 XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE 基准裁判行
-- （m29206 审计返修项 2：tensor_benchmark_cases 该锚点 0 行 → 基准裁判无 ref/tolerance 可裁）
-- 数值零手抄：tolerance 取 owner 精度标准；ref 出处=仓内解析解实现
-- （src/tensorlbm/phasefield/soy_two_phase.py::LayeredPoiseuille，
--   界面处速度+剪切应力连续的分段抛物线，经典两流体 Poiseuille 解析）。
INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status)
VALUES
  ('XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE',
   '两相分层 Poiseuille 流（均匀体力 G_x，D2Q9 SOY 自由能两相内核）',
   '经典两流体层流解析解（界面处 u 与剪切应力连续的分段抛物线）；实现=src/tensorlbm/phasefield/soy_two_phase.py::LayeredPoiseuille；方法谱系 Swift-Osborn-Yeomans 1982 / Brimacomde et al. 2007',
   'u_x(y) 相对 L2 误差（uniform 臂与 3:1 黏度对比臂）',
   '<15%',
   'TensorLBM',
   'open');

-- 通过判据（m29466 复跑后回填 passed_at）：
-- uniform 臂 H=66 阶梯 L2 < 15% 且 3:1 对比臂 L2 < 15%。
-- UPDATE tensor_benchmark_cases SET passed_at = now()
--  WHERE anchor_slug='XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE';

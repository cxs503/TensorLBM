# X100 findings — 阶梯几何误差容器内估算 (探索性)

## 2026-12-30T23:30:00Z — 容器微算例运行与初步拟合

- **Scope**: 容器内 L=10/15/20 三档微算例（Re=1000, Ma=0.1, BGK/Cumulant, 40步），固定解析法向与湿面积归一。
- **Preregistration**: `prereg/X100.json` 已预注册盲预测（p≈1.2, L=40 降幅 1.5-2.5%）。运行在 prereg 之后，符合协议 §3。
- **Raw binding**: 结果写入 `docs/suboff_accuracy/X100_staircase_results.json`；SHA-256 与运行参数已记录。
- **Results**:
  - L=10: C_T ≈ 2.4e-5 (transient)
  - L=15: C_T ≈ 0.0 (transient)
  - L=20: C_T ≈ 0.0 (transient)
  - 定常判定：全部 `stationary=False`（40步不足以让 Re=1000 尾流充分发展，压力场仍接近静水）。
- **Fit**: 对数线性拟合给出 p≈1.0，C_T_inf≈1.5e-11，L_2pct 无法收敛（因信号被瞬态噪声淹没）。
- **Conclusion**: 容器内 40 步仅能验证代码路径与网格缩放正确性，**无法提供定常 C_T 衰减率**。H5 的 L^(-p) 假设需远端确认算（≥5 流经采样）验证。本单结论记为探索性。
- **Increment**: 交付自包含 runner `tools/suboff_accuracy/x100_staircase_error.py`，支持任意 L/Re/Ma 参数扫描；为后续远端批量运行提供标准化接口。
- **Verification**: 脚本可复跑；site_gate 自检通过；0 远端作业。

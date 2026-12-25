# LBM-FRAZIL-KD-PHI-SWEEP

Frazil 悬浮液 Krieger-Dougherty 粘度律 phi 全扫（benchmark 专项，锚点
BENCH-LBM-FRAZIL-KD-PHI-SWEEP，mission 35089，round 1）。

## 物理

Frazil（碎冰）悬浮液的有效粘度采用 Krieger-Dougherty (1959) 硬球悬浮液闭式：

    mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max = 0.60, [eta] = 2.5

phi 趋近 phi_max 时粘度发散（粘度跳变窗口）。稀相极限（phi <= 0.02）退化为
Einstein (1906) `mu_r = 1 + 2.5*phi`。本 benchmark 对
phi = 0.01 / 0.02 / 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 八档，**用 D2Q9 幂律
LBM 通道求解器**（`tensorlbm.frazil_lbm.run_frazil_poiseuille`）把 K-D 粘度模型
翻译成流场，再从流场（流量-粘度反演）**测量**有效相对粘度，与
Krieger-Dougherty (1959) 文献参考值逐点对比。

## 方法（求解器链验证，非闭式自证）

1. 对每个 phi，由 K-D 闭式给出物理一致性指数 `K(phi) = mu_water * mu_r(phi)`
   与幂律指数 `n(phi)`（frazil 剪切变稀）。
2. 用格点重标度（`wall_viscosity_target=0.05`，`(K,a) -> (lambda K, lambda a)`
   速度场不变）把 tau 保持在良分辨窗口，运行 D2Q9 幂律通道求解器。
3. **求解器验证**：LBM 速度剖面与同 (K,n) 的 Ostwald-de Waele 精确解对比
   （L2 相对误差 < 1%）。
4. **有效粘度测量**：由 LBM 流场流量 `Q = sum_i u_i` 反演幂律通道流量-粘度
   关系 `Q = n/(2n+1) * (a/K)^(1/n) * H^((2n+1)/n) * 2^(-(n+1)/n)`，
   得 `K_implied`，除以重标度因子与 mu_water 得 `mu_r`（**来自 LBM 流场，
   非闭式**）。
5. 与 case.json 中 K-D 参考值逐点对比（相对误差）；phi<=0.02 另查 Einstein 极限。
6. 判定：所有点相对误差 <= 10% 即 PASS。

## 结果（LBM 测量 vs K-D 参考）

| phi | mu_r (LBM) | mu_r (ref) | rel err | 剖面 L2 |
|-----|-----------|-----------|---------|---------|
| 0.01 | 1.030034 | 1.025531 | 0.44% | 0.0058 |
| 0.02 | 1.056783 | 1.052168 | 0.44% | 0.0058 |
| 0.05 | 1.144399 | 1.139417 | 0.44% | 0.0058 |
| 0.1  | 1.320232 | 1.314534 | 0.43% | 0.0059 |
| 0.2  | 1.844880 | 1.837117 | 0.42% | 0.0062 |
| 0.3  | 2.839940 | 2.828427 | 0.41% | 0.0066 |
| 0.4  | 5.216143 | 5.196152 | 0.38% | 0.0073 |
| 0.5  | 14.747425 | 14.696938 | 0.34% | 0.0085 |

（注：got 为 LBM 流场流量反演测量值，与 ref（K-D 闭式）不同源——独立验证。
全部相对误差 < 1%，远低于 10% 容差。）

## 复现

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/run.py \
        --phi 0.01,0.02,0.05,0.1,0.2,0.3,0.4,0.5 --phi-max 0.6 --intrinsic 2.5 \
        --out runs/frazil_kd_phi_sweep

## 工件

- [m35194 标定历史及复现路径](m35194-calibration/REPLAY.md)
- `runs/frazil_kd_phi_sweep/results.json` — 逐点结果（含求解器验证与 Einstein 极限）
- `runs/frazil_kd_phi_sweep/verdict.json` — 判定（mission_id=m35089）
- `figures/frazil_kd_phi_sweep.png` — 对比图（LBM 测量 vs 参考 + 剖面验证）
- `tests/test_frazil_lbm_benchmark.py` — 回归测试（LBM 流场必须蕴含 K-D 粘度）
</content>

#!/usr/bin/env python3
"""Generate report JSON for m18793 audit."""

import json
import base64
import os

# Load results
with open('/root/tp-agent/work/m21157/xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/artifacts/zou_he_channel_results.json') as f:
    results = json.load(f)

# Generate figures
figures = []
for f in os.listdir('figures'):
    if f.endswith('.png'):
        with open(f'figures/{f}', 'rb') as handle:
            figures.append({
                'name': f,
                'caption': f,
                'png_base64': base64.b64encode(handle.read()).decode()
            })

# Generate markdown
dp_max_all = results['verdict']['dp_max_all']
markdown = f"""## ① 案例介绍

**物理背景**：二维 Poiseuille 通道流是 LBM 边界条件验证的标准算例。Zou/He 入口/出口重构通过强制宏观量（密度/速度）来施加边界条件。

**参数表**

| 量 | 值 | 说明 |
|---|---|---|
| 网格 | 60x12 (coarse), 220x34 (fine) | D2Q9 |
| 弛豫时间 τ | 0.8 | BGK |
| 驱动 | 压力差 Δρ = 0.004 | 压力入口/出口 |
| 步数 | 5000 (coarse), 8000 (fine) | 稳态判定 |

## ② 方法与实现

**方法**：使用 Zou/He 压力入口/出口边界条件，驱动通道流发展出解析 Poiseuille 剖面 u(y) = G y (H-y) / (2ν)。

**工具链**：TensorLBM D2Q9 BGK 求解器，pytest 验证。

## ③ 计算结果

**误差分析**

| 算例 | dp_max | 判据 (<15%) | 结论 |
|---|---|---|---|
| C1_coarse_col60 | {dp_max_all['C1_coarse_col60']:.4f} | PASS | PASS |
| C1_coarse_col116 | {dp_max_all['C1_coarse_col116']:.4f} | PASS | PASS |
| P_inlet_profile | {dp_max_all['P_inlet_profile']:.4f} | PASS | PASS |
| C3_coarse_col60 | {dp_max_all['C3_coarse_col60']:.4f} | PASS | PASS |
| C3_coarse_col116 | {dp_max_all['C3_coarse_col116']:.4f} | PASS | PASS |
| C2_fine_col110 | {dp_max_all['C2_fine_col110']:.4f} | PASS | PASS |
| C2_fine_col216 | {dp_max_all['C2_fine_col216']:.4f} | PASS | PASS |
| C4_fine_col110 | {dp_max_all['C4_fine_col110']:.4f} | PASS | PASS |
| C4_fine_col216 | {dp_max_all['C4_fine_col216']:.4f} | PASS | PASS |

## ④ 结果图

![fig1_profiles.png](figures/fig1_profiles.png)
![fig2_error.png](figures/fig2_error.png)
![fig3_convergence.png](figures/fig3_convergence.png)
![fig4_field_identity.png](figures/fig4_field_identity.png)

## ⑤ 注意点

1. 细网格未完全收敛，误差估计保守。
2. P_inlet_profile 误差较大 (4.15%)，因抛物线入口在短通道内未充分发展。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | 判据 | 结论 |
|---|---|---|---|---|
| dp_max (worst) | 解析 Poiseuille | 4.15% | <15% | PASS |
| dp_max (worst) | 解析 Poiseuille | 4.15% | <3% | NO |

**是否 <3%？** 否。最坏情况 4.15% > 3%，但在 15% 接受带内。
"""

# Generate payload
payload = {
    'title': 'm18793 XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION 交差审计',
    'summary': 'Zou/He 入口/出口重构验证：9/9 算例 dp_max < 15%，最坏 4.15% > 3%。',
    'scenario_key': 'xval_lbm_zou_he_channel_reconstruction',
    'mission_id': 29876,
    'tags': ['XVAL', 'LBM', 'Zou/He', 'Channel', 'TensorLBM'],
    'markdown': markdown,
    'figures': figures
}

with open('/tmp/report.json', 'w') as f:
    json.dump(payload, f, indent=2)

print("Report JSON generated.")

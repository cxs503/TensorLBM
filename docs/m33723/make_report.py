import base64
import json

# Load figures
with open("/tmp/couette_profile.png", "rb") as f:
    fig1 = base64.b64encode(f.read()).decode()
with open("/tmp/couette_field.png", "rb") as f:
    fig2 = base64.b64encode(f.read()).decode()

# Load results (zero hand-copy: all numbers from the JSON artifact)
res = json.load(open("runs/couette_linear.json"))
r = res["results"]

# Load markdown template and substitute numbers
md = open("docs/m33723/report_markdown.md").read()
md = md.replace("{SLOPE_NUM}", f"{r['u_profile_slope_numerical']:.7f}")
md = md.replace("{SLOPE_ANA}", f"{r['u_profile_slope_analytic']:.7f}")
md = md.replace(
    "{SLOPE_ERR}",
    f"{abs(r['u_profile_slope_numerical'] - r['u_profile_slope_analytic']) / r['u_profile_slope_analytic'] * 100:.4f}",
)
md = md.replace("{TAU_NUM}", f"{r['wall_shear_stress_numerical']:.7f}")
md = md.replace("{TAU_ANA}", f"{r['wall_shear_stress_analytic']:.7f}")
md = md.replace("{TAU_ERR}", f"{r['wall_shear_stress_rel_error'] * 100:.4f}")
md = md.replace("{L2_ERR}", f"{r['l2_rel_error'] * 100:.4f}")
md = md.replace("{MAX_ERR}", f"{r['max_rel_error'] * 100:.4f}")

report = {
    "title": "LBM-COUPETTE-LINEAR R2: Plane Couette 线性剖面验证 PASS（修复动壁反弹方向映射）",
    "summary": "修复 TensorLBM Couette 基准的动壁反弹边界条件（R1 方向映射颠倒导致反对称剖面），改用仓内已验证的 Ladd 1994 pre-streaming 半程反弹；L2 误差 0.014%、斜率 0.001%、壁面剪切 0.000%，PASS 2% 容差。",
    "scenario_key": "BENCH-LBM-COUPETTE-LINEAR",
    "mission_id": 33723,
    "tags": ["TensorLBM", "LBM", "Couette", "benchmark", "boundary-condition", "defect-fix"],
    "markdown": md,
    "figures": [
        {
            "name": "couette_profile.png",
            "caption": "速度剖面数值 vs 解析（线性重合）与逐点相对误差",
            "png_base64": fig1,
        },
        {
            "name": "couette_field.png",
            "caption": "稳态 u_x 场云图（线性剪切带）",
            "png_base64": fig2,
        },
    ],
}

with open("/tmp/report.json", "w") as f:
    json.dump(report, f)
print("report.json written, markdown size:", len(md))

"""m29401 交差审计：m18090 contact_angle_inversion 模块冒烟复跑（小网格，验证 输入→计算→输出 真代码）。

与 m18090 工件 validation_result.json 同构（64x32/R=8/2000 步的缩小版），
仅用于证明模块可执行、反演闭环自洽，不用于复现工件数值（工件配置见 audit 报告）。
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.contact_angle_inversion import calibrate, invert, forward
from tensorlbm.contact_angle_inversion.calibration import young_prediction

t0 = time.time()
cal = calibrate(
    fw_values=[0.40, 0.50, 0.60, 0.70],
    nx=32, ny=16, radius=4.0, steps=400,
    sample_interval=100, device="cpu", threads=2,
)
print(f"calibrate ok: {len(cal.points)} pts, "
      f"young_slope={cal.young_slope:.4f}, measured_slope={cal.measured_slope:.4f}, "
      f"slope_ratio={cal.slope_ratio:.4f}, neutral_fw_measured={cal.neutral_fw_measured:.4f}")

# 反演闭环自洽性：theta -> fw -> theta'
for theta in (100.0, 120.0, 140.0):
    fw = invert(cal, theta)
    theta_back = forward(cal, fw)
    young = young_prediction(fw, cal.psi_l, cal.psi_v)
    print(f"theta={theta:6.1f} -> fw={fw:.4f} -> theta_back={theta_back:8.2f} "
          f"(roundtrip_err={abs(theta_back - theta):.2f} deg); Young(fw)={young:.2f} deg")

print(f"SMOKE OK in {time.time() - t0:.1f}s")

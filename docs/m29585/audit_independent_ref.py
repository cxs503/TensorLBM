"""INDEPENDENT closed-form two-layer Poiseuille (re-audit m29585).

Derived from scratch, does NOT import the repo's analytic.py.
Physics:
  u_i'' = -G/nu_i  per layer
  u_lo(0)=0, u_up(H)=0
  u_lo(h)=u_up(h)  (velocity continuity)
  nu_lo*u_lo'(h)=nu_up*u_up'(h)  (stress continuity)
With a_lo=-G/(2 nu_lo), a_up=-G/(2 nu_up):
  stress cont. -> nu_lo(2 a_lo h + b_lo)=nu_up(2 a_up h + b_up)
  since 2 a_lo h = -G h/nu_lo and 2 a_up h = -G h/nu_up, the -G h terms cancel
  -> nu_lo b_lo = nu_up b_up -> b_lo = k b_up, k=nu_up/nu_lo
  velocity cont. -> b_up = [a_up(h^2-H^2) - a_lo h^2]/(H - h + k h)
  c_up = -a_up H^2 - b_up H
"""
import math

G = 5e-5
NU_LO = 1.0 / 6.0   # component rule, lower
NU_UP = 1.0 / 12.0  # component rule, upper


def solve(H, h):
    a_lo = -G / (2.0 * NU_LO)
    a_up = -G / (2.0 * NU_UP)
    k = NU_UP / NU_LO
    b_up = (a_up * (h * h - H * H) - a_lo * h * h) / (H - h + k * h)
    b_lo = k * b_up
    c_up = -a_up * H * H - b_up * H
    # flow rates
    Q_lo = a_lo * h**3 / 3.0 + b_lo * h**2 / 2.0
    Q_up = (a_up * (H**3 - h**3) / 3.0
           + b_up * (H * H - h * h) / 2.0
           + c_up * (H - h))
    # interface velocity (y=h)
    u_ifc = a_lo * h * h + b_lo * h
    # stress continuity check
    s_lo = NU_LO * (2 * a_lo * h + b_lo)
    s_up = NU_UP * (2 * a_up * h + b_up)
    return dict(H=H, h=h, Q_lo=Q_lo, Q_up=Q_up, Q_total=Q_lo + Q_up,
                u_ifc=u_ifc, stress_jump=abs(s_lo - s_up) / max(abs(s_lo), abs(s_up), 1e-300))


# --- cell-centre convention (design reference) ---
cc = solve(H=32.0, h=16.0)
# --- half-way convention (verified reference) ---
hw = solve(H=31.0, h=15.5)

print("=== INDEPENDENT closed-form (component rule, nu_lo=1/6, nu_up=1/12) ===")
print(f"cell-centre  H=32 h=16 : Q_total={cc['Q_total']:.6f}  u_ifc={cc['u_ifc']:.6f}  stress_jump={cc['stress_jump']:.2e}")
print(f"half-way     H=31 h=15.5: Q_total={hw['Q_total']:.6f}  u_ifc={hw['u_ifc']:.6f}  stress_jump={hw['stress_jump']:.2e}")
print()
print("=== compare to claimed references ===")
print(f"design  Q_total claimed 1.1264  -> got {cc['Q_total']:.6f}  match={abs(cc['Q_total']-1.1264)<5e-4}")
print(f"design  u_ifc   claimed 0.0512  -> got {cc['u_ifc']:.6f}  match={abs(cc['u_ifc']-0.0512)<5e-4}")
print(f"verified Q_total claimed 1.024066 -> got {hw['Q_total']:.6f}  match={abs(hw['Q_total']-1.024066)<5e-4}")
print(f"verified u_ifc   claimed 0.047625 -> got {hw['u_ifc']:.6f}  match={abs(hw['u_ifc']-0.047625)<5e-4}")

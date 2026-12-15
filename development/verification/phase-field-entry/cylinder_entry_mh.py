"""
二维圆柱入水 —— Model H：Cahn-Hilliard 相场 + 交错网格投影法 Navier-Stokes
==========================================================================
为什么放弃 LBM：这一路试下来（BGK/TRT/cascaded/相场 g 分布/压力型 + 投影），
两相密度比 10:1 时格子 Boltzmann 的等效连续性方程 dP/dt + div(rho u) = 0 在界面
附近有一阶误差，phi 用守恒形式 div(phi u) 输运时退化成 phi*div(u)，实测 6000 步
能把液滴中心 phi 从 1.0 稀释到 -0.75（数值散度把水"蒸干"）；给 u 加中心差分的
压力投影也压不住（交错前的中心差分投影本身有奇偶失耦，|div| 仍为 0.1）。

Model H 是在交错网格（MAC）上直接解不可压 NS，div(u)=0 是精确满足的（不是
Ma^2 量级），表面张力用 CSF 且符号由构造保证，扩散界面宽度由 CH 的 (beta,kappa)
精确锁定为 tanh 剖面 —— 这三件事在 LBM 里都要额外打补丁。

方程：
  dphi/dt + div(phi u) = M lap(mu)
  mu = 4 beta phi (phi^2-1) - kappa lap(phi)          beta = 3 sigma/(4 eta), kappa = 3 sigma eta/2
  rho (du/dt + u.grad u) = -grad p + div(2 mu_v S) + F_s + rho g + F_pen
  div u = 0
  F_s = sigma * kappa_curv * grad(phi) / 2            （delta 取 |grad phi|/2，tanh 下 int|grad|=2）
  F_pen = -chi * rho * (u - U_body)/dt                （Brinkman 惩罚，固体 = 刚体）
"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn


# ------------------------------------------------------------------ 谱 Poisson
def _lam(nx, ny):
    kx = np.arange(nx)
    ky = np.arange(ny)
    lx = -4.0 * np.sin(np.pi * kx / (2 * nx)) ** 2
    ly = -4.0 * np.sin(np.pi * ky / (2 * ny)) ** 2
    # rhs 形状是 (ny, nx)：行对应 y，列对应 x
    return ly[:, None] + lx[None, :]


def poisson_neumann(rhs, nx, ny, alpha=1.0, beta=0.0):
    """alpha*lap(p) - beta*p = rhs，四边零法向梯度（DCT 对角化，精确）

    beta>0 时零模态不再奇异（分母 -beta），压力绝对水平由 beta 定下来，
    这正是气相 EOS 在低马赫投影里的作用。
    """
    lam = _lam(nx, ny) * alpha - beta
    if abs(beta) < 1e-14 * max(1.0, abs(alpha)):
        lam = lam.copy(); lam[0, 0] = 1.0
        out = idctn(dctn(rhs, type=2, norm="ortho") / lam, type=2, norm="ortho")
        return out - out.mean()
    out = idctn(dctn(rhs, type=2, norm="ortho") / lam, type=2, norm="ortho")
    return out


# ------------------------------------------------------------------ 工具
def pad_edge(a):
    return np.pad(a, 1, mode="edge")


def _helm_cg(rhs, ax, ay, beta, iters=200, tol=1e-9):
    """矩阵无关 CG 解 -( div(1/rho grad p) - beta*p ) = -rhs。

    算子 A(q) = sum_faces w(q - q_nb) + beta*q 对称正定（beta>0 时零模态也非奇异）。
    之前用"全场平均 beta"做 DCT 预条件，在液区套了错算子，
    缺陷校正压不下去，残差进速度就炸；CG 每次迭代都在真算子上做，不会跑偏。
    """
    ny, nx = rhs.shape
    diag = 4.0 * 0.25 * (ax[:, 1:] + ax[:, :-1] + ay[1:, :] + ay[:-1, :]) + beta

    def A(q):
        qe = np.pad(q, ((0, 0), (0, 1)), mode="edge")[:, 1:]
        qw = np.pad(q, ((0, 0), (1, 0)), mode="edge")[:, :-1]
        qn = np.pad(q, ((0, 1), (0, 0)), mode="edge")[1:, :]
        qs = np.pad(q, ((1, 0), (0, 0)), mode="edge")[:-1, :]
        L = (ax[:, 1:] * (qe - q) + ax[:, :-1] * (qw - q)
             + ay[1:, :] * (qn - q) + ay[:-1, :] * (qs - q))
        return -L + beta * q

    b = -rhs
    x = np.zeros_like(rhs)
    r = b.copy()
    z = r / diag
    d = z.copy()
    rz = float((r * z).sum())
    bn = float(np.sqrt((b * b).sum())) + 1e-30
    for _ in range(iters):
        Ad = A(d)
        dAd = float((d * Ad).sum())
        if dAd <= 0:
            break
        al = rz / dAd
        x += al * d
        r -= al * Ad
        if float(np.sqrt((r * r).sum())) < tol * bn:
            break
        z = r / diag
        rz2 = float((r * z).sum())
        d = z + (rz2 / rz) * d
        rz = rz2
    return x


def solve_pressure_dirichlet(rhs, rhx, rhy, liq, pgas, p0=None,
                            iters=600, tol=1e-10):
    """ghost-fluid 投影：只在液相解 Poisson，界面气相侧给 Dirichlet p=p_g。

    为什么需要它：把可压性写成 beta*p 项（beta=fg/(rho_g c^2 dt^2)）时，
    界面带仍是一圈刚性壳 —— 实测液相本体速度恰好 -U/2、气相速度精确
    为 0、散度被劈到活塞和界面两端。改成"气相侧给 Dirichlet 压力"后，
    液相看到一个可让的自由边界，div u=0 的柱体里速度就只能是均匀的 U。

    离散（与 solve_pressure 同一约定 L(q)=sum_f w(q_nb-q)=rhs）：
        L_gf(x) = sum_liq w(x_nb-x) + sum_gas w(p_gas-x)
    CG 必须作用在**线性**算子上，所以把气相 Dirichlet 挪成右端项：
        A0(x) = sum_all w(x - x_nb)      x_nb=0 于气相侧（只留对角）
        A0(x) = -rhs + sum_gas w*p_gas
    """
    ny, nx = rhs.shape
    ax = 1.0 / rhx
    ay = 1.0 / rhy
    liq = liq.astype(bool)
    gas = ~liq
    wx = np.zeros((ny, nx + 1))
    wx[:, 1:-1] = np.where(liq[:, :-1] | liq[:, 1:], ax[:, 1:-1], 0.0)
    wy = np.zeros((ny + 1, nx))
    wy[1:-1, :] = np.where(liq[:-1, :] | liq[1:, :], ay[1:-1, :], 0.0)

    # 气相狄利克雷对右端项的贡献
    bgas = np.zeros((ny, nx))
    # x 向：面 j (1..nx-1) 连 W=j-1, E=j
    wxe = wx[:, 1:-1]
    w_WE = wxe * np.where(liq[:, :-1] & gas[:, 1:], pgas[:, 1:], 0.0)
    w_EW = wxe * np.where(gas[:, :-1] & liq[:, 1:], pgas[:, :-1], 0.0)
    bgas[:, :-1] += w_WE
    bgas[:, 1:] += w_EW
    wye = wy[1:-1, :]
    w_SN = wye * np.where(liq[:-1, :] & gas[1:, :], pgas[1:, :], 0.0)
    w_NS = wye * np.where(gas[:-1, :] & liq[1:, :], pgas[:-1, :], 0.0)
    bgas[:-1, :] += w_SN
    bgas[1:, :] += w_NS

    def A(q):
        qf = np.where(liq, q, 0.0)
        qe = np.pad(qf, ((0, 0), (0, 1)), mode="constant")[:, 1:]
        qw = np.pad(qf, ((0, 0), (1, 0)), mode="constant")[:, :-1]
        qn = np.pad(qf, ((0, 1), (0, 0)), mode="constant")[1:, :]
        qs = np.pad(qf, ((1, 0), (0, 0)), mode="constant")[:-1, :]
        r = (wx[:, 1:] * (qf - qe) + wx[:, :-1] * (qf - qw)
             + wy[1:, :] * (qf - qn) + wy[:-1, :] * (qf - qs))
        return r * liq

    b = ((-rhs + bgas) * liq).ravel()
    diag = np.where(liq, np.maximum(wx[:, 1:] + wx[:, :-1] + wy[1:, :] + wy[:-1, :], 1e-12), 1.0)
    x = (np.zeros((ny, nx)) if p0 is None else p0.copy())
    x = np.where(liq, x, 0.0).ravel()
    r = b - A(x.reshape(ny, nx)).ravel()
    z = r / diag.ravel()
    d = z.copy()
    rz = float((r * z).sum())
    b0 = max(float(np.abs(b).max()), 1e-30)
    res = float(np.abs(r).max()) / b0
    for _ in range(iters):
        if res < tol:
            break
        Ad = A(d.reshape(ny, nx)).ravel()
        dAd = float((d * Ad).sum())
        if dAd <= 0:
            break
        al = rz / dAd
        x = x + al * d
        r = r - al * Ad
        z = r / diag.ravel()
        rz2 = float((r * z).sum())
        d = z + (rz2 / rz) * d
        rz = rz2
        res = float(np.abs(r).max()) / b0
    q = np.where(liq, x.reshape(ny, nx), pgas)
    return q, res


def solve_pressure(rhs, rhx, rhy, p0=None, iters=10, tol=1e-12, beta=None):
    """变系数压力 Poisson：div((1/rho) grad p) = rhs（四边 Neumann）

    用 DCT 的常系数解做初值，再做缺陷校正。不能直接用常系数解：rho 在界面
    跨 10 倍，常系数解在气相会把速度过量修正 10 倍，一步就发散（实测 10 步到 1e6）。
    """
    ny, nx = rhs.shape
    ax = 1.0 / rhx                       # (ny,nx+1) 面
    ay = 1.0 / rhy                       # (ny+1,nx) 面
    inv_avg = float(np.mean(ax))
    p = np.zeros((ny, nx)) if p0 is None else p0.copy()

    def Lvar(q):
        qe = np.pad(q, ((0, 0), (0, 1)), mode="edge")[:, 1:]
        qw = np.pad(q, ((0, 0), (1, 0)), mode="edge")[:, :-1]
        qn = np.pad(q, ((0, 1), (0, 0)), mode="edge")[1:, :]
        qs = np.pad(q, ((1, 0), (0, 0)), mode="edge")[:-1, :]
        L = (ax[:, 1:] * (qe - q) + ax[:, :-1] * (qw - q)
             + ay[1:, :] * (qn - q) + ay[:-1, :] * (qs - q))
        if beta is not None:
            L = L - beta * q
        return L

    if beta is not None and float(np.max(beta)) > 1e3 * inv_avg:
        return _helm_cg(rhs, ax, ay, beta, iters=max(iters, 120))
    if False:
        # beta 在气/液之间跨 3~4 个量级，用"全场平均 beta"做 DCT 预条件子
        # 等于在液相里套了一个错的算子，8 次迭代根本压不下去（实测 50 步就炸）。
        # 这一步改成按格 local 的对角预条件（Jacobi），虽然慢但严格按本地耦合走。
        diag = 4.0 * inv_avg + beta
        for _ in range(max(iters, 60)):
            r = rhs - Lvar(p)
            if np.abs(r).max() < tol:
                break
            p = p + r / diag
        return p
    bm = 0.0 if beta is None else float(np.mean(beta))
    for _ in range(iters):
        r = rhs - Lvar(p)
        if np.abs(r).max() < tol:
            break
        p = p + poisson_neumann(r, nx, ny, alpha=inv_avg, beta=bm)
    return p


class ModelH:
    def __init__(self, nx=90, ny=140, radius=10.0, depth=70.0, y_start=1e6,
                 rho_l=1.0, rho_g=0.1, mu_l=0.1, mu_g=0.002,
                 sigma=0.01, eta=3.0, mobility=0.02,
                 rho_solid=3.0, g_acc=1e-4, v0=0.0, dt=0.05,
                 pen=1.0, clip_u=2.0, csf_sign=1.0, verbose=False):
        self.nx, self.ny = nx, ny
        self.R = float(radius)
        self.depth = float(depth)
        self.cy = float(y_start)
        self.cx = nx / 2.0
        self.vy = float(v0)
        self.rho_l, self.rho_g = rho_l, rho_g
        self.mu_l, self.mu_g = mu_l, mu_g
        self.rho_solid = rho_solid
        self.g_acc = g_acc
        self.sigma, self.eta = sigma, eta
        self.beta = 3.0 * sigma / (4.0 * eta)
        self.kappa = 3.0 * sigma * eta / 2.0
        self.M = mobility
        self.dt = dt
        self.pen = pen
        self.clip_u = clip_u
        self.csf_sign = csf_sign
        self.verbose = verbose

        self.Y, self.X = np.mgrid[0:ny, 0:nx].astype(float)
        # 场：phi, p 在中心 (ny,nx)；ux 在 x 面 (ny,nx+1)；uy 在 y 面 (ny+1,nx)
        self.phi = -np.tanh((self.Y - self.depth) / self.eta)
        self.p = np.zeros((ny, nx))
        self.ux = np.zeros((ny, nx + 1))
        self.uy = np.zeros((ny + 1, nx))
        self.chi = np.zeros((ny, nx))          # 固体体积分数
        self.Ubx = np.zeros((ny, nx + 1))
        self.Uby = np.zeros((ny + 1, nx))
        self.circle = np.zeros((ny, nx), dtype=bool)
        self._refresh_body()
        self.t = 0
        self.fx_hist, self.fy_hist, self.cy_hist, self.vy_hist = [], [], [], []
        self.phi0 = float(((self.phi + 1) * 0.5)[self.chi < 0.5].sum())

    # ------------------------------------------------------ 几何
    def set_lid(self, y0, v=0.0):
        """板状运动固体（活塞盖）：chi=1 于 Y>=y0，速度为 (0,v)。
        用来改变**域容积**——封闭刚箱里没有容积变化就压不动任何气体（见记录）。"""
        self.lid_on = True
        self.lid_y = float(y0)
        self.vy = float(v)
        self._lid_area = None
        self._refresh_body()
        return self

    def _refresh_body(self):
        if getattr(self, "lid_on", False):
            self.circle = np.zeros_like(self.chi, dtype=bool)
            self.chi = (self.Y >= self.lid_y).astype(float)
            self.solid = self.chi > 0.5
            self.Ubx[:] = 0.0
            self.Uby[:] = 0.0
            return
        if self.R <= 0:
            self.circle[:] = False
            self.chi[:] = 0.0
        else:
            r = np.hypot(self.X - self.cx, self.Y - self.cy)
            self.circle = r < self.R
            if getattr(self, "sharp_body", False):
                # 锐利掩模：chi 只有 0/1。tanh 过渡环的问题不是"不够光滑"，
                # 而是那圈被罚的流体本身就是一块多孔海绵：阻力 ~ rho*lam*V_ring*U，
                # 与速度成正比、与 mu 无关（实测 cil 的终端速度不随 mu_g 变，只随
                # rho_solid 变，F 恒等于 m*g —— 就是这块海绵把圆柱托住了）。
                self.chi = (r < self.R).astype(float)
            else:
                w = 1.25
                self.chi = np.clip(0.5 * (1.0 - np.tanh((r - self.R) / w)), 0.0, 1.0)
        self.solid = self.chi > 0.5
        self.Ubx[:] = 0.0
        self.Uby[:] = 0.0

    # ------------------------------------------------------ 相场
    def _lap_phi(self, a):
        ap = pad_edge(a)
        return (ap[1:-1, 2:] + ap[1:-1, :-2] + ap[2:, 1:-1] + ap[:-2, 1:-1]
                - 4.0 * ap[1:-1, 1:-1])

    def _grad_phi(self, a):
        ap = pad_edge(a)
        gx = 0.5 * (ap[1:-1, 2:] - ap[1:-1, :-2])
        gy = 0.5 * (ap[2:, 1:-1] - ap[:-2, 1:-1])
        return gx, gy

    def mu_of(self, phi):
        return 4.0 * self.beta * phi * (phi * phi - 1.0) - self.kappa * self._lap_phi(phi)

    def csf_force(self, phi):
        gx, gy = self._grad_phi(phi)
        gm = np.hypot(gx, gy) + 1e-12
        nx_, ny_ = gx / gm, gy / gm
        npx = pad_edge(nx_)
        npy = pad_edge(ny_)
        divn = (0.5 * (npx[1:-1, 2:] - npx[1:-1, :-2])
                + 0.5 * (npy[2:, 1:-1] - npy[:-2, 1:-1]))
        kap = -divn
        for _ in range(int(getattr(self, "ksmooth", 0))):
            ap = np.pad(kap, 1, mode="edge")
            kap = 0.25 * (ap[1:-1, 2:] + ap[1:-1, :-2] + ap[2:, 1:-1] + ap[:-2, 1:-1]) \
                + 0.5 * ap[1:-1, 1:-1]
        c = self.csf_sign * 0.5 * self.sigma * kap
        return c * gx, c * gy

    def _flux(self, ph, u, axis, rev=False):
        """MAC 面上的通量 phi*u。rev=True 时取反向迎风（MacCormack 校正步用）"""
        if axis == 1:
            f = np.zeros((ph.shape[0], ph.shape[1] + 1))
            ul = u[:, 1:-1]
            left = ph[:, :-1]
            right = ph[:, 1:]
            up = np.where(ul > 0, left, right)
            if rev:
                up = np.where(ul > 0, right, left)
            f[:, 1:-1] = ul * up
        else:
            f = np.zeros((ph.shape[0] + 1, ph.shape[1]))
            ul = u[1:-1, :]
            low = ph[:-1, :]
            high = ph[1:, :]
            up = np.where(ul > 0, low, high)
            if rev:
                up = np.where(ul > 0, high, low)
            f[1:-1, :] = ul * up
        return f

    def _div_flux(self, ph, uxf, uyf, rev=False):
        fx = self._flux(ph, uxf, 1, rev)
        fy = self._flux(ph, uyf, 0, rev)
        return (fx[:, 1:] - fx[:, :-1]) + (fy[1:, :] - fy[:-1, :])

    def advance_phi(self, uxf, uyf):
        """守恒输运 + CH 松弛。面速度取 MAC 速度，div(phi u) 零插值，
        守恒性由通量形式本身保证（这是它比 LBM 版本强的地方）。"""
        phi, dt = self.phi, self.dt
        p_pred = phi - dt * self._div_flux(phi, uxf, uyf, rev=False)
        p_corr = p_pred - dt * self._div_flux(p_pred, uxf, uyf, rev=True)
        # phi 是**体积分数**，必须用随体型 ∂phi/∂t + u·grad(phi) = 0。
        # 通量形式给的是 ∂phi/∂t + div(phi u) = 0，两者差 phi*div(u)：
        # 均匀压缩(div u = -a)时通量形式把气相 phi 一路推到 -1 以下，
        # 被裁剪掉的那部分就是气泡"体积流失"的物理根源。
        # 修正必须加在 p_pred/p_corr 上（否则下一步的极值保持器会把它裁掉）；
        # 不可压时 div u = 0，这一项恒为零，所有已验证结果不受影响。
        divu = ((uxf[:, 1:] - uxf[:, :-1]) + (uyf[1:, :] - uyf[:-1, :]))
        if np.any(divu != 0.0):
            corr = dt * phi * divu
            p_pred = p_pred + corr
            p_corr = p_corr + corr
        phi_new = 0.5 * (phi + p_corr)
        phi_new = np.clip(phi_new, np.minimum(phi, p_pred), np.maximum(phi, p_pred))
        mu = self.mu_of(phi_new)
        phi_new = phi_new + dt * self.M * self._lap_phi(mu)
        phi_new = np.clip(phi_new, -1.05, 1.05)
        # 气相 EOS：先用新的 phi 推进气体质量、刷新 rho_g，
        # 再让下面的质量修正看到"密度已经变了"，它才不会把压缩当成泄漏。
        if getattr(self, "gas_eos", False) and getattr(self, "eos_refresh_in_phi", True):
            self._advect_gas(uxf, uyf, phi_new)
        # ---- 界面质量修正（必须放在所有裁剪之后）----
        # 纯 CH 扩散(无对流) 300 步漂移 0.000% -> CH 那一步是守恒的；
        # 泄漏全部来自两处逐点裁剪：MacCormack 的极值保持器和这里的 +-1.05。
        # 实测 max|phi| 恒为 1.050（说明 +-1.05 这一刀一直在切），
        # 被切掉的量集中在气泡界面带上，对只有几百格的"气相体积"就是 7~12%。
        # 把亏空按界面权重 w=1-phi^2 就地还回界面带，Σphi 按构造严格守恒。
        if getattr(self, "phi_fix", True):
            w = np.where(np.abs(phi_new) < 0.999, 1.0 - phi_new * phi_new, 0.0) * (1.0 - self.chi)
            sw = float(w.sum())
            if sw > 1e-9:
                # 守恒量必须是"质量"而不是"体积分"：
                #   rho = rho_g + 0.5(phi+1)(rho_l-rho_g)
                # 气相被压缩时体积分**应该**变小（那是物理），
                # 若强行钉住 Σphi，气体就永远压不动（这是接 EOS 前必须改的一刀）。
                # 只守恒**液相体积**（=液相质量，液相不可压），而且只在流体格上记账：
                #   - 用"混合质量"记账会连带钉住气相体积（rho_g 是上一刻的值），
                #     表现为界面死活不动（活塞压了 4000 步 V 恒 123.000、p 无处泄、
                #     p 每步 +1 累积到 1e3 级然后炸）。
                #   - 气相质量由 _advect_gas 单独精确守恒（漂移 0.0000%），
                #     气相体积必须自由，rho_g 才能升上去。
                # 记账**不能**用 (1-chi) 屏蔽固体格：活塞吃掉一列液体的瞬间，
                # 那部分液体不是消失了，而是被冻结在固体格里（固体格里 phi 仍
                # 由外插保持为 +1）。若把它从记账里剔除，账本认为"液相体积应该
                # 不变"，于是界面被按在原地无法跟着活塞下沉（实测 V 恒 123.000）。
                # 全域记账时，固体格里那份液相仍在总数里，界面必须下沉同样的
                # 距离才能让总和不变 —— 这正是不可压液相该有的行为。
                # 记账口径：液相体积在**流体域**里是常数（液相不可压；活塞下沉时
                # 界面同步下沉，液层厚度不变）。所以守恒目标是**一个存下来的常数
                # Vliq_ref**，不能拿"本步的 m_old"当目标 —— 二者用的都是同一套
                # 新 chi，活塞刚吃掉的那一列在两边同时消失，差值里根本看不到，
                # 于是账本认为"什么都没发生"，界面被按在原地（实测 V 恒 123.000）。
                # 活塞是**部分占据**一格：chi 是离散的（整格算固体），但活塞位置
                # 是连续的。若记账只用离散 chi，体积只能"整行整行"地跳（实测
                # V = 117.00 -> 111.00 -> 105.02 台阶状）。这里用活塞位置的
                # 分数占据 chi_frac 记账，界面就能连续跟随活塞下沉。
                if getattr(self, "lid_on", False):
                    # chi = (Y >= lid_y)：固体在**上**侧。格心 Y 的格子占
                    # [Y-0.5, Y+0.5]，被活塞盖住的长度 = clip(Y+0.5-lid_y, 0, 1)。
                    # 之前写成 clip(lid_y - Y,0,1) 方向反了（算的是活塞下面那半），
                    # 于是记账区域镜像，界面反而以 2 倍速率下沉、气相只收缩一半。
                    chi_frac = np.clip(self.Y + 0.5 - self.lid_y, 0.0, 1.0)
                else:
                    chi_frac = self.chi
                fl = 1.0 - chi_frac
                m_new = float((0.5 * (phi_new + 1.0) * fl).sum())
                if getattr(self, "Vliq_ref", None) is None:
                    self.Vliq_ref = float((0.5 * (phi + 1.0) * fl).sum())
                d = self.Vliq_ref - m_new
                if getattr(self, "phi_fix_mode", "normal") == "normal":
                    # 法向平移式修正：Δφ = c|∇φ| 等价于界面沿法向平移 c，
                    # 是"界面整体前进"而不是"带变厚"。用 w=1-φ² 就地补的旧做法
                    # 把量加在带内两侧 -> 带变厚、界面不动（实测 V 恒 123.000），
                    # 关掉又丢掉全部亏空（界面只走活塞的 1/3）。这里按
                    # ΔV_liq = 0.5*c*Σ|∇φ| 反解 c，保证 Σ(φ+1)/2 严格守恒。
                    gx, gy = self._grad_phi(phi_new)
                    gm = np.sqrt(gx * gx + gy * gy) * fl
                    den = 0.5 * float(gm.sum())
                    if den > 1e-12:
                        phi_new = phi_new + (d / den) * gm
                        phi_new = np.clip(phi_new, -1.05, 1.05)
                else:
                    phi_new = phi_new + (2.0 * d / sw) * w
        # 固体区（含动活塞 chi）里的 phi 必须由流体侧外插维持：
        # 活塞格若被当成普通格去对流/扩散，phi 会从 +1 掉到 0.4 左右，
        # 于是"被吃掉的液体"没以 +1 冻结在固体格里，体积账对不上
        # （实测气相体积只按几何速率的一半收缩）。
        m_sol = self.solid | (self.chi > 0.5)
        if m_sol.any():
            w = (~m_sol).astype(float)
            num = np.zeros_like(phi_new)
            den = np.zeros_like(phi_new)
            # 注意：这里不能用 np.roll（周期），否则底壁会拿到顶壁的空气相，
            # 在墙上凭空造出一条界面
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = np.pad(phi_new * w, 1, mode="edge")
                r_ = np.pad(w, 1, mode="edge")
                num += q[1 + dy:1 + dy + w.shape[0], 1 + dx:1 + dx + w.shape[1]]
                den += r_[1 + dy:1 + dy + w.shape[0], 1 + dx:1 + dx + w.shape[1]]
            ext = num / np.maximum(den, 1e-9)
            phi_new = np.where(m_sol & (den > 0), ext, phi_new)
        return phi_new

    # ------------------------------------------------------ 一步
    def _face(self, a, axis):
        """中心量 -> 面量。axis=1: (ny,nx)->(ny,nx+1)；axis=0: (ny,nx)->(ny+1,nx)"""
        if axis == 1:
            f = np.zeros((a.shape[0], a.shape[1] + 1))
            f[:, 1:-1] = 0.5 * (a[:, :-1] + a[:, 1:])
            f[:, 0] = a[:, 0]
            f[:, -1] = a[:, -1]
        else:
            f = np.zeros((a.shape[0] + 1, a.shape[1]))
            f[1:-1, :] = 0.5 * (a[:-1, :] + a[1:, :])
            f[0, :] = a[0, :]
            f[-1, :] = a[-1, :]
        return f

    @staticmethod
    def _upwx(a, u):
        dm = a - np.roll(a, 1, 1)
        dm[:, 0] = 0.0
        dp = np.roll(a, -1, 1) - a
        dp[:, -1] = 0.0
        return u * np.where(u > 0, dm, dp)

    @staticmethod
    def _upwy(a, u):
        dm = a - np.roll(a, 1, 0)
        dm[0, :] = 0.0
        dp = np.roll(a, -1, 0) - a
        dp[-1, :] = 0.0
        return u * np.where(u > 0, dm, dp)

    # ================= 气相状态方程（局部压力，不做任何体积统计）=================
    def enable_gas_eos(self, cg2=None, rho_g0=None):
        """打开气相 EOS。压力由**本地**密度给出：p_g = cg2 * rho_g(x)。
        气体质量 M_g = rho_g * phi_g（phi_g=(1-phi)/2）用与 phi 同一套
        通量格式守恒输运，于是：
            气腔被压小 -> 总面积缩小、M_g 不变 -> rho_g 升 -> p_g 升
        全程不出现任何"总体积/总质量相除"的统计式子。
        """
        self.rho_g0 = float(self.rho_g if rho_g0 is None else rho_g0)
        self.cg2 = float(self.rho_g0 / 3.0 if cg2 is None else cg2)
        self.gas_eos = True
        self.pg0 = self.cg2 * self.rho_g0              # 初始气压
        fg = np.clip((1.0 - self.phi) * 0.5, 0.0, 1.0)
        self.mg = self.rho_g0 * fg                     # 气体质量场
        self.rho_g = np.full_like(self.phi, self.rho_g0)
        self.pg = np.full_like(self.phi, self.pg0)
        return self

    def _advect_gas(self, uxf, uyf, phi_new=None):
        """守恒输运气体质量，再由 rho_g = mg/phi_g 得到本地密度与压力。

        phi_new 由调用方传入（advance_phi 里新算出的 phi）。必须先用**新的**
        phi 更新 rho_g，再让界面质量修正去算质量亏空：否则压缩造成的
        体积缩小会被当成"质量流失"被补回来，气体永远压不动（实测强冲击下
        气泡反而胀大 3%）。
        """
        mg = self.mg
        p_pred = mg - self.dt * self._div_flux(mg, uxf, uyf)
        p_corr = p_pred - self.dt * self._div_flux(p_pred, uxf, uyf, rev=True)
        mg_new = 0.5 * (mg + p_corr)
        mg_new = np.clip(mg_new, np.minimum(mg, p_pred), np.maximum(mg, p_pred))
        # 先截负再修正：顺序反了会把被截掉的负量算成"新增气体"（实测 3.1%/2400 步）
        mg_new = np.maximum(mg_new, 0.0)
        # 用乘性再标定收尾：加性修补后若仍有负格，最后的 max(,0) 会把负量
        # 变成"新增气体"（实测 +3.1%/2400 步）；乘性标定既保正又严格守恒。
        tot_old = float(mg.sum())
        mg_new = np.maximum(mg_new, 0.0)
        tot_new = float(mg_new.sum())
        if tot_old > 1e-12 and tot_new > 1e-12:
            mg_new = mg_new * (tot_old / tot_new)
        self.mg = mg_new
        ph = self.phi if phi_new is None else phi_new
        fg = np.clip((1.0 - ph) * 0.5, 0.0, 1.0)
        rg = np.where(fg > 0.02, self.mg / np.maximum(fg, 0.02), self.rho_g0)
        rg = np.clip(rg, 0.05 * self.rho_g0, 200.0 * self.rho_g0)
        # ---- 气相准静态松弛（关掉 = 老行为）----
        # 云图暴露的问题：活塞压下来时只有界面下 1~2 格的 rho_g 被挤高（0.5->1.44），
        # 气相主体仍旧 0.5。原因是这套求解里**气相没有速度修正**（p_g 近乎均匀，
        # grad p_g≈0 => u_gas≡0），声波抹平压力的机制不存在，压缩只能堆在界面层。
        # 真实气垫的声学时间 ~ L/c_s 远小于流动时间，故按准静态处理：
        # 把气相区内的 rho_g 向"按气量守恒得到的均匀值"松弛，再做乘性标定保证
        # Σmg 严格不变。压力仍是 p=c_s^2*rho_g **逐格本地**算，不做体积统计。
        a = float(getattr(self, "gas_relax", 0.0))
        if a > 0.0:
            core = np.clip((fg - 0.5) * 2.0, 0.0, 1.0)      # 纯气相内部权重
            if float(core.sum()) > 1e-9:
                # 必须**按连通气团**分别松弛：全域松弛等于把所有气团的密度拉向
                # 同一个平均值，开放大气（压力≈p0）会把封闭气囊一起钉在 p0 上——
                # 实测入水算例气囊体积 137->110 格（-20%），压力只从 1.019 升到
                # 1.023（等温应为 1.245），压缩量全被"漏"到大气里去了。
                # 这正是"依赖体积统计"的那类错误，只是换了个地方。
                from scipy import ndimage as _ndi
                lab, nlab = _ndi.label(core > 0.5)
                rgn = rg.copy()
                for i in range(1, nlab + 1):
                    m = lab == i
                    vg = float((fg * m).sum())
                    if vg < 1e-9:
                        continue
                    mgc = float((self.mg * m).sum())
                    rgn = np.where(m, rgn + a * (mgc / vg - rgn), rgn)
                    # 松弛只在该气团内部重新分配：把它自己的气量严格还回去，
                    # 不同气团之间一根针都不许漏
                    s = float((rgn * fg * m).sum())
                    if s > 1e-30:
                        rgn = np.where(m, rgn * (mgc / s), rgn)
                # 只在真气相格（fg>0.02）改写 mg：fg 极小的格子里 rg 是被 clip
                # 成 rho_g0 的，写回去等于凭空增减气体（实测活塞 1200 步气量
                # 漂 0.43%）；旧版靠最后那次全域标定把这份亏空掩盖掉了。
                self.mg = np.where(fg > 0.02, rgn * fg, self.mg)
        self.rho_g = rg
        self.pg = self.cg2 * rg

    def step(self):
        nx, ny, dt = self.nx, self.ny, self.dt
        rho = self.rho_g + 0.5 * (self.phi + 1.0) * (self.rho_l - self.rho_g)
        rho = np.maximum(rho, 1e-3)
        muv = self.mu_g + 0.5 * (self.phi + 1.0) * (self.mu_l - self.mu_g)

        # 面密度用算术平均（动量方程的惯用取法；换成调和平均 2ab/(a+b)
        # 在 10:1 跳跃面上更糟：气相被 1/0.18 放大，20:1 时 t=1.1 就炸）。
        rhx = self._face(rho, 1)
        rhy = self._face(rho, 0)
        nux = self._face(muv / rho, 1)
        nuy = self._face(muv / rho, 0)

        ucx = 0.5 * (self.ux[:, :-1] + self.ux[:, 1:])
        ucy = 0.5 * (self.uy[:-1, :] + self.uy[1:, :])

        # 变粘性应力 div(mu*(grad u + grad u^T))，在中心算 τ 再散度，
        # 不能写成 nu_avg*lap(u)：mu 在界面跨 75 倍，漏掉的 grad(mu)·grad(u)
        # 项就是界面上的一个自激力（任何小扰动都被放大）。
        def dcentral(a, axis):
            ap = np.pad(a, 1, mode="edge")
            if axis == 1:
                return 0.5 * (ap[1:-1, 2:] - ap[1:-1, :-2])
            return 0.5 * (ap[2:, 1:-1] - ap[:-2, 1:-1])


        def div_tau(uc, vc, mc):
            q = np.pad(uc, ((1, 1), (0, 0)), mode="edge")
            dudy = 0.5 * (q[2:, :] - q[:-2, :])
            q = np.pad(vc, ((0, 0), (1, 1)), mode="edge")
            dvdx = 0.5 * (q[:, 2:] - q[:, :-2])
            txx = 2.0 * mc * self._dx(self.ux, 1)
            tyy = 2.0 * mc * self._dx(self.uy, 0)
            txy = mc * (dudy + dvdx)
            q = np.pad(txx, ((0, 0), (1, 1)), mode="edge")
            fx = 0.5 * (q[:, 2:] - q[:, :-2])
            q = np.pad(txy, ((1, 1), (0, 0)), mode="edge")
            fx = fx + 0.5 * (q[2:, :] - q[:-2, :])
            q = np.pad(txy, ((0, 0), (1, 1)), mode="edge")
            fy = 0.5 * (q[:, 2:] - q[:, :-2])
            q = np.pad(tyy, ((1, 1), (0, 0)), mode="edge")
            fy = fy + 0.5 * (q[2:, :] - q[:-2, :])
            return fx, fy

        if getattr(self, "force_mode", "csf") == "kort":
            # 平衡式（well-balanced）：F = mu*grad(phi)，mu 是同一个离散自由能的变分导数。
            # 与 -phi*grad(mu) 只差一个 grad(phi*mu)，而投影法把梯度部分整块吸进压力，
            # 所以两者在 Model H 里严格等价；但 mu*grad(phi) 与离散能量相容，
            # 界面附近没有残余环流（CSF 的 kappa 用中心差分算，网格尺度噪声会驱动
            # 寄生流，密度比 10:1 时气相被放大 10 倍，20 个时间单位就发散）。
            _mu = self.mu_of(self.phi)
            _gx, _gy = self._grad_phi(self.phi)
            Fsx, Fsy = _mu * _gx, _mu * _gy
        else:
            Fsx, Fsy = self.csf_force(self.phi)
        if getattr(self, "fsmooth", False):
            # 界面力做一次 [1,2,1]/4 平滑：抑制 CSF 在欠分辨界面上的高频噪声
            for A in (Fsx, Fsy):
                A[...] = 0.25 * (np.roll(A, 1, 0) + 2 * A + np.roll(A, -1, 0))
                A[...] = 0.25 * (np.roll(A, 1, 1) + 2 * A + np.roll(A, -1, 1))
        # 变粘性应力散度（中心量）
        dudx = self._dx(self.ux, 1)
        dvdy = self._dx(self.uy, 0)
        dudy = 0.5 * (np.pad(ucx, ((1, 1), (0, 0)), mode="edge")[2:, :]
                      - np.pad(ucx, ((1, 1), (0, 0)), mode="edge")[:-2, :])
        dvdx = 0.5 * (np.pad(ucy, ((0, 0), (1, 1)), mode="edge")[:, 2:]
                      - np.pad(ucy, ((0, 0), (1, 1)), mode="edge")[:, :-2])
        txx = 2.0 * muv * dudx
        tyy = 2.0 * muv * dvdy
        txy = muv * (dudy + dvdx)
        visx, visy = div_tau(ucx, ucy, muv)

        # 中心处"单位质量加速度"
        ax = (-(self._upwx(ucx, ucx) + self._upwy(ucx, ucy))
              + visx / rho + Fsx / rho)
        ay = (-(self._upwx(ucy, ucx) + self._upwy(ucy, ucy))
              + visy / rho + Fsy / rho - self.g_acc)

        ux = self.ux.copy()
        uy = self.uy.copy()
        # 面动量更新（对流/粘性：邻格平均；压力：面两侧差分）
        ax_f = np.zeros((ny, nx + 1))
        ax_f[:, 1:-1] = 0.5 * (ax[:, :-1] + ax[:, 1:])
        ay_f = np.zeros((ny + 1, nx))
        ay_f[1:-1, :] = 0.5 * (ay[:-1, :] + ay[1:, :])

        ux[:, 1:-1] += dt * ax_f[:, 1:-1]
        uy[1:-1, :] += dt * ay_f[1:-1, :]

        # 投影前的压力梯度式是 -grad p/rho，所以先按 -dt grad p / rho 走一步
        gpx = np.zeros((ny, nx + 1))
        gpx[:, 1:-1] = self.p[:, 1:] - self.p[:, :-1]
        gpy = np.zeros((ny + 1, nx))
        gpy[1:-1, :] = self.p[1:, :] - self.p[:-1, :]
        # no_prepcorr 只在**无重力**时合法：跳过减旧压力梯度等于把 p 当参考零点重置，
        # 于是每一步都要重新"造"出整条静水压降 grad p = rho*g，p 无界累积。
        # 活塞算例 g=0，看不出问题；一旦 g≠0，实测 400 步内 p 涨到 1e8（solid_bc=False）
        # 或静水梯度放大 120 倍（solid_bc=1），自由体被迫上浮。
        _npc = getattr(self, "no_prepcorr", False) and abs(self.g_acc) < 1e-14
        if not _npc:
            ux -= dt * gpx / rhx
            uy -= dt * gpy / rhy

        ux[:, 0] = ux[:, -1] = 0.0
        uy[0, :] = uy[-1, :] = 0.0

        # 惩罚固体（Brinkman）：控制体里按体积分数抬到刚体速度
        chi_x = self._face(self.chi, 1)
        chi_y = self._face(self.chi, 0)
        chi_x[:, 0] = chi_x[:, -1] = 1.0
        chi_y[0, :] = chi_y[-1, :] = 1.0
        Ux = self._face(self.Ubx_c(), 1)
        Uy = self._face(self.Uby_c(), 0)
        # ---- 动固体壁面：投影前把界面上的面速度直接钉成壁面速度 ----
        # 为什么必须这么做：惩罚是在**投影之后**做的（投影会往固体里塞速度），
        # 于是 u* 里根本没有活塞速度，投影看到 div=0 就把整个液柱按死，
        # 只剩最后一层面被惩罚拖到 -U/2 —— 实测液相本体恰好 -U/2、气相精确 0。
        # 正确做法是像 MAC 的动壁那样：贴着固体的面速度 = 壁面速度（Dirichlet），
        # 并把该面从压力耦合里剔掉（w=0），让散度把体积推到气相去。
        if getattr(self, "solid_bc", False):
            # chi_x/chi_y 是**面**上的平均，判断"面是否贴固体"要用两侧的格值
            cR = np.pad(self.chi, ((0, 0), (0, 1)), mode="edge")
            cL = np.pad(self.chi, ((0, 0), (1, 0)), mode="edge")
            mx = (cL > 0.5) | (cR > 0.5)
            cN = np.pad(self.chi, ((0, 1), (0, 0)), mode="edge")
            cS = np.pad(self.chi, ((1, 0), (0, 0)), mode="edge")
            my_ = (cS > 0.5) | (cN > 0.5)
            # 壁面速度取**固体侧**的值（面平均会给出 U/2）
            Ubx_c = self.Ubx_c()
            Uby_c = self.Uby_c()
            Ubx_cR = np.pad(Ubx_c, ((0, 0), (0, 1)), mode="edge")
            Ubx_cL = np.pad(Ubx_c, ((0, 0), (1, 0)), mode="edge")
            Ux_wall = np.where(cR > 0.5, Ubx_cR, Ubx_cL)
            Uby_cN = np.pad(Uby_c, ((0, 1), (0, 0)), mode="edge")
            Uby_cS = np.pad(Uby_c, ((1, 0), (0, 0)), mode="edge")
            Uy_wall = np.where(cN > 0.5, Uby_cN, Uby_cS)
            ux = np.where(mx, Ux_wall, ux)
            uy = np.where(my_, Uy_wall, uy)
            self._wall_x, self._wall_y = mx, my_
            self._Uwall_x, self._Uwall_y = Ux_wall, Uy_wall
            if getattr(self, "solid_bc", 1) == 1:
                # 变体 1（半格 Neumann）：壁面权重置 0、免惩罚
                rhx_s = np.where(mx, 1e30, rhx)
                rhy_s = np.where(my_, 1e30, rhy)
                chi_x = np.where(mx, 0.0, chi_x)
                chi_y = np.where(my_, 0.0, chi_y)
            else:
                # 变体 2（通量法）：权重不动，让压力能穿过壁面格；
                # 壁面速度只作为 u* 上的已知通量进入散度，固体格的 div 仍被
                # (1-chi) 屏蔽，所以固体不参与不可压约束，不会跟活塞打架。
                rhx_s, rhy_s = rhx, rhy
        else:
            rhx_s, rhy_s = rhx, rhy
            self._wall_x = self._wall_y = None
        # 投影：div u = 0
        div = ((ux[:, 1:] - ux[:, :-1]) + (uy[1:, :] - uy[:-1, :])) / dt
        # 固体格不参与不可压约束：惩罚已经把那里的速度钉成刚体速度，
        # 若还要求它 div=0，压力方程就去修一个本来不该修的散度，
        # 每次迭代都往固壁附近注入速度，几十步就炸。
        if getattr(self, "mask_div", True):
            div = div * (1.0 - self.chi)
        beta_eos = None
        if getattr(self, "gas_eos", False) and getattr(self, "eos_couple", False):
            # 低马赫投影：气相允许可压缩，dp 由本地 EOS 定
            #   div(1/rho grad dp) - dp/(rho_g c_g^2 dt^2) = div(u*)/dt
            # 液体里 beta=0（严格不可压），界面把两侧耦合成一个绝对压力水平。
            fg_ = np.clip((1.0 - self.phi) * 0.5, 0.0, 1.0)
            # 只在 fg>0.9 的纯气相格打开可压性：界面带上"半可压"会吃掉散度，
            # 压力水平随之漂移（实测 p_proj/p_EOS 偏到 1.38）。
            # 只能在界面带上连续取值：若只在 fg>0.9 打开，界面带就成了刚性壳，
            # 气腔内随便可压、界面一步不动（实测 V 恒等于 337.29）。
            bmask = fg_
            beta_eos = bmask / (np.maximum(self.rho_g, 1e-3)
                                * max(self.cg2, 1e-9) * dt * dt)
        self.gf_res = None
        if (getattr(self, "gas_eos", False) and getattr(self, "eos_couple", False)
                and getattr(self, "gf_dirichlet", False)):
            fg_d = np.clip((1.0 - self.phi) * 0.5, 0.0, 1.0)
            solid = self.chi > 0.5
            gas = (fg_d > 0.5) & (~solid)
            liq = (~gas) & (~solid)
            if gas.any() and liq.any():
                # 必须解**增量** dp，不能解绝对压力：
                # 气相的绝对压力是 EOS 定的（p_g），若直接解 p 再取 p-p_old，
                # 第一步为了把液柱从 0 加速到 -U 会解出 p~59，第二步气相把绝对
                # 水平钉回 0.084，dp=-59 -> 速度被踢 3.0，整根液柱瞬间归零。
                # 增量形式下：Dirichlet 值 = p_g(now) - p(old)，div=0 时 dp=0，不动。
                pgas_dir = np.where(gas, self.pg - self.p, 0.0)
                p_inc, res = solve_pressure_dirichlet(
                    div, rhx_s, rhy_s, liq, pgas_dir, p0=None, iters=600, tol=1e-10)
                self.gf_res = res
                dp = p_inc
                self.p = self.p + p_inc
            else:
                dp = solve_pressure(div, rhx, rhy, iters=8, beta=beta_eos)
                self.p = self.p + dp
        else:
            dp = solve_pressure(div, rhx, rhy, iters=8, beta=beta_eos)
            self.p = self.p + dp
        gpx[:, 1:-1] = dp[:, 1:] - dp[:, :-1]
        gpy[1:-1, :] = dp[1:, :] - dp[:-1, :]
        ux -= dt * gpx / rhx
        uy -= dt * gpy / rhy
        ux[:, 0] = ux[:, -1] = 0.0
        uy[0, :] = uy[-1, :] = 0.0

        if getattr(self, "pen_before", False):
            lam = self.pen / dt
            ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
            uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)

        # 惩罚必须放在投影之后：投影会往固体里塞速度（dp 在固壁附近很大），
        # 若先惩罚再投影，固体内残留的速度又多又假，受力全靠它算，结果完全不对
        # （实测自由下落慢了 16 倍，Fy 恰好等于 m*g）。
        lam = self.pen / dt
        ux_pred, uy_pred = ux, uy
        ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
        uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)
        if getattr(self, "_wall_x", None) is not None:
            # 惩罚用的 Ux 是**面平均**，贴着固体的面上等于 U/2；投影后再钉回壁速，
            # 否则面速度被拉回 U/2，界面散度每步重新注入（实测 p 振荡到 ±300）。
            ux = np.where(self._wall_x, self._Uwall_x, ux)
            uy = np.where(self._wall_y, self._Uwall_y, uy)
        ux[:, 0] = ux[:, -1] = 0.0
        uy[0, :] = uy[-1, :] = 0.0
        self.ux, self.uy = ux, uy

        if getattr(self, "lid_on", False):
            self.lid_y += self.vy * dt
            self._refresh_body()
            # 体积预算：被固体盖住的格子原来装的是液体，这部分质量必须从
            # 流体的质量目标里扣掉。否则模型认为"体积没变、不用压缩"，
            # 界面就永远不动（实测 4000 步 V 一丝不变，液相速度只有 U/2）。
            a_new = float(self.chi.sum())
            dA = 0.0 if getattr(self, "_lid_area", None) is None else (a_new - self._lid_area)
            self._lid_area = a_new
            self.mass_shift = -self.rho_l * dA
        # 受力：惩罚过程从流体拿走的动量
        if self.R > 0:
            # 受力用表面应力积分：F = -int_body grad p dV + int_body div(tau) dV。
            # 用惩罚动量交换算力不行：固体格里 u 已被钉成刚体速度，
            # 差值只反映"这一步想让刚体走多快"，实测恒等于 m*g（圆柱悬停不落）。
            bm = self.chi > 0.5
            # 固体格的压力在 solid_bc=1 下**不参与压力方程**（壁面权重被置 1e30），
            # 那里的 p 停留在初值，梯度是纯噪声。直接对 bm 求和等于把噪声当
            # 一坨巨大的虚假浮力加在物体上 —— 实测入水圆柱不落反升、vy 在
            # ±0.01 间反复变号。正确做法：把 p 从流体侧沿法向外插进固体格
            # （与 phi 的处理一致），再积分 grad(p_ext)；对静止压力场，
            # 由散度定理它精确给出浮力。
            pex = self.p.copy()
            fm = (~bm).astype(float)
            for _ in range(6):
                num = np.zeros_like(pex); den = np.zeros_like(pex)
                for sh, ax in (((1, 0), 0), ((-1, 0), 0), ((0, 1), 1), ((0, -1), 1)):
                    ps = np.roll(pex, sh[0] if ax == 0 else sh[1], axis=ax)
                    fs = np.roll(fm, sh[0] if ax == 0 else sh[1], axis=ax)
                    if ax == 1:
                        ps[:, 0] = ps[:, -1] = pex[:, 0]; fs[:, 0] = fs[:, -1] = 0.0
                    else:
                        ps[0, :] = ps[-1, :] = pex[0, :]; fs[0, :] = fs[-1, :] = 0.0
                    num += ps * fs; den += fs
                ok = bm & (den > 0)
                pex = np.where(ok, num / np.maximum(den, 1e-12), pex)
                fm = np.where(ok, 0.0, fm)
            gpx_c = np.zeros_like(self.p)
            gpy_c = np.zeros_like(self.p)
            gpx_c[:, 1:-1] = 0.5 * (pex[:, 2:] - pex[:, :-2])
            gpy_c[1:-1, :] = 0.5 * (pex[2:, :] - pex[:-2, :])
            self.fx = float(-gpx_c[bm].sum() + visx[bm].sum())
            self.fy = float(-gpy_c[bm].sum() + visy[bm].sum())
            m = self.rho_solid * np.pi * self.R ** 2
            self.vy += (self.fy - m * self.g_acc) / m * dt
            self.cy += self.vy * dt
            self._refresh_body()
            self.fx_hist.append(self.fx)
            self.fy_hist.append(self.fy)
            self.cy_hist.append(self.cy)
            self.vy_hist.append(self.vy)

        self.phi = self.advance_phi(ux, uy)
        if getattr(self, "gas_eos", False) and not getattr(self, "eos_refresh_in_phi", True):
            self._advect_gas(ux, uy, self.phi)
        self.t += 1

    @staticmethod
    def _face_h(a, axis):
        """调和平均到面：2ab/(a+b)"""
        ap = np.pad(a, 1 if axis == 0 else 0, mode="edge") if axis == 0 else a
        if axis == 1:
            l = a[:, :-1]
            r = a[:, 1:]
            f = np.zeros((a.shape[0], a.shape[1] + 1))
            f[:, 1:-1] = 2.0 * l * r / np.maximum(l + r, 1e-12)
            f[:, 0] = a[:, 0]
            f[:, -1] = a[:, -1]
            return f
        l = a[:-1, :]
        r = a[1:, :]
        f = np.zeros((a.shape[0] + 1, a.shape[1]))
        f[1:-1, :] = 2.0 * l * r / np.maximum(l + r, 1e-12)
        f[0, :] = a[0, :]
        f[-1, :] = a[-1, :]
        return f

    @staticmethod
    def _dx(a, axis):
        """面上量的一阶差分 -> 中心量"""
        if axis == 1:
            return a[:, 1:] - a[:, :-1]
        return a[1:, :] - a[:-1, :]

    def Ubx_c(self):
        return np.zeros((self.ny, self.nx))

    def Uby_c(self):
        a = np.zeros((self.ny, self.nx))
        a[self.chi > 0.5] = self.vy
        return a

    def liquid_volume(self):
        return float((((self.phi + 1.0) * 0.5)[self.chi < 0.5]).sum())

    def mass_drift(self):
        return 100.0 * (self.liquid_volume() / self.phi0 - 1.0)

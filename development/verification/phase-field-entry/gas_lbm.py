"""可压缩气体的 D2Q9 LBM（局部状态方程 p = cs^2 * rho，不依赖体积统计）
   边界：液面/固壁/圆柱 = 带壁面速度的半步反弹（动边界）；顶部 = 定压出口。
   用法：
       gs = GasLBM(nx, ny)
       gs.step(wall_mask, uwx, uwy, rho_top=1.0)
       rho = gs.rho()          # 气体密度场 -> p = rho/3
"""
import numpy as np

EX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
EY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([4/9] + [1/9]*4 + [1/36]*4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
MOV = tuple(range(1, 9))
CS2 = 1.0 / 3.0


class GasLBM:
    def __init__(self, nx, ny, rho0=1.0, omega=1.2):
        self.nx, self.ny = nx, ny
        self.g = W[:, None, None] * np.ones((9, ny, nx)) * rho0
        self.omega = omega
        self.rho0 = rho0
        self.rho_f = np.full((ny, nx), rho0)

    def _shift(self, a, dy, dx):
        ap = np.pad(a, 1, mode="edge")
        return ap[1 + dy:1 + dy + self.ny, 1 + dx:1 + dx + self.nx]

    def step(self, wall, uwx, uwy, rho_top=None, top_row=True, closed=False,
             wall_vel=False, fx=None, fy=None):
        if rho_top is None: rho_top = self.rho0
        g = self.g
        # 宏观量
        rho = g.sum(0)
        rho = np.where(wall, self.rho0, rho)
        rho_s = np.maximum(rho, 1e-4)
        mx = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
        my = g[2] - g[4] + g[5] + g[6] - g[7] - g[8]
        ux = np.where(wall, 0.0, mx / rho_s)
        uy = np.where(wall, 0.0, my / rho_s)
        sp = np.hypot(ux, uy)
        lim = 0.25
        fac = np.where(sp > lim, lim / np.maximum(sp, 1e-12), 1.0)
        ux *= fac; uy *= fac

        # 碰撞（BGK）
        gn = np.empty_like(g)
        usq = ux * ux + uy * uy
        gc = g.copy()
        for i in range(9):
            eu = EX[i] * ux + EY[i] * uy
            feq = W[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq)
            gc[i] = g[i] + self.omega * (feq - g[i])

        # ---- 外部体力（相间拖曳）：Guo 力项，不注入质量，只注入动量 ----
        # 用体力而不是"动壁速度入流"，是因为后者不守恒质量；体力这条路
        # 既能把液相的切向/法向速度传给气体，又不碰质量账本。
        if fx is not None:
            for i in range(9):
                eu = EX[i] * ux + EY[i] * uy
                src = (3.0 * (EX[i] - ux) + 9.0 * eu * EX[i]) * fx \
                    + (3.0 * (EY[i] - uy) + 9.0 * eu * EY[i]) * fy
                gc[i] = gc[i] + (1.0 - 0.5 * self.omega) * W[i] * src

        # 迁移 + 壁面反弹（带壁面速度）
        # 原写法 gn[i] = gc[OPP[i]] 是"用本格反向人口替换入流"——开放边界下没问题，
        # 但封闭气腔里几乎每个格都贴着壁，替换量带系统性偏差，实测每步净丢 ~0.3%，
        # 200 步气腔扔掉 80% 质量（表现为"体积缩小、压力反而掉到 0.2"）。
        # 守恒写法：本格沿 i 流向壁面的那份 gc[i]，原路从 +i 侧返回，落到 OPP[i] 槽。
        # 流出与流入同一份 -> 质量严格守恒；等价于零法向通量(自由滑移)壁。
        for i in MOV:
            gn[i] = np.where(self._shift(wall, -EY[i], -EX[i]), 0.0,
                             self._shift(gc[i], -EY[i], -EX[i]))
        for i in MOV:
            dw = self._shift(wall, EY[i], EX[i]) & (~wall)
            # 壁面速度必须取"壁面那一格"(+i 侧的邻居), 取本格气体速度则活塞永远挤不动
            uwx_s = self._shift(uwx, EY[i], EX[i])
            uwy_s = self._shift(uwy, EY[i], EX[i])
            # 动壁的 -6w rho(e.u_w) 项自身不守恒质量(固定掩膜下相当于凭空增减气体),
            # 而"被压缩"的真实机制是掩膜变化(界面格变成液体、体积变小、压力升高)。
            # 所以这里用严格守恒的反射壁, 动壁项默认为 0(保留接口, 需要时置 wall_vel=True)。
            if wall_vel:
                back = gc[i] - 6.0 * W[i] * rho * (EX[i] * uwx_s + EY[i] * uwy_s)
            else:
                back = gc[i]
            gn[OPP[i]] = gn[OPP[i]] + np.where(dw, back, 0.0)
        gn[0] = gc[0]

        if closed:
            wall = wall.copy(); wall[0, :] = wall[-1, :] = True; wall[:, 0] = wall[:, -1] = True
        if top_row and not closed:
            # 定压出口：顶两行的密度钉在 rho_top（用邻行速度重建平衡态）
            for r in (self.ny - 1, self.ny - 2):
                uxt = ux[r, :]; uyt = uy[r, :]
                usqt = uxt * uxt + uyt * uyt
                for i in range(9):
                    eu = EX[i] * uxt + EY[i] * uyt
                    gn[i, r, :] = W[i] * rho_top * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usqt)
        # 壁面格一律不存人口。反弹是从气体格自身取的反向人口，
        # 若壁面格把流进去的那份也收下，就等于每个界面面元每步凭空造一份质量
        # —— 实测这就是 rho_gas 从 1.0 涨到 6.6 的唯一来源。
        gn[:, wall] = 0.0
        self.g = gn
        self.rho_f = gn.sum(0)
        return self.rho_f

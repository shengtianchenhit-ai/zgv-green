# -*- coding: utf-8 -*-
"""census_core.py — 任意对称类 ZGV 谷的 census-wave 渐近与参考积分(统一实现)。

约定: 半厚 h = 参考剪切速度 = ρ = 1。谷函数模型
    Ω(k, θ) ≈ Ω0(θ) + ½ ω″(θ) [k − k0(θ)]²,
临界方向 {θ_j} 由 dΩ0/dθ = 0 给出。在镜面钉扎方向 k0′(θ_j)=0, 局部 Hessian 为
    H_j = diag( ω″(θ_j), Ω0″(θ_j)/k0(θ_j)² ).

前因子(要点): 分支积分写作 ∫d²k A(k) e^{i(k·r−Ωt)}, 二维驻相给出
    (2π/t) · A_j / √|det H_j| · e^{iφ_j}.
det H_j 的切向项已含 1/k0², 故 **不得** 再乘极坐标雅可比 k_j —— 否则重复计数。
等价的极坐标写法为 (2π/t) k_j A_j /√(ω″|Ω0″|), 两者相同。

参数自洽性(要点): census 项与参考积分必须取自**同一**谷模型。若 census 用原始扫描
极值而参考积分用光滑拟合, 频率差 δΩ 会产生随 t 线性增长的相位误差 δΩ·t, 表现为
"残差随时间增长", 极易被误判为需要一致渐近的开口项。
"""
import numpy as np
from .waveguide import rotate_z, assemble_general, zgv_newton_m, branch_Om_at

DQ = 0.02
VM = {1: (0, 0), 2: (1, 1), 3: (2, 2), 4: (1, 2), 5: (0, 2), 6: (0, 1)}


# ---------------------------------------------------------------- 刚度张量
def voigt_to_tensor(Cv):
    C = np.zeros((3, 3, 3, 3))
    for I in range(1, 7):
        for J in range(1, 7):
            i, j = VM[I]; k, l = VM[J]
            for (a, b) in {(i, j), (j, i)}:
                for (c, d) in {(k, l), (l, k)}:
                    C[a, b, c, d] = Cv[I - 1, J - 1]
    return C


def cubic_tensor_v(C11, C12, C44):
    Cv = np.zeros((6, 6))
    Cv[0, 0] = Cv[1, 1] = Cv[2, 2] = C11
    for i in range(3):
        for j in range(3):
            if i != j:
                Cv[i, j] = C12
    Cv[3, 3] = Cv[4, 4] = Cv[5, 5] = C44
    return voigt_to_tensor(Cv)


def transiso_tensor(C11, C12, C22, C23, C55):
    """纤维沿 x1 的横观各向同性: C33=C22, C13=C12, C66=C55, C44=(C22−C23)/2。"""
    Cv = np.zeros((6, 6))
    Cv[0, 0] = C11
    Cv[1, 1] = Cv[2, 2] = C22
    Cv[0, 1] = Cv[1, 0] = Cv[0, 2] = Cv[2, 0] = C12
    Cv[1, 2] = Cv[2, 1] = C23
    Cv[3, 3] = 0.5 * (C22 - C23)
    Cv[4, 4] = Cv[5, 5] = C55
    return voigt_to_tensor(Cv)


# ---------------------------------------------------------------- 谷扫描
def valley_point(C, deg, seed, u=None, N=36):
    m = assemble_general(rotate_z(C, np.deg2rad(deg)), N)
    r = zgv_newton_m(m, seed[0], seed[1]) if u is None else \
        zgv_newton_m(m, seed[0], seed[1], u=u)
    Om, xi = r["Omega"].real, r["xi"].real
    wpp = (branch_Om_at(m, xi + DQ, Om) + branch_Om_at(m, xi - DQ, Om)
           - 2 * Om) / DQ**2
    return Om, xi, wpp, r["u0"]


def valley_sweep(C, degs, seed, N=36):
    Om_l, xi_l, wpp_l = [], [], []
    s, u = seed, None
    for d in degs:
        Om, xi, wpp, u = valley_point(C, d, s, u, N)
        s = (Om, xi)
        Om_l.append(Om); xi_l.append(xi); wpp_l.append(wpp)
    return map(np.array, (Om_l, xi_l, wpp_l))


def d2_richardson(C, deg, seed, N=36):
    """临界方向上 Ω0″(θ) 的 Richardson 外推(h² 阶), 附一阶导以核验临界性。"""
    v = {}
    for hd in (1.0, 0.5):
        h = np.deg2rad(hd)
        Op = valley_point(C, deg + hd, seed, N=N)[0]
        Omn = valley_point(C, deg - hd, seed, N=N)[0]
        O0 = valley_point(C, deg, seed, N=N)[0]
        v[hd] = ((Op + Omn - 2 * O0) / h**2, (Op - Omn) / (2 * h))
    return (4 * v[0.5][0] - v[1.0][0]) / 3.0, v[0.5][1]


# ---------------------------------------------------------------- 光滑谷模型
class ValleyModel:
    """余弦级数谷模型 f(θ)=Σ a_m cos(m θ), 谐波集由面内对称性决定。
    所有 census 参数均由本模型解析导出, 保证与参考积分逐位自洽。"""

    def __init__(self, degs, Om, xi, wpp, harmonics):
        self.h = np.asarray(harmonics, float)
        th = np.deg2rad(degs)
        B = np.column_stack([np.cos(m * th) for m in self.h])
        self.aO, self.aK, self.aW = (np.linalg.lstsq(B, y, rcond=None)[0]
                                     for y in (Om, xi, wpp))
        self.residual = {n: float(np.abs(B @ a - y).max()) for n, a, y in
                         (("Om0", self.aO, Om), ("k0", self.aK, xi),
                          ("wpp", self.aW, wpp))}

    def _e(self, a, th):
        th = np.asarray(th, float)
        return sum(a[i] * np.cos(m * th) for i, m in enumerate(self.h))

    def _d(self, a, th):
        th = np.asarray(th, float)
        return sum(-m * a[i] * np.sin(m * th) for i, m in enumerate(self.h))

    def _dd(self, a, th):
        th = np.asarray(th, float)
        return sum(-m**2 * a[i] * np.cos(m * th) for i, m in enumerate(self.h))

    Om0 = lambda s, th: s._e(s.aO, th)
    k0 = lambda s, th: s._e(s.aK, th)
    wpp = lambda s, th: s._e(s.aW, th)
    dOm0 = lambda s, th: s._d(s.aO, th)
    d2Om0 = lambda s, th: s._dd(s.aO, th)
    dk0 = lambda s, th: s._d(s.aK, th)
    dwpp = lambda s, th: s._d(s.aW, th)

    # ------------------------------------------------------------ 普查
    def census(self, ngrid=200001):
        """[0,2π) 内 dΩ0/dθ 的全部零点 -> 普查波表(参数全部取自本模型)。

        注意: 镜面钉扎的临界方向上 dΩ0/dθ 由 Σ sin(mθ) 构成, 在 θ=0 等网格点上
        **恰好**为零, 单纯的变号判据会漏掉它们。故同时检测精确零点与变号区间。"""
        th = np.linspace(0, 2 * np.pi, ngrid, endpoint=False)
        g = self.dOm0(th)
        tol = 1e-12 * max(1.0, float(np.abs(g).max()))
        roots = list(th[np.abs(g) <= tol])
        gp, gn = g, np.roll(g, -1)
        tp, tn = th, np.roll(th, -1) + np.r_[np.zeros(ngrid - 1), 2 * np.pi]
        idx = np.where((np.abs(gp) > tol) & (np.abs(gn) > tol) & (gp * gn < 0))[0]
        for i in idx:
            a, b = tp[i], tn[i]
            for _ in range(80):
                c = 0.5 * (a + b)
                if self.dOm0(a) * self.dOm0(c) <= 0:
                    b = c
                else:
                    a = c
            roots.append(0.5 * (a + b))
        out = []
        for r in sorted(np.mod(roots, 2 * np.pi)):
            if not out or min(min(abs(r - o), 2 * np.pi - abs(r - o))
                              for o in out) > 1e-6:
                out.append(float(r))
        cen = []
        for th_j in out:
            k0 = float(self.k0(th_j)); wp = float(self.wpp(th_j))
            O2 = float(self.d2Om0(th_j)); Ht = O2 / k0**2
            kind = ("minimum" if (wp > 0 and Ht > 0) else
                    "maximum" if (wp < 0 and Ht < 0) else "saddle")
            sig = np.sign(wp) + np.sign(Ht)          # −t H_j 的号差 σ = −sig
            cen.append(dict(theta=float(th_j), theta_deg=float(np.rad2deg(th_j)),
                            Omega=float(self.Om0(th_j)), k0=k0, wpp=wp,
                            Om0pp=O2, H_tang=float(Ht), detH=float(wp * Ht),
                            kind=kind, morse_phase=float(-np.pi * sig / 4.0)))
        return cen


# ---------------------------------------------------------------- 场
def reference_field(rs, t, cut, vm, Wk=0.08, nth=300000):
    """参考解: 全 2D 波数积分 ∫d²k W e^{i(k·r−Ωt)}, 径向高斯积分解析、角向细网格求和。
    极坐标雅可比 k 显式出现在被积函数中。"""
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    k0, O0, wp = vm.k0(th), vm.Om0(th), vm.wpp(th)
    dth = th[1] - th[0]
    a = 1.0 / Wk**2 + 0.5j * wp * t
    base = np.exp(-1j * O0 * t) * np.sqrt(np.pi / a)
    proj = np.cos(th - cut)
    return np.array([np.sum(np.exp(-((r * proj)**2) / (4 * a)) * base
                            * (k0 + 1j * (r * proj) / (2 * a))
                            * np.exp(1j * k0 * r * proj)) * dth for r in rs])


def census_field(rs, t, cut, cen, Wk=0.08):
    """定理 1 的 census-wave 和式。前因子 (2π/t)·A_j/√|det H_j|, A_j=W(0)=1。"""
    rs = np.asarray(rs, float)
    o = np.zeros(len(rs), complex)
    for c in cen:
        pr, pt = np.cos(c["theta"] - cut), -np.sin(c["theta"] - cut)
        rr, rt = rs * pr, rs * pt
        fresnel = (rr**2 / c["wpp"] + rt**2 / c["H_tang"]) / (2 * t)
        window = np.exp(-((rr / (t * c["wpp"])) / Wk)**2)
        o += ((2 * np.pi / t) / np.sqrt(abs(c["detH"])) * window
              * np.exp(1j * (c["morse_phase"] - c["Omega"] * t
                             + c["k0"] * rr + fresnel)))
    return o


def rel_L2(rs, uf, ua, rmin_frac=0.1):
    sel = rs > rmin_frac * rs.max()
    return float(np.linalg.norm(uf[sel] - ua[sel]) / np.linalg.norm(uf[sel]))


# ---------------------------------------------------------------- 态密度 / 时域
def dos(W, vm, nth=8001):
    th = np.linspace(0, 2 * np.pi, nth)
    O0, k0, wp = vm.Om0(th), vm.k0(th), vm.wpp(th)
    W = np.atleast_1d(W); out = np.zeros(len(W))
    for j, w in enumerate(W):
        f = w - O0
        g = np.where(f > 0, k0 / np.sqrt(2 * wp * np.abs(f) + 1e-300), 0.0) * (f > 0)
        out[j] = np.trapezoid(g, th) / (2 * np.pi**2)
    return out


def ringdown(vm, Om_min, dOm, nt=400, nW=48000, nth=40001):
    Wg = np.linspace(Om_min - 15 * dOm, Om_min + 130 * dOm, nW)
    rho = dos(Wg, vm, nth=nth)
    win = np.exp(-((Wg - Om_min - 15 * dOm) / (50 * dOm))**2)
    ts = np.logspace(np.log10(0.02 / dOm), np.log10(60 / dOm), nt)
    env = np.array([abs(np.trapezoid(rho * win * np.exp(-1j * Wg * t), Wg))
                    for t in ts])
    return ts, env


def fit_ringdown(ts, env, dOm):
    early = (ts > 0.08 / dOm) & (ts < 0.28 / dOm)
    late = (ts > 8 / dOm) & (ts < 50 / dOm)
    p_e = np.polyfit(np.log(ts[early]), np.log(env[early]), 1)[0]
    lt, le = ts[late], env[late]
    pk = [i for i in range(1, len(lt) - 1) if le[i] > le[i-1] and le[i] > le[i+1]]
    mn = [i for i in range(1, len(lt) - 1) if le[i] < le[i-1] and le[i] < le[i+1]]
    p_l = np.polyfit(np.log(lt[pk]), np.log(le[pk]), 1)[0] if len(pk) > 3 else np.nan
    beat = float(np.mean(np.diff(lt[mn]))) if len(mn) > 2 else np.nan
    return float(p_e), float(p_l), beat


# ---------------------------------------------------------------- 月牙与焦散
def crescent(vm, Om_lev, th_center, th_next, n=3001):
    """给定频率上围绕 th_center 的月牙弧: 返回 IFC 点、群方向 ψ(θ)、半开角。
    扫描区间以相邻临界方向 th_next 为界, 保证 Ω0 在其上单调、插值良定。"""
    span = abs(th_next - th_center)
    scan = th_center + np.linspace(0, span, 4001)
    Ov = vm.Om0(scan)
    thb = (float(np.interp(Om_lev, Ov, scan) - th_center)
           if Ov[-1] > Om_lev else span)
    thI = th_center + np.linspace(-thb * 0.999, thb * 0.999, n)
    branches = []
    for sgn in (+1, -1):
        dk = sgn * np.sqrt(2 * np.maximum(Om_lev - vm.Om0(thI), 0) / vm.wpp(thI))
        kk = vm.k0(thI) + dk
        g_r = vm.wpp(thI) * dk                                    # ∂Ω/∂k_r
        dOmdth = (vm.dOm0(thI) - vm.wpp(thI) * vm.dk0(thI) * dk
                  + 0.5 * vm.dwpp(thI) * dk**2)
        g_t = dOmdth / kk                                         # ∂Ω/∂k_t
        psi = thI + np.arctan2(g_t, g_r)
        branches.append(dict(theta=thI, k=kk, psi=psi,
                             kx=kk * np.cos(thI), ky=kk * np.sin(thI)))
    return thb, branches


def skew_and_caustics(branches):
    """偏斜角只在**外支**上定义(内支的群速度按定义指向背侧, 恒为 ~180°);
    折叠焦散取两支上 ψ(θ) 的全部驻点。"""
    skew = 0.0
    caustics = []
    for jb, b in enumerate(branches):
        if jb == 0:
            d = np.rad2deg(np.abs(np.angle(np.exp(1j * (b["psi"] - b["theta"])))))
            skew = float(np.nanmax(d))
        pd = np.rad2deg(np.unwrap(b["psi"]))
        dpd = np.diff(pd)
        for i in range(1, len(dpd)):
            if dpd[i - 1] * dpd[i] < 0:
                caustics.append(((pd[i] + 180) % 360) - 180)
    # 合并容差: 对称性强制的驻点附近 ψ(θ) 极平坦, 数值上会被重复检出
    merged = []
    for c in sorted(caustics):
        if merged and abs(c - merged[-1][-1]) < 2.0:
            merged[-1].append(c)
        else:
            merged.append([c])
    return skew, [round(float(np.mean(g)), 1) for g in merged]

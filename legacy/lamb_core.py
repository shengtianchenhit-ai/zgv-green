# -*- coding: utf-8 -*-
"""
lamb_core.py — 论文1核心模块
无量纲约定: h(半厚)=1, cT=1, rho=1, mu=1;  Omega = w*h/cT, xi = k*h.
对称族 Rayleigh–Lamb 色散函数(除以 Q 后的**分支无关**整函数形式):
    D_S(Omega, xi) = (Q^2-xi^2)^2 cos(P) sin(Q)/Q + 4 xi^2 P sin(P) cos(Q)
其中 P = sqrt(Omega^2/cL^2 - xi^2), Q = sqrt(Omega^2 - xi^2).
关键性质: D_S 只含 P,Q 的偶函数组合 => 与 sqrt 分支选择无关, 是 (Omega^2, xi^2) 的整函数,
可安全用于复平面牛顿追踪(论文1的图1依赖这一点)。
"""
import numpy as np
import mpmath as mp

# ---------------- 材料 ----------------
class Material:
    def __init__(self, cL=6350.0, cT=3100.0, rho=2700.0, name="Aluminum"):
        self.cL_dim, self.cT_dim, self.rho_dim, self.name = cL, cT, rho, name
        self.r = cL / cT                       # cL/cT
        self.lam = self.r**2 - 2.0             # lambda/mu (无量纲)
        self.nu = (self.r**2 - 2) / (2*(self.r**2 - 1))
    def fd_MHzmm(self, Omega):
        """Omega -> f*d (MHz*mm), d=2h"""
        return Omega * self.cT_dim / np.pi / 1e3

AL = Material()

# ---------------- 色散函数 (numpy, 向量化, 复数安全) ----------------
def _sinc(Q):
    Q = np.asarray(Q, dtype=complex)
    small = np.abs(Q) < 1e-8
    out = np.empty_like(Q)
    out[~small] = np.sin(Q[~small]) / Q[~small]
    out[small] = 1.0 - Q[small]**2/6.0
    return out

def D_S(Omega, xi, mat=AL):
    """对称族色散函数(分支无关)。接受复数/数组。"""
    Omega = np.asarray(Omega, dtype=complex); xi = np.asarray(xi, dtype=complex)
    P2 = (Omega/mat.r)**2 - xi**2
    Q2 = Omega**2 - xi**2
    P = np.sqrt(P2); Q = np.sqrt(Q2)          # 任意分支均可(偶性)
    return (Q2 - xi**2)**2 * np.cos(P) * _sinc(Q) + 4*xi**2 * P*np.sin(P) * np.cos(Q)

def dD_dxi(Omega, xi, mat=AL, h=1e-6):
    return (D_S(Omega, xi+h, mat) - D_S(Omega, xi-h, mat)) / (2*h)

def dD_dOm(Omega, xi, mat=AL, h=1e-6):
    return (D_S(Omega+h, xi, mat) - D_S(Omega-h, xi, mat)) / (2*h)

# ---------------- 色散函数 (mpmath 高精度镜像) ----------------
def D_S_mp(Omega, xi, mat=AL):
    r = mp.mpf(mat.r)
    P2 = (Omega/r)**2 - xi**2
    Q2 = Omega**2 - xi**2
    P = mp.sqrt(P2); Q = mp.sqrt(Q2)
    sc = mp.sin(Q)/Q if abs(Q) > mp.mpf('1e-12') else 1 - Q**2/6
    return (Q2 - xi**2)**2 * mp.cos(P) * sc + 4*xi**2 * P*mp.sin(P)*mp.cos(Q)

# ---------------- 实根扫描(固定 Omega, 扫 xi) ----------------
def real_roots_xi(Omega, mat=AL, xi_max=None, n=4000):
    """返回给定实 Omega 下 D_S=0 的全部实 xi 根(正)。"""
    from scipy.optimize import brentq
    if xi_max is None: xi_max = Omega + 1.0
    xs = np.linspace(1e-4, xi_max, n)
    vals = np.real(D_S(Omega, xs, mat))
    roots = []
    for i in range(n-1):
        if vals[i] == 0.0: roots.append(xs[i])
        elif vals[i]*vals[i+1] < 0:
            roots.append(brentq(lambda x: float(np.real(D_S(Omega, x, mat))), xs[i], xs[i+1], xtol=1e-13))
    return np.array(roots)

def branch_Omega_of_xi(xi, mat=AL, Om_lo=2.2, Om_hi=3.9, n=3000):
    """固定 xi, 返回 (Om_lo,Om_hi) 内最小的 Omega 根 —— 即含 ZGV 的 S1 下分支。"""
    from scipy.optimize import brentq
    Os = np.linspace(Om_lo, Om_hi, n)
    vals = np.real(D_S(Os, xi, mat))
    for i in range(n-1):
        if vals[i]*vals[i+1] < 0:
            return brentq(lambda O: float(np.real(D_S(O, xi, mat))), Os[i], Os[i+1], xtol=1e-13)
    return np.nan

# ---------------- ZGV 高精度定位 + Puiseux ----------------
def locate_zgv(mat=AL, dps=40, verbose=True):
    """两参数牛顿: D=0 且 dD/dxi=0。返回 dict(含 Puiseux 系数与曲率)。"""
    # 粗定位: 沿 S1 下分支求 Omega(xi) 的最小值
    xis = np.linspace(0.4, 1.45, 60)
    Oms = np.array([branch_Omega_of_xi(x, mat) for x in xis])
    Oms[Oms < 2.6] = np.nan          # 剔除窗口内混入的其他分支
    m = np.nanargmin(Oms)
    xi_g, Om_g = xis[m], Oms[m]
    # 高精度牛顿(手写, 显式差分步长)
    mp.mp.dps = max(dps, 60)
    f = lambda O, x: D_S_mp(O, x, mat)
    h1 = mp.mpf(10) ** (-20)      # 一阶差分步长
    h2 = mp.mpf(10) ** (-12)      # 二阶/雅可比差分步长
    d_x  = lambda O, x: (f(O, x+h1) - f(O, x-h1)) / (2*h1)
    Om0, xi0 = mp.mpf(Om_g), mp.mpf(xi_g)
    for _ in range(80):
        F1, F2 = f(Om0, xi0), d_x(Om0, xi0)
        J11 = (f(Om0+h2, xi0) - f(Om0-h2, xi0)) / (2*h2)
        J12 = (f(Om0, xi0+h2) - f(Om0, xi0-h2)) / (2*h2)
        J21 = (d_x(Om0+h2, xi0) - d_x(Om0-h2, xi0)) / (2*h2)
        J22 = (d_x(Om0, xi0+h2) - d_x(Om0, xi0-h2)) / (2*h2)
        det = J11*J22 - J12*J21
        dO = (F1*J22 - F2*J12) / det
        dx = (J11*F2 - J21*F1) / det
        Om0, xi0 = mp.re(Om0 - dO), mp.re(xi0 - dx)  # 根为实, 去除差分带入的零虚部
        if abs(dO) + abs(dx) < mp.mpf(10) ** (-30):
            break
    # 偏导 (mpmath 高精度)
    h3 = mp.mpf(10)**(-12)
    D_O   = (f(Om0+h3, xi0) - f(Om0-h3, xi0)) / (2*h3)
    D_xx  = (f(Om0, xi0+h3) - 2*f(Om0, xi0) + f(Om0, xi0-h3)) / h3**2
    D_OO  = (f(Om0+h3, xi0) - 2*f(Om0, xi0) + f(Om0-h3, xi0)) / h3**2
    D_Ox  = (d_x(Om0+h3, xi0) - d_x(Om0-h3, xi0)) / (2*h3)
    omega_pp = -D_xx / D_O                    # 色散曲率 d2Omega/dxi2 (>0: 极小)
    C = mp.sqrt(-2*D_O/D_xx)                  # Puiseux: xi = xi0 ± C sqrt(Omega-Omega0)
    D_O, D_xx, D_OO, D_Ox = (mp.re(D_O), mp.re(D_xx), mp.re(D_OO), mp.re(D_Ox))
    res = dict(Omega0=float(Om0), xi0=float(xi0),
               D_res=float(abs(f(Om0, xi0))), Dk_res=float(abs(d_x(Om0, xi0))),
               D_O=complex(D_O), D_xx=complex(D_xx), D_OO=complex(D_OO), D_Ox=complex(D_Ox),
               omega_pp=float(mp.re(omega_pp)), C=complex(C),
               fd_MHzmm=mat.fd_MHzmm(float(Om0)))
    if verbose:
        print(f"[ZGV] {mat.name}: Omega0={res['Omega0']:.12f}, xi0={res['xi0']:.12f}")
        print(f"      f*d = {res['fd_MHzmm']:.4f} MHz*mm  (文献值 Al ≈ 2.86–2.90)")
        print(f"      残差 |D|={res['D_res']:.2e}, |D_xi|={res['Dk_res']:.2e}")
        print(f"      曲率 omega''={res['omega_pp']:.6f},  Puiseux C={res['C'].real:.6f}")
    return res

# ---------------- 复平面牛顿(单根, 固定复 Omega 解 xi) ----------------
def newton_xi(Omega, xi_seed, mat=AL, tol=1e-13, itmax=60):
    xi = complex(xi_seed)
    for _ in range(itmax):
        F = complex(D_S(Omega, xi, mat))
        dF = complex(dD_dxi(Omega, xi, mat))
        step = F/dF
        xi -= step
        if abs(step) < tol: break
    return xi

# ---------------- 模态场 / 能流 / 能量密度 (对称族, 解析式) ----------------
def mode_fields(Omega, xi, mat=AL, nz=1201):
    """返回 z, u_x, u_z, sxx, sxz, szz(归一化 A=1)。约定 e^{i(kx - w t)}。"""
    z = np.linspace(-1.0, 1.0, nz)
    r, lam = mat.r, mat.lam
    P = np.sqrt(complex((Omega/r)**2 - xi**2))
    Q = np.sqrt(complex(Omega**2 - xi**2))
    B = 2j*xi*P*np.sin(P) / ((Q**2 - xi**2) * np.sin(Q))     # 由 sxz(h)=0
    ux  = 1j*xi*np.cos(P*z) - Q*B*np.cos(Q*z)
    uz  = -P*np.sin(P*z) + 1j*xi*B*np.sin(Q*z)
    uzp = -P**2*np.cos(P*z) + 1j*xi*Q*B*np.cos(Q*z)
    uxp = -1j*xi*P*np.sin(P*z) + Q**2*B*np.sin(Q*z)
    sxx = (lam+2)*(1j*xi)*ux + lam*uzp
    szz = lam*(1j*xi)*ux + (lam+2)*uzp
    sxz = uxp + 1j*xi*uz                                     # mu=1
    return z, ux, uz, sxx, sxz, szz

def power_flux_energy(Omega, xi, mat=AL, nz=1201):
    """时间平均能流 P_x 与线能量密度 E, 以及能速 ve=P/E。"""
    z, ux, uz, sxx, sxz, szz = mode_fields(Omega, xi, mat, nz)
    integ = np.imag(sxx*np.conj(ux) + sxz*np.conj(uz))
    Pf = 0.5*Omega * np.trapezoid(integ, z)
    # 能量: 动能 + 应变能 (时间平均)
    exx = 1j*xi*ux
    ezz = np.gradient(uz, z)
    exz = 0.5*(np.gradient(ux, z) + 1j*xi*uz)
    kin = 0.25*Omega**2*(np.abs(ux)**2 + np.abs(uz)**2)
    pot = 0.25*np.real(sxx*np.conj(exx) + szz*np.conj(ezz) + 2*sxz*np.conj(exz))
    E = np.trapezoid(kin + pot, z)
    return Pf, E, Pf/E

def bc_residual(Omega, xi, mat=AL):
    """自检: 未强加的边界条件 szz(±h) 残差(相对量), 应≈0 当 (Omega,xi) 在色散曲线上。"""
    z, ux, uz, sxx, sxz, szz = mode_fields(Omega, xi, mat, nz=5)
    scale = np.max(np.abs(szz)) + 1e-300
    return float(np.abs(szz[-1]) / scale)

def mode_vector(Omega, xi, mat=AL, nz=601):
    """归一化模态向量 [ux; uz], 用于重合度(自正交/亏损)诊断。"""
    z, ux, uz, *_ = mode_fields(Omega, xi, mat, nz)
    v = np.concatenate([ux, uz])
    return v / np.linalg.norm(v)

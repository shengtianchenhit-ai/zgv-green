# -*- coding: utf-8 -*-
"""
p5_core.py — 题5核心: ZGV 态密度奇点与弹性 Purcell 效应。
物理链条(与论文1/2咬合):
  各向同性: ZGV = k空间环形极小 => rho(W) = k0/(pi*sqrt(2*w''*(W-W0)))  [环上1D型vH奇点]
  耗散(论文2的 Gamma=2|Im W*| = W0^2*tau_eff): 复极点正规化,
     rho_G(W) = (k0/pi)(2w'')^{-1/2} Re[(W - W0 + i G/2)^{-1/2}]
     峰值 = 3^{3/4} k0 / (2 pi sqrt(2 w'' G)),  峰位 = W0 + G/(2 sqrt(3))   [精确常数]
  各向异性(论文1的分裂 Delta): 环碎成 8 个临界点(4极小+4鞍),
     rho = (1/2pi^2)∮ dtheta k0(th)/sqrt(2 w''(th) (W - W0(th)))_+,
     cos(4th) 模型 => 完全椭圆积分剖面: 台阶 k0/(pi sqrt(2 w'' Delta)) -> 鞍点对数峰 -> 各向同性尾.
  Purcell: Re Y(W) = (pi/2)|phi_z(surface)|^2 rho(W) (质量归一模态), 基线 = Kirchhoff 常数导纳.
本模块含: 转动立方晶系三分量 SAFE(任意面内传播角, SH 耦合完整保留)与通用带边牛顿。
"""
import numpy as np
from scipy.linalg import eig, svd
from scipy.special import ellipk
from .chebyshev import cheb

# ---------------- 立方晶系刚度张量与面内转动 ----------------
def cubic_tensor(C11, C12, C44):
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            C[i, i, j, j] += C12
            C[i, j, i, j] += C44
            C[i, j, j, i] += C44
    for i in range(3):
        C[i, i, i, i] += C11 - C12 - 2*C44
    return C

def rotate_z(C, theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.einsum('pi,qj,rk,sl,ijkl->pqrs', R, R, R, R, C)

def assemble_general(Cp, N=48):
    """三分量 SAFE: u=(ux,uy,uz), e^{i(xi x - W t)}, 任意各向异性 Cp(已除以参考模量, rho=1)。
    L(W,kap) = A0s + W^2 B0 + kap A1 + kap^2 A2, 牵引自由边界行替换。"""
    D, zg = cheb(N); D2 = D @ D; n = N + 1; I = np.eye(n)
    Cxx = Cp[:, 0, :, 0]; Cxz = Cp[:, 0, :, 2]
    Czx = Cp[:, 2, :, 0]; Czz = Cp[:, 2, :, 2]
    A0s = np.kron(Czz, D2).astype(complex)
    A1  = np.kron(Cxz + Czx, D).astype(complex)
    A2  = np.kron(Cxx, I).astype(complex)
    B0  = np.eye(3*n, dtype=complex)
    for b in (0, N):
        for i in range(3):
            r = i*n + b
            A0s[r, :] = 0; A1[r, :] = 0; A2[r, :] = 0; B0[r, r] = 0
            for k in range(3):
                A0s[r, k*n:(k+1)*n] = Czz[i, k]*D[b, :]
                A1[r, k*n + b] = Czx[i, k]
    return A0s, B0, A1, A2, n, zg

def zgv_newton_m(mats, Om, xi, u=None, itmax=60, tol=1e-11):
    """通用带边牛顿(任意场分量数): 未知 (u, w, Om, kap)。"""
    A0s, B0, A1, A2 = mats[:4]; m = A0s.shape[0]
    Om = complex(Om); kap = 1j*complex(xi)
    L = A0s + Om**2*B0 + kap*A1 + kap**2*A2
    if u is None:
        _, _, Vh = svd(L); u = Vh.conj()[-1, :]
    u = u/np.linalg.norm(u); c = u.conj().copy()
    w = np.linalg.lstsq(L, -(A1 + 2*kap*A2) @ u, rcond=None)[0]
    for it in range(itmax):
        L = A0s + Om**2*B0 + kap*A1 + kap**2*A2
        Lk = A1 + 2*kap*A2
        R = np.concatenate([L @ u, Lk @ u + L @ w, [c @ u - 1.0], [c @ w]])
        if np.linalg.norm(R) < tol and it > 0: break
        J = np.zeros((2*m + 2, 2*m + 2), complex)
        J[:m, :m] = L; J[:m, 2*m] = 2*Om*(B0 @ u); J[:m, 2*m+1] = Lk @ u
        J[m:2*m, :m] = Lk; J[m:2*m, m:2*m] = L
        J[m:2*m, 2*m] = 2*Om*(B0 @ w); J[m:2*m, 2*m+1] = 2*(A2 @ u) + Lk @ w
        J[2*m, :m] = c; J[2*m+1, m:2*m] = c
        dX = np.linalg.solve(J, -R)
        u += dX[:m]; w += dX[m:2*m]; Om += dX[2*m]; kap += dX[2*m+1]
    return dict(Omega=Om, xi=kap/1j, u0=u/np.linalg.norm(u), u1=w, iters=it)

def branch_Om_at(mats, xi, Om_ref):
    """固定 xi 的广义特征值, 取最接近 Om_ref 的实频(曲率差分用)。"""
    A0s, B0, A1, A2 = mats[:4]
    A = A0s + (1j*xi)*A1 - xi**2*A2
    wv, _ = eig(A, -B0)
    wv = wv[np.isfinite(wv)]
    wv = wv[(np.abs(wv.imag) < 1e-6*np.abs(wv.real) + 1e-9) & (wv.real > 0)]
    Om = np.sqrt(wv.real)
    return Om[np.argmin(np.abs(Om - Om_ref))]

# ---------------- 态密度: 闭式与数值 ----------------
def rho_iso(dW, k0, wpp):
    """各向同性环极小: rho = k0/(pi sqrt(2 wpp dW)), dW>0。"""
    dW = np.asarray(dW, float)
    return np.where(dW > 0, k0/(np.pi*np.sqrt(2*wpp*np.maximum(dW, 1e-300))), 0.0)

def rho_iso_damped(W, W0, k0, wpp, Gamma):
    """复极点正规化(单侧逆平方根的 Lorentz 展宽等价, O(Gamma) 内)。"""
    z = W - W0 + 1j*Gamma/2
    return (k0/np.pi)/np.sqrt(2*wpp)*np.real(z**(-0.5))

RHO_PEAK_CONST = 3**0.75/2          # 峰值常数(精确): max Re[(x+ia)^{-1/2}] = 3^{3/4}/2 /sqrt(a*2)... 见证明
RHO_PEAK_SHIFT = 1/(2*np.sqrt(3))   # 峰位: W0 + Gamma/(2 sqrt 3)

def I_phi(dbar, Delta, nphi=200001):
    """∮ dphi Theta/sqrt(dbar + (Delta/2) cos phi): 数值真值(向量化梯形, 可吸收端点奇性)。"""
    phi = np.linspace(0, 2*np.pi, nphi)
    f = dbar + 0.5*Delta*np.cos(phi)
    g = np.where(f > 0, 1.0/np.sqrt(np.abs(f) + 1e-300), 0.0)*(f > 0)
    return np.trapezoid(g, phi)

def I_phi_K(dbar, Delta):
    """完全椭圆积分闭式(在 run11 中与 I_phi 对拍认证)。"""
    A, B = dbar, Delta/2
    if A > B:                      # 全环
        m = 2*B/(A + B)
        return 4*ellipk(m)/np.sqrt(A + B)
    elif A > -B:                   # 部分弧(极小与鞍点之间)
        m = (A + B)/(2*B)
        return (4/np.sqrt(2*B))*ellipk(m) if m < 1 else np.inf
    return 0.0

def rho_aniso_model(W, Wbar, Delta, k0, wpp):
    """cos4theta 模型闭式剖面: rho = k0/(2 pi^2 sqrt(2 wpp)) * I_phi(W-Wbar, Delta)。"""
    return k0/(2*np.pi**2*np.sqrt(2*wpp))*np.array([I_phi(w - Wbar, Delta) for w in np.atleast_1d(W)])

def rho_aniso_exact(W, th_grid, Om0_th, k0_th, wpp_th):
    """谷底积分(用扫角实测 Om0(th), k0(th), wpp(th)): rho=(1/2pi^2)∮ dth k0/sqrt(2 wpp (W-Om0))_+。"""
    W = np.atleast_1d(W); out = np.zeros_like(W, float)
    for j, w in enumerate(W):
        f = w - Om0_th
        g = np.where(f > 0, k0_th/np.sqrt(2*wpp_th*np.abs(f) + 1e-300), 0.0)*(f > 0)
        out[j] = np.trapezoid(g, th_grid)/(2*np.pi**2)
    return out

def kirchhoff_Y(nu):
    """无限薄板经典驱动点导纳(无量纲 h=1, rho=1, cT=1, 厚度2): Y_K = 1/(8 sqrt(D m))。"""
    Dbend = 4.0/(3.0*(1 - nu)); m = 2.0
    return 1.0/(8*np.sqrt(Dbend*m))

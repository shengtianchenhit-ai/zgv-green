# -*- coding: utf-8 -*-
"""
aniso_core.py — 各向异性(正交各向异性矢状面)SAFE + 带边牛顿(ZGV 与 Jordan 链联合求解)
适用: (001) 立方晶片沿 [100]/[110] 主轴传播(SH 解耦), 以及各向同性退化情形。
无量纲: h=1, rho=1, 刚度以 C44 归一 (c55=1), cT_ref = sqrt(C44/rho)。
二次特征值问题  L(Omega, kappa) u = [A0s + Omega^2 B0 + kappa A1 + kappa^2 A2] u = 0, kappa = i xi。
方程(矢状面): c55 ux'' + c11 k^2 ux + (c13+c55) k uz' + O^2 ux = 0
              c33 uz'' + c55 k^2 uz + (c13+c55) k ux' + O^2 uz = 0   (k -> kappa)
边界:         sxz = c55(ux' + kappa uz) = 0 ;  szz = c13 kappa ux + c33 uz' = 0
带边牛顿(核心): 未知 (u, w, Omega, kappa), 方程
   L u = 0;   L_k u + L w = 0  (Jordan 链!);   c^H u = 1;   c^H w = 0
在解处: u = ZGV 模态, w = 广义特征向量(Tassoulas–Akylas 线性增长伴生模), (Omega, kappa) = ZGV 点。
"""
import numpy as np
from scipy.linalg import eig, svd, lu_factor, lu_solve

def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.hstack([2., np.ones(N-1), 2.])*(-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T
    dX = X - X.T
    Dm = np.outer(c, 1./c)/(dX + np.eye(N+1))
    Dm -= np.diag(Dm.sum(axis=1))
    return Dm, x

def assemble_sagittal(c11, c13, c33, c55=1.0, N=48):
    """返回 (A0s, B0, A1, A2, n, zgrid): L = A0s + Om^2 B0 + kap A1 + kap^2 A2"""
    D, x = cheb(N); D2 = D @ D; n = N + 1
    I = np.eye(n); Z = np.zeros((n, n))
    A0s = np.block([[c55*D2, Z], [Z, c33*D2]]).astype(complex)
    A1  = np.block([[Z, (c13+c55)*D], [(c13+c55)*D, Z]]).astype(complex)
    A2  = np.block([[c11*I, Z], [Z, c55*I]]).astype(complex)
    B0  = np.eye(2*n, dtype=complex)
    for b in (0, N):
        for r in (b, n+b):
            A0s[r, :] = 0; A1[r, :] = 0; A2[r, :] = 0; B0[r, r] = 0
        A0s[b, :n] = c55*D[b, :];   A1[b, n+b] = c55      # sxz = 0
        A0s[n+b, n:] = c33*D[b, :]; A1[n+b, b] = c13      # szz = 0
    return A0s, B0, A1, A2, n, x

def L_of(mats, Om, kap):
    A0s, B0, A1, A2 = mats[:4]
    return A0s + Om**2*B0 + kap*A1 + kap**2*A2

def sym_measure(u, n):
    """对称族(ux 偶, uz 奇)偏差度: 越小越对称。Chebyshev 网格关于 z=0 对称。"""
    ux, uz = u[:n], u[n:2*n]
    e = np.linalg.norm(ux - ux[::-1]) + np.linalg.norm(uz + uz[::-1])
    a = np.linalg.norm(ux + ux[::-1]) + np.linalg.norm(uz - uz[::-1])
    return e / (a + 1e-300)

def sym_branch_Omegas(mats, xi, window, sym_tol=0.05):
    """固定 xi, 返回窗口内对称族的实 Omega(升序)。"""
    A0s, B0, A1, A2, n = mats[:5]
    A = A0s + (1j*xi)*A1 - xi**2*A2
    w, V = eig(A, -B0)
    out = []
    for j in range(len(w)):
        lam = w[j]
        if not np.isfinite(lam): continue
        if abs(lam.imag) > 1e-6*abs(lam.real) + 1e-9: continue
        if lam.real <= 0: continue
        Om = np.sqrt(lam.real)
        if not (window[0] < Om < window[1]): continue
        if sym_measure(V[:, j], n) < sym_tol:
            out.append((Om, V[:, j]))
    out.sort(key=lambda t: t[0])
    return out

def zgv_newton(mats, Om, xi, u=None, itmax=60, tol=1e-12):
    """带边牛顿。返回 dict: Omega0, xi0, u0(模态), u1(Jordan 广义向量), 残差与证书。"""
    A0s, B0, A1, A2, n = mats[:5]
    m = 2*n
    Om = complex(Om); kap = 1j*complex(xi)
    L = L_of(mats, Om, kap)
    if u is None:
        _, _, Vh = svd(L); u = Vh.conj()[-1, :]
    u = u/np.linalg.norm(u)
    c = u.conj().copy()
    Lk = A1 + 2*kap*A2
    w_vec = np.linalg.lstsq(L, -(Lk @ u), rcond=None)[0]
    for it in range(itmax):
        L  = L_of(mats, Om, kap)
        Lk = A1 + 2*kap*A2
        LO = 2*Om*B0
        R = np.concatenate([L @ u, Lk @ u + L @ w_vec,
                            [c @ u - 1.0], [c @ w_vec]])
        if np.linalg.norm(R) < tol and it > 0:
            break
        J = np.zeros((2*m+2, 2*m+2), dtype=complex)
        J[:m, :m] = L;              J[:m, m:2*m] = 0
        J[:m, 2*m]   = LO @ u;      J[:m, 2*m+1]   = Lk @ u
        J[m:2*m, :m] = Lk;          J[m:2*m, m:2*m] = L
        J[m:2*m, 2*m] = LO @ w_vec; J[m:2*m, 2*m+1] = 2*(A2 @ u) + Lk @ w_vec
        J[2*m, :m] = c;             J[2*m+1, m:2*m] = c
        dX = np.linalg.solve(J, -R)
        u += dX[:m]; w_vec += dX[m:2*m]; Om += dX[2*m]; kap += dX[2*m+1]
    # 证书
    L  = L_of(mats, Om, kap); Lk = A1 + 2*kap*A2
    res1 = np.linalg.norm(L @ u)/np.linalg.norm(u)
    res2 = np.linalg.norm(Lk @ u + L @ w_vec)/np.linalg.norm(Lk @ u)
    U, S, Vh = svd(L)
    u0s, v0s = Vh.conj()[-1, :], U[:, -1]
    q_selforth = abs(v0s.conj() @ (Lk @ u0s))/np.linalg.norm(Lk @ u0s)
    return dict(Omega0=Om, xi0=kap/1j, u0=u/np.linalg.norm(u), u1=w_vec,
                res_mode=res1, res_jordan=res2, smin_ratio=S[-1]/S[0],
                q_selforth=q_selforth, iters=it)

def puiseux_slope_qep(mats, Om0, xi0, dOms=(1e-2, 3e-3, 1e-3, 3e-4)):
    """在 Omega0+d 处解 QEP, 追踪 i*xi0 附近两特征值, 回归分裂标度指数(期望 0.5)。"""
    A0s, B0, A1, A2, n = mats[:5]
    m = 2*n; I2 = np.eye(m); Z2 = np.zeros((m, m))
    splits = []
    for d in dOms:
        A0 = A0s + (Om0 + d)**2*B0
        A = np.block([[Z2, I2], [-A0, -A1]])
        B = np.block([[I2, Z2], [Z2, A2]])
        w, _ = eig(A, B)
        w = w[np.isfinite(w)]
        cand = w[np.argsort(np.abs(w - 1j*xi0))[:2]]
        splits.append(abs(cand[0] - cand[1])/2)
    p = np.polyfit(np.log10(dOms), np.log10(splits), 1)
    return p[0], np.array(splits)

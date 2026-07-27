# -*- coding: utf-8 -*-
"""
p2_core.py — 论文2核心: 耗散(Kelvin–Voigt)板的复 ZGV/EP 追踪与一阶摄动理论的数值基座。
模型: 复模量  (lam+2mu) -> (lam+2)(1 - i*Om*tauL),   mu -> 1*(1 - i*Om*tauS)   (无量纲 mu=1)
分裂:  sigma:eps = (lam+2)|tr eps|^2  +  mu*[2 eps:eps - 2|tr eps|^2]
  => 刚度算子 K = KL + KS, 分别乘 fL(Om)=1-i*Om*tauL, fS(Om)=1-i*Om*tauS。
配点实现: 用 assemble_sagittal 以"部分模量"各装配一次并求和:
  KL 部分: (c11,c13,c33,c55) = (lam+2, lam+2, lam+2, 0)
  KS 部分: (c11,c13,c33,c55) = (0, -2, 0, 1)
两部分之和 == 完整弹性装配(含边界行), 已在 run09 中以 1e-14 校验。
广义带边牛顿: L(Om,kap) = fL*LL(kap) + fS*LS(kap) + Om^2*B0, 混合导数 L_{Om kap} != 0。
"""
import numpy as np
from scipy.linalg import eig, svd
from aniso_core import assemble_sagittal, cheb

def split_mats_iso(lam, N=48):
    AL0, _, AL1, AL2, n, zg = assemble_sagittal(lam+2, lam+2, lam+2, 0.0, N)
    AS0, B0, AS1, AS2, _, _ = assemble_sagittal(0.0, -2.0, 0.0, 1.0, N)
    return dict(L=(AL0, AL1, AL2), S=(AS0, AS1, AS2), B0=B0, n=n, zg=zg, N=N, lam=lam)

def L_and_derivs(sp, Om, kap, tauL, tauS):
    (AL0, AL1, AL2), (AS0, AS1, AS2), B0 = sp["L"], sp["S"], sp["B0"]
    fL, fS = 1 - 1j*Om*tauL, 1 - 1j*Om*tauS
    LLk_mat = AL0 + kap*AL1 + kap**2*AL2
    LSk_mat = AS0 + kap*AS1 + kap**2*AS2
    L    = fL*LLk_mat + fS*LSk_mat + Om**2*B0
    dLL  = AL1 + 2*kap*AL2
    dLS  = AS1 + 2*kap*AS2
    L_k  = fL*dLL + fS*dLS
    L_kk = 2*(fL*AL2 + fS*AS2)
    L_O  = -1j*tauL*LLk_mat - 1j*tauS*LSk_mat + 2*Om*B0
    L_Ok = -1j*tauL*dLL - 1j*tauS*dLS
    return L, L_k, L_kk, L_O, L_Ok

def zgv_newton_kv(sp, tauL, tauS, Om, kap, u=None, w=None, itmax=60, tol=1e-12):
    """Ω 依赖模量的带边牛顿: 同时解 (Om*, kap*, u0, u1)。"""
    n = sp["n"]; m = 2*n
    Om = complex(Om); kap = complex(kap)
    L, L_k, *_ = L_and_derivs(sp, Om, kap, tauL, tauS)
    if u is None:
        _, _, Vh = svd(L); u = Vh.conj()[-1, :]
    u = u/np.linalg.norm(u); c = u.conj().copy()
    if w is None:
        w = np.linalg.lstsq(L, -(L_k @ u), rcond=None)[0]
    for it in range(itmax):
        L, L_k, L_kk, L_O, L_Ok = L_and_derivs(sp, Om, kap, tauL, tauS)
        R = np.concatenate([L @ u, L_k @ u + L @ w, [c @ u - 1.0], [c @ w]])
        if np.linalg.norm(R) < tol and it > 0: break
        J = np.zeros((2*m+2, 2*m+2), complex)
        J[:m, :m] = L;                      J[:m, 2*m] = L_O @ u;  J[:m, 2*m+1] = L_k @ u
        J[m:2*m, :m] = L_k; J[m:2*m, m:2*m] = L
        J[m:2*m, 2*m] = L_Ok @ u + L_O @ w; J[m:2*m, 2*m+1] = L_kk @ u + L_k @ w
        J[2*m, :m] = c;     J[2*m+1, m:2*m] = c
        dX = np.linalg.solve(J, -R)
        u += dX[:m]; w += dX[m:2*m]; Om += dX[2*m]; kap += dX[2*m+1]
    L, L_k, *_ = L_and_derivs(sp, Om, kap, tauL, tauS)
    return dict(Omega=Om, xi=kap/1j, u0=u/np.linalg.norm(u), u1=w, iters=it,
                res=np.linalg.norm(L @ (u/np.linalg.norm(u))),
                res_chain=np.linalg.norm(L_k @ u + L @ w)/np.linalg.norm(L_k @ u))

def clencurt(N):
    theta = np.pi*np.arange(N+1)/N
    w = np.zeros(N+1); v = np.ones(N-1)
    for k in range(1, N//2 + 1):
        v -= 2.0/(4*k*k-1)*np.cos(2*k*theta[1:N]) if k < N/2 else \
             1.0/(4*k*k-1)*np.cos(2*k*theta[1:N])
    w[1:N] = 2.0*v/N
    w[0] = w[N] = 1.0/(N*N-1) if N % 2 == 0 else 1.0/(N*N)
    return w

def energy_partition(sp, Om, xi, u):
    """应变能配分 phiL=(lam+2)∫|tr eps|^2 / <K>, phiS=1-phiL; 附等分律核验量。"""
    n, lam = sp["n"], sp["lam"]
    D, _ = cheb(sp["N"]); w = clencurt(sp["N"])
    ux, uz = u[:n], u[n:2*n]
    exx = 1j*xi*ux; ezz = D @ uz; exz2 = D @ ux + 1j*xi*uz
    KL = (lam+2)*np.sum(w*np.abs(exx+ezz)**2)
    Kfull = np.sum(w*((lam+2)*np.abs(exx)**2 + (lam+2)*np.abs(ezz)**2
                      + 2*lam*np.real(exx*np.conj(ezz)) + np.abs(exz2)**2))
    M = np.sum(w*(np.abs(ux)**2 + np.abs(uz)**2))
    return dict(phiL=float(np.real(KL/Kfull)), phiS=float(np.real(1 - KL/Kfull)),
                equipart=float(abs(Kfull - Om**2*M)/abs(Kfull)), K=Kfull, M=M)

def qep_roots_near(sp, Om, tauL, tauS, xi_ref, k=2):
    """固定(实)Om 解 QEP, 返回距 i*xi_ref 最近的 k 个 kappa 根(解折叠扫描用)。"""
    n = sp["n"]; m = 2*n
    fL, fS = 1 - 1j*Om*tauL, 1 - 1j*Om*tauS
    (AL0, AL1, AL2), (AS0, AS1, AS2), B0 = sp["L"], sp["S"], sp["B0"]
    A0 = fL*AL0 + fS*AS0 + Om**2*B0
    A1m = fL*AL1 + fS*AS1
    A2m = fL*AL2 + fS*AS2
    I2 = np.eye(m); Z2 = np.zeros((m, m))
    A = np.block([[Z2, I2], [-A0, -A1m]])
    B = np.block([[I2, Z2], [Z2, A2m]])
    wv, _ = eig(A, B)
    wv = wv[np.isfinite(wv)]
    return wv[np.argsort(np.abs(wv - 1j*xi_ref))[:k]]

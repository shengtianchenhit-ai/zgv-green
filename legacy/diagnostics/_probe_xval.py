# -*- coding: utf-8 -*-
"""探针3: (A) 用通用 census 代码复算硅(应得 0.157) —— 验证泛化实现;
          (B) 检查 T700 拟合谷 dΩ0/dθ 是否有伪零点(会凭空多出普查波)。"""
import numpy as np, json
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at

# ---------- (A) 硅 ----------
res = json.load(open("out/results.json")); si = res["Si_100"]
CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)
degs = np.arange(0, 45.01, 5.0)
Om_l, xi_l, wpp_l = [], [], []
Om_ws, xi_ws, u_ws = si["Omega0"], si["xi0"], None
for t in degs:
    m = assemble_general(rotate_z(CSi, np.deg2rad(t)), 36)
    r = zgv_newton_m(m, Om_ws, xi_ws) if u_ws is None else zgv_newton_m(m, Om_ws, xi_ws, u=u_ws)
    Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
    dq = 0.02
    wpp_l.append((branch_Om_at(m, xi_ws+dq, Om_ws)+branch_Om_at(m, xi_ws-dq, Om_ws)-2*Om_ws)/dq**2)
    Om_l.append(Om_ws); xi_l.append(xi_ws)
Om_l, xi_l, wpp_l = map(np.array, (Om_l, xi_l, wpp_l))
thr = np.deg2rad(degs)
Bas = np.column_stack([np.ones_like(thr), np.cos(4*thr), np.cos(8*thr)])
aO = np.linalg.lstsq(Bas, Om_l, rcond=None)[0]
aK = np.linalg.lstsq(Bas, xi_l, rcond=None)[0]
aW = np.linalg.lstsq(Bas, wpp_l, rcond=None)[0]
mk = lambda a: (lambda th: a[0]+a[1]*np.cos(4*th)+a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
O2f = lambda th: -16*aO[1]*np.cos(4*th) - 64*aO[2]*np.cos(8*th)
Om_min, Om_sad = Om_l.min(), Om_l.max(); dOm = Om_sad-Om_min

Wk = 0.08; t_ = 6000.0; cut = np.deg2rad(90.0)
nth = 200000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg); dth = thg[1]-thg[0]
proj = np.cos(thg-cut)
a_ = 1.0/Wk**2 + 0.5j*wpg*t_
base = np.exp(-1j*O0g*t_)*np.sqrt(np.pi/a_)
rs = np.linspace(0, 30, 121); sel = rs > 3
uf = np.array([np.sum(np.exp(-((r*proj)**2)/(4*a_))*base*(k0g+1j*(r*proj)/(2*a_))
                      * np.exp(1j*k0g*r*proj))*dth for r in rs])
cen = []
for th_deg, kind in [(0, 'min'), (90, 'min'), (180, 'min'), (270, 'min'),
                     (45, 'sad'), (135, 'sad'), (225, 'sad'), (315, 'sad')]:
    th = np.deg2rad(th_deg)
    O2 = float(O2f(th)); k0 = (xi_l[0] if kind == 'min' else xi_l[-1])
    wp = (wpp_l[0] if kind == 'min' else wpp_l[-1])
    Om = (Om_min if kind == 'min' else Om_sad)
    cen.append(dict(th=th, Om=Om, k0=k0, wpp=wp, Ht=O2/k0**2,
                    ph=(-np.pi/2 if kind == 'min' else 0.0)))
ua = np.zeros(len(rs), complex)
for c in cen:
    pr, pt = np.cos(c["th"]-cut), -np.sin(c["th"]-cut)
    rr, rt = rs*pr, rs*pt
    quad = (rr**2/c["wpp"] + rt**2/c["Ht"])/(2*t_)
    ua += ((2*np.pi/t_)*c["k0"]/np.sqrt(abs(c["wpp"]*c["Ht"]))
           * np.exp(-((rr/(t_*c["wpp"]))/Wk)**2)
           * np.exp(1j*(c["ph"] - c["Om"]*t_ + c["k0"]*rr + quad)))
e = np.linalg.norm(uf[sel]-ua[sel])/np.linalg.norm(uf[sel])
print(f"[A] 硅, 通用代码, cut=90°, tΔΩ={t_*dOm:.0f}: relL2={e:.3f}  (figs_t2 报 0.157)")

# ---------- (B) T700 拟合导数的零点 ----------
d = np.load("out/_t700_valley.npz")
aO2, M = d["aO"], int(d["MFIT"])
th = np.linspace(0, 2*np.pi, 200001)
dO = sum(-2*m*aO2[m]*np.sin(2*m*th) for m in range(M))
sgn = np.sign(dO); z = np.where(np.diff(sgn) != 0)[0]
print(f"[B] T700 拟合 dΩ0/dθ 在 [0,2π) 的零点数 = {len(z)}  "
      f"(真实应为 4);  位置(deg) = {np.round(np.rad2deg(th[z]), 2)[:20]}")
raw = d["Om"]
print(f"[B] 原始扫描 Ω0 单调? diff 符号唯一 = {len(set(np.sign(np.diff(raw))))==1}")

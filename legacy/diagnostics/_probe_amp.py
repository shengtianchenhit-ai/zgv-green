# -*- coding: utf-8 -*-
"""探针4: 前因子检验。
全 2D 积分写成极坐标 ∫dθ∫dq (k0+q) W(q) e^{i[(k0+q)s-Ωt]}, 其中 (k0+q) 是**极坐标雅可比**,
故笛卡尔振幅 A ≡ W ≈ 1。二维驻相 => (2π/t)·A/√|det H|, 而 √|det H| = √(ω″|Ω0″|)/k0。
若代码再乘一个 k_j, 就把雅可比数了两遍。逐一对拍两种前因子。
"""
import numpy as np, json
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at


def build(Ct, degs, seed, basis):
    Om_l, xi_l, wpp_l = [], [], []
    Om_ws, xi_ws, u_ws = seed[0], seed[1], None
    for t in degs:
        m = assemble_general(rotate_z(Ct, np.deg2rad(t)), 36)
        r = zgv_newton_m(m, Om_ws, xi_ws) if u_ws is None else \
            zgv_newton_m(m, Om_ws, xi_ws, u=u_ws)
        Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
        dq = 0.02
        wpp_l.append((branch_Om_at(m, xi_ws+dq, Om_ws)
                      + branch_Om_at(m, xi_ws-dq, Om_ws) - 2*Om_ws)/dq**2)
        Om_l.append(Om_ws); xi_l.append(xi_ws)
    Om_l, xi_l, wpp_l = map(np.array, (Om_l, xi_l, wpp_l))
    thr = np.deg2rad(degs)
    B = np.column_stack([np.cos(m*thr) for m in basis])
    a = [np.linalg.lstsq(B, y, rcond=None)[0] for y in (Om_l, xi_l, wpp_l)]
    f = [(lambda aa: (lambda th: sum(aa[i]*np.cos(m*th) for i, m in enumerate(basis))))(x)
         for x in a]
    d2 = lambda th: sum(-(m**2)*a[0][i]*np.cos(m*th) for i, m in enumerate(basis))
    return Om_l, xi_l, wpp_l, f[0], f[1], f[2], d2


def compare(tag, Om0f, k0f, wppf, O2f, cens, t_, cut_deg, Wk=0.08, nth=200000):
    cut = np.deg2rad(cut_deg)
    thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
    k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg); dth = thg[1]-thg[0]
    proj = np.cos(thg-cut)
    a_ = 1.0/Wk**2 + 0.5j*wpg*t_
    base = np.exp(-1j*O0g*t_)*np.sqrt(np.pi/a_)
    rs = np.linspace(0, 30, 121); sel = rs > 3
    uf = np.array([np.sum(np.exp(-((r*proj)**2)/(4*a_))*base
                          * (k0g+1j*(r*proj)/(2*a_))*np.exp(1j*k0g*r*proj))*dth
                   for r in rs])
    outs = {}
    for lbl, use_k in (("with k_j (as shipped)", True), ("without k_j", False)):
        ua = np.zeros(len(rs), complex)
        for (thd, Om, k0, wp, kind) in cens:
            th = np.deg2rad(thd); O2 = float(O2f(th)); Ht = O2/k0**2
            pr, pt = np.cos(th-cut), -np.sin(th-cut)
            rr, rt = rs*pr, rs*pt
            quad = (rr**2/wp + rt**2/Ht)/(2*t_)
            ph = -np.pi/2 if kind == 'min' else 0.0
            amp = (2*np.pi/t_)*(k0 if use_k else 1.0)/np.sqrt(abs(wp*Ht))
            ua += amp*np.exp(-((rr/(t_*wp))/Wk)**2)*np.exp(
                1j*(ph - Om*t_ + k0*rr + quad))
        outs[lbl] = np.linalg.norm(uf[sel]-ua[sel])/np.linalg.norm(uf[sel])
    print(f"[{tag}] " + "   ".join(f"{k}: relL2={v:.4f}" for k, v in outs.items()))
    return outs


# ---- 硅 ----
res = json.load(open("out/results.json")); si = res["Si_100"]
CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)
Om_l, xi_l, wpp_l, Om0f, k0f, wppf, O2f = build(
    CSi, np.arange(0, 45.01, 5.0), (si["Omega0"], si["xi0"]), (0, 4, 8))
dOm = Om_l.max()-Om_l.min()
cens_si = [(a, Om_l.min(), xi_l[0], wpp_l[0], 'min') for a in (0, 90, 180, 270)] + \
          [(a, Om_l.max(), xi_l[-1], wpp_l[-1], 'sad') for a in (45, 135, 225, 315)]
print(f"Si: k0(min)={xi_l[0]:.4f}, k0(sad)={xi_l[-1]:.4f}, ΔΩ={dOm:.5f}")
for tdo in (80, 270, 800):
    compare(f"Si tΔΩ={tdo}", Om0f, k0f, wppf, O2f, cens_si, tdo/dOm, 90.0)

# ---- T700 ----
d = np.load("out/_t700_valley.npz")
aO, aK, aW, M = d["aO"], d["aK"], d["aW"], int(d["MFIT"])
bas = [2*m for m in range(M)]
f = lambda a: (lambda th: sum(a[m]*np.cos(2*m*th) for m in range(M)))
Om0f2, k0f2, wppf2 = f(aO), f(aK), f(aW)
O2f2 = lambda th: sum(-(2*m)**2*aO[m]*np.cos(2*m*th) for m in range(M))
Om_t, xi_t, wpp_t = d["Om"], d["xi"], d["wpp"]
dOm_t = Om_t.max()-Om_t.min()
cens_t7 = [(a, Om_t[-1], xi_t[-1], wpp_t[-1], 'min') for a in (90, 270)] + \
          [(a, Om_t[0], xi_t[0], wpp_t[0], 'sad') for a in (0, 180)]
print(f"\nT700: k0(min)={xi_t[-1]:.4f}, k0(sad)={xi_t[0]:.4f}, ΔΩ={dOm_t:.5f}")
for tdo in (80, 270, 800):
    compare(f"T700 tΔΩ={tdo}", Om0f2, k0f2, wppf2, O2f2, cens_t7, tdo/dOm_t, 45.0)

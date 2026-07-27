# -*- coding: utf-8 -*-
"""探针5: 硅残差增长的来源。
猜想: full_2d 用**拟合**谷 Om0f(θ), 而 census 用**原始扫描**极值 Om_l.min()/max()。
两者差 δΩ 会产生随 t 线性增长的相位误差 δΩ·t —— 会被误读成"一致渐近开口项"。
对拍三种 census 参数: (a) 原始扫描 (b) 拟合一致 (c) 拟合一致且去掉多余 k_j。
"""
import numpy as np, json
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at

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
aO, aK, aW = (np.linalg.lstsq(Bas, y, rcond=None)[0] for y in (Om_l, xi_l, wpp_l))
mk = lambda a: (lambda th: a[0]+a[1]*np.cos(4*th)+a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
O2f = lambda th: -16*aO[1]*np.cos(4*th) - 64*aO[2]*np.cos(8*th)
dOm = Om_l.max()-Om_l.min()

print("拟合 vs 原始 (硅):")
print(f"  Ω(0°)  raw={Om_l[0]:.8f}  fit={Om0f(0.0):.8f}  δ={Om0f(0.0)-Om_l[0]:+.2e}")
print(f"  Ω(45°) raw={Om_l[-1]:.8f} fit={Om0f(np.pi/4):.8f} δ={Om0f(np.pi/4)-Om_l[-1]:+.2e}")
print(f"  k0(0°) raw={xi_l[0]:.6f} fit={k0f(0.0):.6f}   ω″(0°) raw={wpp_l[0]:.5f} fit={wppf(0.0):.5f}")
print(f"  最大拟合残差 Ω: {np.abs(Bas@aO-Om_l).max():.2e}\n")

Wk = 0.08; cut = np.deg2rad(90.0); nth = 300000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg); dth = thg[1]-thg[0]
proj = np.cos(thg-cut)
rs = np.linspace(0, 30, 121); sel = rs > 3


def run(t_):
    a_ = 1.0/Wk**2 + 0.5j*wpg*t_
    base = np.exp(-1j*O0g*t_)*np.sqrt(np.pi/a_)
    uf = np.array([np.sum(np.exp(-((r*proj)**2)/(4*a_))*base*(k0g+1j*(r*proj)/(2*a_))
                          * np.exp(1j*k0g*r*proj))*dth for r in rs])
    out = {}
    for lbl, use_fit, use_k in (("raw params + k_j (as shipped)", False, True),
                                ("fit-consistent + k_j", True, True),
                                ("fit-consistent, no k_j", True, False)):
        ua = np.zeros(len(rs), complex)
        for angs, idx, kind in ((( 0, 90, 180, 270), 0, 'min'),
                                ((45, 135, 225, 315), -1, 'sad')):
            for ad in angs:
                th = np.deg2rad(ad)
                if use_fit:
                    Om, k0, wp = float(Om0f(th)), float(k0f(th)), float(wppf(th))
                else:
                    Om = Om_l.min() if kind == 'min' else Om_l.max()
                    k0, wp = xi_l[idx], wpp_l[idx]
                Ht = float(O2f(th))/k0**2
                pr, pt = np.cos(th-cut), -np.sin(th-cut)
                rr, rt = rs*pr, rs*pt
                quad = (rr**2/wp + rt**2/Ht)/(2*t_)
                ph = -np.pi/2 if kind == 'min' else 0.0
                amp = (2*np.pi/t_)*(k0 if use_k else 1.0)/np.sqrt(abs(wp*Ht))
                ua += amp*np.exp(-((rr/(t_*wp))/Wk)**2)*np.exp(
                    1j*(ph - Om*t_ + k0*rr + quad))
        out[lbl] = np.linalg.norm(uf[sel]-ua[sel])/np.linalg.norm(uf[sel])
    return out


tds = (80, 270, 800, 2400)
rows = {}
for tdo in tds:
    o = run(tdo/dOm)
    rows[tdo] = o
    print(f"tΔΩ={tdo:5d}  " + "  ".join(f"{k}={v:.4f}" for k, v in o.items()))
print()
for lbl in next(iter(rows.values())):
    y = [rows[t][lbl] for t in tds]
    g = np.polyfit(np.log(tds), np.log(y), 1)[0]
    print(f"  增长指数 [{lbl}] = {g:+.3f}")

# -*- coding: utf-8 -*-
"""探针2: 残差平台来源 —— (i) 源带宽 Wk 有限性; (ii) 拟合谷 vs 直接谷参数不一致。"""
import numpy as np
from run16_second_class import (census_full, Om0f, k0f, wppf, dOm, aO, aK, aW, MFIT)

nth = 200000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg)
dth = thg[1]-thg[0]
cut = np.deg2rad(45.0)
proj = np.cos(thg - cut)


def full_2d(rs, t_, Wk):
    a_ = 1.0/Wk**2 + 0.5j*wpg*t_
    base = np.exp(-1j*O0g*t_)*np.sqrt(np.pi/a_)
    return np.array([np.sum(np.exp(-((r*proj)**2)/(4*a_))*base
                            *(k0g + 1j*(r*proj)/(2*a_))*np.exp(1j*k0g*r*proj))*dth
                     for r in rs])


def census_sum(rs, t_, Wk, params):
    o = np.zeros(len(rs), complex)
    for c in params:
        aj = np.deg2rad(c["theta_deg"])
        pr, pt = np.cos(aj-cut), -np.sin(aj-cut)
        rr, rt = rs*pr, rs*pt
        quad = (rr**2/c["wpp"] + rt**2/c["H_tang"])/(2*t_)
        o += ((2*np.pi/t_)*c["k0"]/np.sqrt(abs(c["detH"]))
              * np.exp(-((rr/(t_*c["wpp"]))/Wk)**2)
              * np.exp(1j*(c["morse_phase"] - c["Omega"]*t_ + c["k0"]*rr + quad)))
    return o


# 拟合谷的解析二阶导(与 full_2d 完全一致的参数)
def fit_params():
    ps = []
    for th_deg in (0.0, 90.0, 180.0, 270.0):
        th = np.deg2rad(th_deg)
        Om = float(sum(aO[m]*np.cos(2*m*th) for m in range(MFIT)))
        k0 = float(sum(aK[m]*np.cos(2*m*th) for m in range(MFIT)))
        wp = float(sum(aW[m]*np.cos(2*m*th) for m in range(MFIT)))
        O2 = float(sum(-(2*m)**2*aO[m]*np.cos(2*m*th) for m in range(MFIT)))
        Ht = O2/k0**2
        ps.append(dict(theta_deg=th_deg, Omega=Om, k0=k0, wpp=wp, H_tang=Ht,
                       detH=wp*Ht,
                       morse_phase=(-np.pi/2 if wp*Ht > 0 else 0.0)))
    return ps


FP = fit_params()
print("参数对照 (direct vs fit):")
for c in census_full[:2]:
    f = [p for p in FP if p["theta_deg"] == c["theta_deg"]][0]
    print(f"  θ={c['theta_deg']:.0f}°  Ω0 {c['Omega']:.6f}/{f['Omega']:.6f}  "
          f"k0 {c['k0']:.5f}/{f['k0']:.5f}  ω″ {c['wpp']:.4f}/{f['wpp']:.4f}  "
          f"H_t {c['H_tang']:+.4f}/{f['H_tang']:+.4f}")

rs = np.linspace(0, 30, 121); sel = rs > 3
print("\n=== Wk 扫描 (tΔΩ=270) ===")
t_ = 270.0/dOm
for Wk in (0.08, 0.15, 0.25, 0.40, 0.80):
    uf = full_2d(rs, t_, Wk)
    e_d = np.linalg.norm(uf[sel]-census_sum(rs, t_, Wk, census_full)[sel])/np.linalg.norm(uf[sel])
    e_f = np.linalg.norm(uf[sel]-census_sum(rs, t_, Wk, FP)[sel])/np.linalg.norm(uf[sel])
    print(f"  Wk={Wk:.2f}  relL2(direct)={e_d:.3f}   relL2(fit-consistent)={e_f:.3f}")

print("\n=== 大带宽下的 t 收敛 (Wk=0.40) ===")
for tdo in (80, 270, 800, 2400):
    tt = tdo/dOm
    uf = full_2d(rs, tt, 0.40)
    e_f = np.linalg.norm(uf[sel]-census_sum(rs, tt, 0.40, FP)[sel])/np.linalg.norm(uf[sel])
    print(f"  tΔΩ={tdo:5d}  relL2={e_f:.3f}")

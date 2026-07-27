# -*- coding: utf-8 -*-
"""探针: T700 的 4 波渐近残差 vs 切线角 / r 窗口 / t —— 检验 Remark 1(斜移到达窗口)。"""
import numpy as np, json
from run16_second_class import (census_full, Om0f, k0f, wppf, dOm, Om_min)

Wk = 0.08
nth = 120000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg)
dth = thg[1] - thg[0]


def full_2d(rs, t_, cut):
    a_ = 1.0/Wk**2 + 0.5j*wpg*t_
    base = np.exp(-1j*O0g*t_)*np.sqrt(np.pi/a_)
    proj = np.cos(thg - cut)
    return np.array([np.sum(np.exp(-((r*proj)**2)/(4*a_))*base
                            *(k0g + 1j*(r*proj)/(2*a_))*np.exp(1j*k0g*r*proj))*dth
                     for r in rs])


def census_sum(rs, t_, cut):
    o = np.zeros(len(rs), complex)
    for c in census_full:
        aj = np.deg2rad(c["theta_deg"])
        pr, pt = np.cos(aj-cut), -np.sin(aj-cut)
        pref = (2*np.pi/t_)*c["k0"]/np.sqrt(abs(c["detH"]))
        rr, rt = rs*pr, rs*pt
        quad = (rr**2/c["wpp"] + rt**2/c["H_tang"])/(2*t_)
        dk_r = rr/(t_*c["wpp"])
        o += pref*np.exp(-(dk_r/Wk)**2)*np.exp(
            1j*(c["morse_phase"] - c["Omega"]*t_ + c["k0"]*rr + quad))
    return o


print("=== 切线角扫描 (tΔΩ=270, 3<r<30) ===")
t_ = 270.0/dOm
rs = np.linspace(0, 30, 121); sel = rs > 3
for cutd in (0, 15, 30, 45, 60, 75, 90):
    uf = full_2d(rs, t_, np.deg2rad(cutd)); ua = census_sum(rs, t_, np.deg2rad(cutd))
    e = np.linalg.norm(uf[sel]-ua[sel])/np.linalg.norm(uf[sel])
    print(f"  cut={cutd:3d}°   relL2={e:.3f}")

print("\n=== r 窗口扫描 (cut=45°, tΔΩ=270) —— 检验 r/t 依赖 ===")
for rmax in (5, 10, 15, 20, 30, 45, 60):
    rs2 = np.linspace(0, rmax, 121); s2 = rs2 > 0.1*rmax
    uf = full_2d(rs2, t_, np.deg2rad(45)); ua = census_sum(rs2, t_, np.deg2rad(45))
    e = np.linalg.norm(uf[s2]-ua[s2])/np.linalg.norm(uf[s2])
    # 斜移到达判据: max|Ω0'|/k0 * t 与 r 比较
    print(f"  r<{rmax:3d}   relL2={e:.3f}   max r/t={rmax/t_:.4f}")

print("\n=== t 扫描 (cut=45°, 固定 r/t 窗口) ===")
for tdo in (80, 270, 800, 2400):
    tt = tdo/dOm
    rmax = 30.0*(tt/t_)**0.5     # 固定 Fresnel 数 r^2/t
    rs3 = np.linspace(0, rmax, 121); s3 = rs3 > 0.1*rmax
    uf = full_2d(rs3, tt, np.deg2rad(45)); ua = census_sum(rs3, tt, np.deg2rad(45))
    e = np.linalg.norm(uf[s3]-ua[s3])/np.linalg.norm(uf[s3])
    print(f"  tΔΩ={tdo:5d}  rmax={rmax:5.1f}  relL2={e:.3f}")

thg2 = np.linspace(0, 2*np.pi, 20001)
dO = np.gradient(Om0f(thg2), thg2)
print(f"\n[Remark 1] max|Ω0'|/k0 = {np.max(np.abs(dO)/k0f(thg2)):.4f} (T700)")

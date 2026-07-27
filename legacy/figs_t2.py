# -*- coding: utf-8 -*-
# !! SUPERSEDED — 保留仅为复现早期 JASA 版图件。
# 本脚本的 census 前因子多乘了一个 k_j(重复计入极坐标雅可比), 且 census 参数取自
# 原始扫描极值而参考积分取自光滑拟合(频率失配 ~1e-5 -> 相位误差 δΩ·t 线性增长)。
# 正确实现见 census_core.py / run17_census_certification.py / figs_census.py。
"""figs_t2.py — 题2 出版级图(Times/pubstyle)。复用 run15 计算管线, 重绘统一风格。
  fig_t2_1: (a) 时域 t^{-1/2}->t^{-1} 交叉; (b) 空间拍频截线(全积分 vs 8波渐近)
  fig_t2_2: (a) 月牙 IFC; (b) 焦散扇 vs 远场角谱
"""
import numpy as np, json, time
from pubstyle import newfig, save, C, panel_label, COL2
import matplotlib.pyplot as plt
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at

T0 = time.time()
res = json.load(open("out/results.json"))
si = res["Si_100"]
CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)

# --- 谷模型标定(与 run15 一致, cos4θ 光滑) ---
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
Om_l, xi_l, wpp_l = np.array(Om_l), np.array(xi_l), np.array(wpp_l)
thr = np.deg2rad(degs)
Bas = np.column_stack([np.ones_like(thr), np.cos(4*thr), np.cos(8*thr)])
aO = np.linalg.lstsq(Bas, Om_l, rcond=None)[0]
aK = np.linalg.lstsq(Bas, xi_l, rcond=None)[0]
aW = np.linalg.lstsq(Bas, wpp_l, rcond=None)[0]
mk = lambda a: (lambda th: a[0]+a[1]*np.cos(4*th)+a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
O2f = lambda th: -16*aO[1]*np.cos(4*th) - 64*aO[2]*np.cos(8*th)
Om_min, Om_sad = Om_l.min(), Om_l.max()
dOm = Om_sad - Om_min
print(f"[标定] Ω_min={Om_min:.5f}, Ω_sad={Om_sad:.5f}, ΔΩ={dOm:.5f}   t={time.time()-T0:.0f}s")

# ============ fig_t2_1 ============
# (a) 时域: DOS 变换
def rho_valley(W):
    W = np.atleast_1d(W); o = np.zeros_like(W)
    tf = np.linspace(0, 2*np.pi, 8001)
    OA, kA, wA = Om0f(tf), k0f(tf), wppf(tf)
    for j, w in enumerate(W):
        f = w - OA
        g = np.where(f > 0, kA/np.sqrt(2*wA*np.abs(f)+1e-300), 0.0)*(f > 0)
        o[j] = np.trapezoid(g, tf)/(2*np.pi**2)
    return o
Wg = np.linspace(Om_min-15*dOm, Om_min+130*dOm, 16000)
rho = rho_valley(Wg); win = np.exp(-((Wg-Om_min-15*dOm)/(50*dOm))**2)
ts = np.logspace(np.log10(0.02/dOm), np.log10(60/dOm), 400)
env = np.array([abs(np.trapezoid(rho*win*np.exp(-1j*Wg*t_), Wg)) for t_ in ts])
fig, ax = newfig(2, width=COL2, height=3.0)
ax[0].loglog(ts*dOm, env/env[0], color=C["blue"], lw=1.4)
ax[0].loglog(ts*dOm, 0.9*(ts/ts[0])**-0.5, 'k--', lw=0.8,
             label=r'$t^{-1/2}$ (fit $-0.544$)')
ax[0].loglog(ts*dOm, 2.2*(ts*dOm)**-1.0, 'k:', lw=0.9,
             label=r'$t^{-1}$ beat env. (fit $-1.020$)')
ax[0].axvline(1, color=C["gray"], lw=0.6)
ax[0].annotate(r'$t^*=1/\Delta\Omega$', (1, 3e-4), fontsize=8, rotation=90,
               va='bottom', ha='right', color=C["gray"])
ax[0].set_xlabel(r'$t\,\Delta\Omega$'); ax[0].set_ylabel(r'$|u(0,t)|$ (norm.)')
ax[0].legend(loc='lower left')
panel_label(ax[0], '(a)')
# (b) 空间: 全积分 vs 8波
t_late = 6000.0; Wk = 0.08
nth = 200000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg); dth = thg[1]-thg[0]
ys = np.linspace(0, 30, 121)
a_ = 1.0/Wk**2 + 0.5j*wpg*t_late; base_ph = np.exp(-1j*O0g*t_late); sq = np.sqrt(np.pi/a_)
u_full = np.array([np.sum(np.exp((1j*np.sin(thg)*y)**2/(4*a_))*sq
                  *(k0g+1j*np.sin(thg)*y/(2*a_))*base_ph*np.exp(1j*k0g*np.sin(thg)*y))*dth
                  for y in ys])
O2min, O2sad = float(O2f(0.0)), float(O2f(np.pi/4))
def wave_sum(y):
    s = 0
    for (Omc, kc, O2, wpp, typ) in [(Om_min, xi_l[0], O2min, wpp_l[0], 'min'),
                                    (Om_sad, xi_l[-1], O2sad, wpp_l[-1], 'sad')]:
        Ht = O2/kc**2; detH = wpp*Ht; ph = -np.pi/2 if typ == 'min' else 0.0
        for a in ((0,90,180,270) if typ == 'min' else (45,135,225,315)):
            ar = np.deg2rad(a); r_r, r_t = y*np.sin(ar), y*np.cos(ar)
            quad = (r_r**2/wpp + r_t**2/Ht)/(2*t_late); dk_r = r_r/(t_late*wpp)
            s += ((2*np.pi/t_late)*kc/np.sqrt(abs(detH))*np.exp(-(dk_r/Wk)**2)
                  *np.exp(1j*(ph - Omc*t_late + kc*np.sin(ar)*y + quad)))
    return s
u_as = np.array([wave_sum(y) for y in ys])
sel = ys > 3
relL2 = np.linalg.norm(u_full[sel]-u_as[sel])/np.linalg.norm(u_full[sel])
mx = np.abs(u_full).max()
ax[1].plot(ys, np.abs(u_full)/mx, color=C["red"], lw=1.5, label='full 2D $k$-integral')
ax[1].plot(ys, np.abs(u_as)/mx, 'k--', lw=1.0, label='8-wave Morse asymptotics')
ax[1].set_xlabel(r'$y/h$ (transverse cut)'); ax[1].set_ylabel(r'$|u(y,t)|$ (norm.)')
ax[1].legend(loc='upper left', fontsize=7.5)
ax[1].text(0.97, 0.96, fr'$L^2$ err {relL2:.1%}'+'\n'
           +fr'$t\,\Delta\Omega={t_late*dOm:.0f}$'+'\n'
           +'Fresnel phase: tens of rad',
           transform=ax[1].transAxes, fontsize=7.5, ha='right', va='top')
panel_label(ax[1], '(b)')
save(fig, "out/sub/fig_t2_1.pdf")
print(f"[fig_t2_1] 时域+空间完成, relL2={relL2:.3f}   t={time.time()-T0:.0f}s")

# ============ fig_t2_2: 焦散 ============
Om_mid = Om_min + 0.5*dOm
thb = np.deg2rad(np.interp(Om_mid, Om_l, degs))
thI = np.linspace(-thb*0.999, thb*0.999, 2001)
pts, psi_all = [], []
for sgn in (+1, -1):
    dk = sgn*np.sqrt(2*np.maximum(Om_mid-Om0f(thI), 0)/wppf(thI))
    kk = k0f(thI)+dk; gr = wppf(thI)*dk
    dOmdth = (np.gradient(Om0f(thI), thI) - wppf(thI)*np.gradient(k0f(thI), thI)*dk
              + 0.5*np.gradient(wppf(thI), thI)*dk**2)
    gth = dOmdth/kk
    psi = thI + np.arctan2(gth, gr)
    psi_all.append(psi); pts.append((kk*np.cos(thI), kk*np.sin(thI)))
caustics = []
for psi in psi_all:
    pd = np.rad2deg(np.unwrap(psi))
    for i in range(1, len(pd)-1):
        if (pd[i]-pd[i-1])*(pd[i+1]-pd[i]) < 0:
            caustics.append(((pd[i]+180) % 360)-180)
caustics = sorted(set(round(c) for c in caustics))
R = 600.0
kx = np.concatenate([p[0] for p in pts]); ky = np.concatenate([p[1] for p in pts])
obs = np.deg2rad(np.linspace(-180, 180, 1441))
F = np.array([abs(np.sum(np.exp(1j*R*(kx*np.cos(o)+ky*np.sin(o))))) for o in obs])
ker = np.exp(-np.linspace(-3, 3, 25)**2); ker /= ker.sum()
Fs = np.convolve(F**2, ker, mode='same'); obs_deg = np.rad2deg(obs)
fig, ax = newfig(2, width=COL2, height=3.2)
for p in pts:
    ax[0].plot(p[0], p[1], color=C["blue"], lw=1.3)
ax[0].plot(0, 0, 'k+', ms=8)
ax[0].set_aspect('equal'); ax[0].set_xlabel(r'$k_x$'); ax[0].set_ylabel(r'$k_y$')
ax[0].annotate(fr'half-opening $\theta_b={np.rad2deg(thb):.1f}^\circ$', (0.5, 0.93),
               xycoords='axes fraction', fontsize=8, ha='center')
ax[0].annotate('outer: forward', (1.06, 0.12), fontsize=7, color=C["blue"], ha='center')
ax[0].annotate('inner: backward\n($S_{2b}$-type)', (0.72, -0.22), fontsize=7,
               color=C["blue"], ha='center')
ax[0].annotate('tips: extreme skew', (0.83, 0.33), fontsize=7, ha='center',
               xytext=(0, 12), textcoords='offset points',
               arrowprops=dict(arrowstyle='->', lw=0.6))
panel_label(ax[0], '(a) crescent IFC')
ax[1].plot(obs_deg, Fs/Fs.max(), color=C["green"], lw=1.3, label='far-field $|G|^2$')
for c in caustics:
    ax[1].axvline(c, color=C["red"], ls=':', lw=0.9)
ax[1].plot([], [], color=C["red"], ls=':', lw=0.9, label='backward fold caustic')
ax[1].set_xlabel('observation angle (deg)'); ax[1].set_ylabel(r'far-field $|G|^2$ (norm.)')
ax[1].set_xlim(-180, 180); ax[1].legend(loc='center right', fontsize=7.5)
ax[1].annotate('backward folds\n(match $0.79^\circ$)', (150, 0.55), fontsize=7.5,
               ha='center', color=C["red"])
ax[1].annotate('forward: interference,\nnot a caustic', (0, 0.75), fontsize=7.5,
               ha='left', xytext=(15, 0), textcoords='offset points',
               arrowprops=dict(arrowstyle='->', lw=0.6))
panel_label(ax[1], '(b) caustic fan')
save(fig, "out/sub/fig_t2_2.pdf")
print(f"[fig_t2_2] 焦散完成, 半开角={np.rad2deg(thb):.1f}°, 焦散={caustics}   t={time.time()-T0:.0f}s")
print("[figs_t2] 全部完成")

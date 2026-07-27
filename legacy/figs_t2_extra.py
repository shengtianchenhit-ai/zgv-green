# -*- coding: utf-8 -*-
"""figs_t2_extra.py — 题2 补充图(达到>=5张)。
  fig_t2_3: 时域波形(实部)+ 拍频调制包络
  fig_t2_4: 月牙 IFC 随频率演化(band min -> saddle 的拓扑变化)
  fig_t2_5: 群方向映射 psi(theta) 与斜移角 (extreme skewing 的来源)
"""
import numpy as np, json, time
from pubstyle import newfig, save, C, panel_label, COL2
import matplotlib.pyplot as plt
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at

T0 = time.time()
res = json.load(open("out/results.json"))
si = res["Si_100"]
CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)

# --- 谷模型(cos4θ) ---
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
B = np.column_stack([np.ones_like(thr), np.cos(4*thr), np.cos(8*thr)])
aO = np.linalg.lstsq(B, Om_l, rcond=None)[0]
aK = np.linalg.lstsq(B, xi_l, rcond=None)[0]
aW = np.linalg.lstsq(B, wpp_l, rcond=None)[0]
mk = lambda a: (lambda th: a[0]+a[1]*np.cos(4*th)+a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
Om_min, Om_sad = Om_l.min(), Om_l.max(); dOm = Om_sad-Om_min

# ============ fig_t2_3: 时域波形 ============
def rho_valley(W):
    W = np.atleast_1d(W); o = np.zeros_like(W)
    tf = np.linspace(0, 2*np.pi, 8001); OA, kA, wA = Om0f(tf), k0f(tf), wppf(tf)
    for j, w in enumerate(W):
        f = w - OA
        g = np.where(f > 0, kA/np.sqrt(2*wA*np.abs(f)+1e-300), 0.0)*(f > 0)
        o[j] = np.trapezoid(g, tf)/(2*np.pi**2)
    return o
Wg = np.linspace(Om_min-8*dOm, Om_min+40*dOm, 9000)
rho = rho_valley(Wg); win = np.exp(-((Wg-Om_min-8*dOm)/(20*dOm))**2)
ts = np.linspace(0, 30/dOm, 3000)
sig = np.array([np.trapezoid(rho*win*np.exp(-1j*Wg*t_), Wg) for t_ in ts])
fig, ax = newfig(2, width=COL2, height=3.0)
sr = np.real(sig)/np.abs(sig).max()
ax[0].plot(ts*dOm, sr, color=C["blue"], lw=0.7)
ax[0].plot(ts*dOm, np.abs(sig)/np.abs(sig).max(), color=C["red"], lw=1.2,
           label='envelope')
ax[0].plot(ts*dOm, -np.abs(sig)/np.abs(sig).max(), color=C["red"], lw=1.2)
ax[0].set_xlabel(r'$t\,\Delta\Omega$'); ax[0].set_ylabel(r'$u(0,t)$ (norm.)')
ax[0].set_xlim(0, 30); ax[0].legend(loc='upper right')
panel_label(ax[0], '(a) waveform + beating envelope')
# 放大早期
ax[1].plot(ts*dOm, sr, color=C["blue"], lw=0.8)
ax[1].set_xlabel(r'$t\,\Delta\Omega$'); ax[1].set_ylabel(r'$u(0,t)$ (norm.)')
ax[1].set_xlim(0, 6)
# 标记拍频周期
env_b = np.abs(sig)/np.abs(sig).max()
tb_ax = ts*dOm
pk1 = 2*np.pi*0.02; pk2 = 2*np.pi*1.02   # 包络极大近似位置(拍腹)
ax[1].annotate('', xy=(2*np.pi, 0.92), xytext=(0.05, 0.92),
               arrowprops=dict(arrowstyle='<->', color=C["green"], lw=1.1))
ax[1].text(np.pi, 0.99, r'beat period $2\pi/\Delta\Omega$', fontsize=8,
           ha='center', color=C["green"])
ax[1].set_ylim(-1.05, 1.12)
panel_label(ax[1], '(b) early-time detail')
save(fig, "out/sub/fig_t2_3.pdf")
print(f"[fig_t2_3] 时域波形完成   t={time.time()-T0:.0f}s")

# ============ fig_t2_4: 月牙 IFC 随频率演化 ============
fig = plt.figure(figsize=(COL2, 2.9))
fracs = [0.2, 0.5, 0.8, 1.05]
for idx, fr in enumerate(fracs):
    axp = fig.add_subplot(1, 4, idx+1)
    Om_p = Om_min + fr*dOm
    th = np.linspace(0, 2*np.pi, 1440)
    fold = np.abs(((th+np.pi/4) % (np.pi/2)) - np.pi/4)
    Om0v = Om0f(fold); k0v = k0f(fold); wppv = wppf(fold)
    f = Om_p - Om0v
    # 内外两支
    for sgn in (+1, -1):
        dk = sgn*np.sqrt(2*np.maximum(f, 0)/wppv)
        kk = np.where(f > 0, k0v+dk, np.nan)
        axp.plot(kk*np.cos(th), kk*np.sin(th), color=C["blue"], lw=1, ms=1)
    axp.plot(0, 0, 'k+', ms=6)
    axp.set_aspect('equal')
    axp.set_title(fr'$\Omega={["0.2","0.5","0.8","1.05"][idx]}\,\Delta\Omega$'+r'$+\Omega_{min}$',
                  fontsize=7, pad=2)
    axp.set_xticks([]); axp.set_yticks([])
    lim = 1.3
    axp.set_xlim(-lim, lim); axp.set_ylim(-lim, lim)
fig.suptitle(r'iso-frequency contour: crescents (below saddle) $\to$ closed loop (above)',
             fontsize=9, y=1.03)
fig.tight_layout()
save(fig, "out/sub/fig_t2_4.pdf")
print(f"[fig_t2_4] IFC演化完成   t={time.time()-T0:.0f}s")

# ============ fig_t2_5: 群方向映射 + 斜移角 ============
Om_mid = Om_min + 0.5*dOm
thb = np.deg2rad(np.interp(Om_mid, Om_l, degs))
thI = np.linspace(-thb*0.999, thb*0.999, 2001)
fig, ax = newfig(2, width=COL2, height=3.0)
for sgn, lab, col in ((+1, 'outer branch', C["blue"]), (-1, 'inner branch', C["red"])):
    dk = sgn*np.sqrt(2*np.maximum(Om_mid-Om0f(thI), 0)/wppf(thI))
    kk = k0f(thI)+dk; gr = wppf(thI)*dk
    dOmdth = (np.gradient(Om0f(thI), thI) - wppf(thI)*np.gradient(k0f(thI), thI)*dk
              + 0.5*np.gradient(wppf(thI), thI)*dk**2)
    gth = dOmdth/kk
    psi = np.rad2deg(thI + np.arctan2(gth, gr))
    ax[0].plot(np.rad2deg(thI), psi, color=col, lw=1.4, label=lab)
ax[0].plot(np.rad2deg(thI), np.rad2deg(thI), 'k:', lw=0.8, label=r'$\psi=\theta$')
ax[0].set_xlabel(r'wavevector angle $\theta$ (deg)')
ax[0].set_ylabel(r'group angle $\psi$ (deg)')
ax[0].legend(loc='lower right', fontsize=7.5)
ax[0].annotate('tips: $d\\psi/d\\theta\\to\\infty$\n(extreme skew)',
               (18, 100), fontsize=7, ha='center')
panel_label(ax[0], '(a) group-direction map')
# 斜移角
for sgn, col in ((+1, C["blue"]), (-1, C["red"])):
    dk = sgn*np.sqrt(2*np.maximum(Om_mid-Om0f(thI), 0)/wppf(thI))
    kk = k0f(thI)+dk; gr = wppf(thI)*dk
    dOmdth = (np.gradient(Om0f(thI), thI) - wppf(thI)*np.gradient(k0f(thI), thI)*dk
              + 0.5*np.gradient(wppf(thI), thI)*dk**2)
    gth = dOmdth/kk
    skew = np.rad2deg(np.abs(np.angle(np.exp(1j*(thI + np.arctan2(gth, gr) - thI)))))
    ax[1].plot(np.rad2deg(thI), skew, color=col, lw=1.4)
sk_max = None
dk = np.sqrt(2*np.maximum(Om_mid-Om0f(thI), 0)/wppf(thI))
kk = k0f(thI)+dk; gr = wppf(thI)*dk
dOmdth = (np.gradient(Om0f(thI), thI) - wppf(thI)*np.gradient(k0f(thI), thI)*dk
          + 0.5*np.gradient(wppf(thI), thI)*dk**2)
skew_o = np.rad2deg(np.abs(np.angle(np.exp(1j*np.arctan2(dOmdth/kk, gr)))))
sk_max = np.nanmax(skew_o)
ax[1].axhline(sk_max, color=C["gray"], lw=0.7, ls='--')
ax[1].annotate(fr'max skew $={sk_max:.1f}^\circ$ (outer)', (0, sk_max), fontsize=8,
               ha='center', xytext=(0, -14), textcoords='offset points')
ax[1].annotate('inner branch:\nbackward transport', (0, 178), fontsize=7,
               ha='center', va='top', color=C["red"])
ax[1].set_xlabel(r'wavevector angle $\theta$ (deg)')
ax[1].set_ylabel(r'skew angle $|\psi-\theta|$ (deg)')
panel_label(ax[1], '(b) power-flux skewing')
save(fig, "out/sub/legacy_fig_t2_5.pdf")
print(f"[fig_t2_5] 群方向映射完成, max skew={sk_max:.1f}°   t={time.time()-T0:.0f}s")
print("[figs_t2_extra] 完成")

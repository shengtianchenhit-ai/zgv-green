# -*- coding: utf-8 -*-
# !! SUPERSEDED — 保留仅为复现早期 JASA 版图件。
# 本脚本的 census 前因子多乘了一个 k_j(重复计入极坐标雅可比), 且 census 参数取自
# 原始扫描极值而参考积分取自光滑拟合(频率失配 ~1e-5 -> 相位误差 δΩ·t 线性增长)。
# 正确实现见 census_core.py / run17_census_certification.py / figs_census.py。
"""figs_t2_extra2.py — 题2 补充图(达到>=7张)。
  fig_t2_6: 完整 2D 点源波场快照(真实 beating pattern 图像)
  fig_t2_7: 拍频周期 vs ΔΩ 标度 + 交叉时间 t* 验证
"""
import numpy as np, json, time
from pubstyle import newfig, save, C, panel_label, COL2
import matplotlib.pyplot as plt
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at

T0 = time.time()
res = json.load(open("out/results.json"))
si = res["Si_100"]
CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)

# --- 硅谷模型 cos4θ ---
degs = np.arange(0, 45.01, 5.0)
Om_l, xi_l, wpp_l = [], [], []
Om_ws, xi_ws, u_ws = si["Omega0"], si["xi0"], None
for t in degs:
    m = assemble_general(rotate_z(CSi, np.deg2rad(t)), 36)
    r = zgv_newton_m(m, Om_ws, xi_ws) if u_ws is None else zgv_newton_m(m, Om_ws, xi_ws, u=u_ws)
    Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
    dq=0.02; wpp_l.append((branch_Om_at(m,xi_ws+dq,Om_ws)+branch_Om_at(m,xi_ws-dq,Om_ws)-2*Om_ws)/dq**2)
    Om_l.append(Om_ws); xi_l.append(xi_ws)
Om_l, xi_l, wpp_l = np.array(Om_l), np.array(xi_l), np.array(wpp_l)
thr = np.deg2rad(degs)
B = np.column_stack([np.ones_like(thr), np.cos(4*thr), np.cos(8*thr)])
aO = np.linalg.lstsq(B, Om_l, rcond=None)[0]; aK = np.linalg.lstsq(B, xi_l, rcond=None)[0]
aW = np.linalg.lstsq(B, wpp_l, rcond=None)[0]
mk = lambda a: (lambda th: a[0]+a[1]*np.cos(4*th)+a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
Om_min, Om_sad = Om_l.min(), Om_l.max(); dOm = Om_sad-Om_min

# ============ fig_t2_6: 2D 波场快照 ============
# 用 census 8波在 (x,y) 平面重构 beating pattern
t_snap = 4000.0
O2min = float(-16*aO[1] - 64*aO[2]); O2sad = float(16*aO[1] - 64*aO[2])
def field_2d(X, Y):
    s = np.zeros_like(X, dtype=complex)
    for (Omc, kc, O2, wpp, typ) in [(Om_min, xi_l[0], O2min, wpp_l[0], 'min'),
                                    (Om_sad, xi_l[-1], O2sad, wpp_l[-1], 'sad')]:
        Ht = O2/kc**2; detH = wpp*Ht; ph = -np.pi/2 if typ == 'min' else 0.0
        angs = (0,90,180,270) if typ=='min' else (45,135,225,315)
        for a in angs:
            ar = np.deg2rad(a); kx, ky = kc*np.cos(ar), kc*np.sin(ar)
            base = (2*np.pi/t_snap)*kc/np.sqrt(abs(detH))*np.exp(1j*(ph-Omc*t_snap))
            s += base*np.exp(1j*(kx*X+ky*Y))
    return s
L = 40; ng = 400
xs = np.linspace(-L, L, ng); ys = np.linspace(-L, L, ng)
X, Y = np.meshgrid(xs, ys)
U = np.real(field_2d(X, Y))
fig, ax = newfig(2, width=COL2, height=3.3)
im = ax[0].imshow(U, extent=[-L,L,-L,L], cmap='RdBu_r', origin='lower',
                  vmin=-np.abs(U).max()*0.7, vmax=np.abs(U).max()*0.7)
plt.colorbar(im, ax=ax[0], shrink=0.82, label=r'$\mathrm{Re}\,u$')
lam_min = 2*np.pi/xi_l[0]
ax[0].plot([-35, -35+lam_min], [-36, -36], 'k-', lw=2)
ax[0].text(-35+lam_min/2, -33.5, fr'$\lambda_{{\min}}={lam_min:.1f}h$',
           fontsize=7, ha='center')
ax[0].set_xlabel(r'$x/h$'); ax[0].set_ylabel(r'$y/h$')
ax[0].set_title('census-wave beating pattern (Si)', fontsize=9)
panel_label(ax[0], '(a)')
im2 = ax[1].imshow(np.abs(field_2d(X, Y)), extent=[-L,L,-L,L], cmap='inferno',
                   origin='lower')
plt.colorbar(im2, ax=ax[1], shrink=0.82, label=r'$|u|$')
ax[1].annotate('nodal lines along\n[100]/[010]', (0.03, 0.03),
               xycoords='axes fraction', fontsize=7, color='white')
ax[1].set_xlabel(r'$x/h$'); ax[1].set_ylabel(r'$y/h$')
ax[1].set_title('amplitude (nodal structure)', fontsize=9)
panel_label(ax[1], '(b)')
save(fig, "out/sub/legacy_fig_t2_6.pdf")
print(f"[fig_t2_6] 2D波场完成   t={time.time()-T0:.0f}s")

# ============ fig_t2_7: 拍频周期 vs ΔΩ 标度 ============
# 用不同各向异性强度(缩放 Delta)看拍频周期与交叉时间
scales = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
dOm_list, Tbeat_list, tstar_list = [], [], []
def rho_valley_scaled(W, scale):
    W = np.atleast_1d(W); o = np.zeros_like(W)
    tf = np.linspace(0, 2*np.pi, 4001)
    fold = np.abs(((tf+np.pi/4)%(np.pi/2))-np.pi/4)
    OA = Om_min + scale*(Om0f(fold)-Om_min); kA = k0f(fold); wA = wppf(fold)
    for j, w in enumerate(W):
        f = w-OA; g = np.where(f>0, kA/np.sqrt(2*wA*np.abs(f)+1e-300),0.0)*(f>0)
        o[j] = np.trapezoid(g, tf)/(2*np.pi**2)
    return o
for sc in scales:
    dOm_s = sc*dOm; dOm_list.append(dOm_s)
    Wg = np.linspace(Om_min-15*dOm_s, Om_min+130*dOm_s, 12000)
    rho = rho_valley_scaled(Wg, sc)
    win = np.exp(-((Wg-Om_min-15*dOm_s)/(50*dOm_s))**2)     # 宽窗压振铃
    ts = np.linspace(0.05/dOm_s, 100/dOm_s, 8000)
    env = np.array([abs(np.trapezoid(rho*win*np.exp(-1j*Wg*t_), Wg)) for t_ in ts])
    # 拍频: 晚期段包络 FFT 主频(消除窗边振铃对极小检测的污染)
    late = ts > 4/dOm_s
    e_l = env[late]*ts[late]           # 去 t^{-1} 趋势
    e_l = e_l - e_l.mean()
    fr = np.fft.rfftfreq(len(e_l), d=ts[1]-ts[0])
    sp = np.abs(np.fft.rfft(e_l))
    ip = 1 + np.argmax(sp[1:])
    # 抛物线插值精化峰位
    if 1 <= ip < len(sp)-1:
        a_, b_, c_ = sp[ip-1], sp[ip], sp[ip+1]
        dd_ = 0.5*(a_-c_)/(a_-2*b_+c_+1e-300)
        f_pk = fr[ip] + dd_*(fr[1]-fr[0])
    else:
        f_pk = fr[ip]
    Tb = 1/f_pk
    Tbeat_list.append(Tb)
    # 交叉时间: 早期 t^{-1/2} 拟合与晚期 t^{-1} 包络峰拟合的交点(经验测量)
    early = (ts > 0.08/dOm_s) & (ts < 0.3/dOm_s)
    A_e = np.exp(np.mean(np.log(env[early]) + 0.5*np.log(ts[early])))
    lt, le = ts[late], env[late]
    pk = [i for i in range(1, len(lt)-1) if le[i] > le[i-1] and le[i] > le[i+1]]
    A_l = np.exp(np.mean(np.log(le[pk]) + np.log(lt[pk]))) if len(pk) > 2 else np.nan
    tstar_list.append((A_l/A_e)**2)
dOm_arr = np.array(dOm_list); Tb_arr = np.array(Tbeat_list)
fig, ax = newfig(2, width=COL2, height=3.0)
m = np.isfinite(Tb_arr)
ax[0].loglog(dOm_arr[m], Tb_arr[m], 'o', color=C["red"], mfc='w', ms=6, label='beat period (numerical)')
ax[0].loglog(dOm_arr, 2*np.pi/dOm_arr, 'k-', lw=1, label=r'$2\pi/\Delta\Omega$')
p = np.polyfit(np.log(dOm_arr[m]), np.log(Tb_arr[m]), 1)[0]
ax[0].set_xlabel(r'directional splitting $\Delta\Omega$')
ax[0].set_ylabel(r'beat period $T_{\rm beat}$')
ax[0].legend(loc='upper right', fontsize=8)
ax[0].text(0.05, 0.1, fr'slope $={p:.3f}$', transform=ax[0].transAxes, fontsize=9)
panel_label(ax[0], '(a) beat period scaling')
# (b) 交叉时间 t* vs ΔΩ
ts_arr = np.array(tstar_list); mt = np.isfinite(ts_arr)
ax[1].loglog(dOm_arr[mt], ts_arr[mt], 's', color=C["blue"], mfc='w', ms=6,
             label=r'measured $t^*$ (envelope-fit crossing)')
cst = np.exp(np.mean(np.log(ts_arr[mt]*dOm_arr[mt])))
ax[1].loglog(dOm_arr, cst/dOm_arr, 'k-', lw=1,
             label=fr'${cst:.2f}/\Delta\Omega$ (fit)')
ax[1].loglog(dOm_arr, 1/dOm_arr, 'k:', lw=0.8, label=r'$1/\Delta\Omega$')
pt = np.polyfit(np.log(dOm_arr[mt]), np.log(ts_arr[mt]), 1)[0]
ax[1].text(0.05, 0.10, fr'slope $={pt:.3f}$', transform=ax[1].transAxes, fontsize=9)
ax[1].set_xlabel(r'directional splitting $\Delta\Omega$')
ax[1].set_ylabel(r'crossover time $t^*$')
ax[1].legend(loc='upper right', fontsize=8)
panel_label(ax[1], '(b) crossover time')
save(fig, "out/sub/fig_t2_7.pdf")
print(f"[fig_t2_7] 拍频标度完成, slope={p:.3f}   t={time.time()-T0:.0f}s")
print("[figs_t2_extra2] 完成")

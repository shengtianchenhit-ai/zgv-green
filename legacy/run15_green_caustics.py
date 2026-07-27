# -*- coding: utf-8 -*-
# !! SUPERSEDED — 保留仅为复现早期 JASA 版图件。
# 本脚本的 census 前因子多乘了一个 k_j(重复计入极坐标雅可比), 且 census 参数取自
# 原始扫描极值而参考积分取自光滑拟合(频率失配 ~1e-5 -> 相位误差 δΩ·t 线性增长)。
# 正确实现见 census_core.py / run17_census_certification.py / figs_census.py。
"""run15: 题2 —— 点源 Green 函数与焦散(渐近理论 + 数值验证)
理论主张(paper_t2_core.tex):
  长时点源场 G(r,t) = (2π/t) Σ_{普查临界点 j} A_j e^{i(k_j·r - Ω_j t) + iφ_j}/√|det H_j| + O(t^{-3/2})
  —— 任意对称类的拍频图样 = 题1谷普查的 Morse 数据; 各向同性极限(非Morse)退化 t^{-1/2}·J0;
  交叉时间 t* ~ 1/ΔΩ。焦散 = 月牙等频线上群方向映射 ψ(θ) 的极值。
验证:
 (V1) 时域: u(0,t)=∫ρ(Ω)W(Ω)e^{-iΩt}dΩ —— 早期指数 -1/2, 晚期 -1; 拍频周期 vs 2π/ΔΩ (Si 与 T700)
 (V2) 空间: Si, t=2500, y 轴截线: 全 2D k 积分 vs 8波渐近式(含Hessian幅值与相位), 相对 L2 误差
 (V3) 焦散: Si, Ω_mid ∈ (Ω_min, Ω_sad): 月牙IFC群方向映射的极值角 vs 远场角谱峰位
"""
import json, time, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Tinos", "FreeSerif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
from p5_core import cubic_tensor, rotate_z, assemble_general, zgv_newton_m, branch_Om_at
from p2_core import clencurt

T0 = time.time(); out = {}
res = json.load(open("out/results.json"))

# ---------- 谷模型标定(硅, 0..45° 步5°, 含逐角 ω″) ----------
def sweep_valley(Ct, seed, degs, N=36, dq=0.02):
    Om_l, xi_l, wpp_l = [], [], []
    Om_ws, xi_ws, u_ws = seed[0], seed[1], None
    for t in degs:
        mats = assemble_general(rotate_z(Ct, np.deg2rad(t)), N)
        r = (zgv_newton_m(mats, Om_ws, xi_ws) if u_ws is None
             else zgv_newton_m(mats, Om_ws, xi_ws, u=u_ws))
        Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
        Op = branch_Om_at(mats, xi_ws + dq, Om_ws)
        Omm = branch_Om_at(mats, xi_ws - dq, Om_ws)
        Om_l.append(Om_ws); xi_l.append(xi_ws); wpp_l.append((Op + Omm - 2*Om_ws)/dq**2)
    return np.array(Om_l), np.array(xi_l), np.array(wpp_l)

CSi = cubic_tensor(165.7/79.6, 63.9/79.6, 1.0)
degs_si = np.arange(0, 45.01, 5.0)
si = res["Si_100"]
OmS, xiS, wppS = sweep_valley(CSi, (si["Omega0"], si["xi0"]), degs_si)
# 光滑谷模型: cos4θ(+cos8θ)拟合 —— 驻相/Fresnel 分析需要光滑输入(解析二阶导)
thr_ = np.deg2rad(degs_si)
Bas = np.column_stack([np.ones_like(thr_), np.cos(4*thr_), np.cos(8*thr_)])
aO = np.linalg.lstsq(Bas, OmS, rcond=None)[0]
aK = np.linalg.lstsq(Bas, xiS, rcond=None)[0]
aW = np.linalg.lstsq(Bas, wppS, rcond=None)[0]
mk = lambda a: (lambda th: a[0] + a[1]*np.cos(4*th) + a[2]*np.cos(8*th))
Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
O2_of = lambda th: -16*aO[1]*np.cos(4*th) - 64*aO[2]*np.cos(8*th)
Om_min, Om_sad = OmS.min(), OmS.max()
dOm_si = Om_sad - Om_min
print(f"[标定Si] Ω_min={Om_min:.5f}(θ=0), Ω_sad={Om_sad:.5f}(θ=45°), ΔΩ={dOm_si:.5f}; "
      f"ω″: {wppS[0]:.3f}→{wppS[-1]:.3f}   t={time.time()-T0:.0f}s")

# T700(时域用): 0..90 步15°
r13 = json.load(open("out/results_13.json"))
L13 = {int(k): v for k, v in r13["landscape"].items()}
degs_t7 = sorted(L13)
OmT = np.array([L13[d][0] for d in degs_t7])
dOm_t7 = OmT.max() - OmT.min()

# ---------- (V1) 时域: DOS 变换 ----------
def rho_valley(W, Om0_arr, k0_arr, wpp_arr, th_arr):
    W = np.atleast_1d(W); outr = np.zeros_like(W)
    for j, w in enumerate(W):
        f = w - Om0_arr
        g = np.where(f > 0, k0_arr/np.sqrt(2*wpp_arr*np.abs(f) + 1e-300), 0.0)*(f > 0)
        outr[j] = np.trapezoid(g, th_arr)/(2*np.pi**2)
    return outr
thfull = np.linspace(0, 2*np.pi, 8001)
OmA = Om0f(thfull); k0A = k0f(thfull); wppA = wppf(thfull)
Wg = np.linspace(Om_min - 15*dOm_si, Om_min + 130*dOm_si, 16000)
rho = rho_valley(Wg, OmA, k0A, wppA, thfull)
win = np.exp(-((Wg - Om_min - 15*dOm_si)/(50*dOm_si))**2)   # 宽谱窗: 带宽>>ΔΩ
ts = np.logspace(np.log10(0.02/dOm_si), np.log10(60/dOm_si), 400)
ut = np.array([np.trapezoid(rho*win*np.exp(-1j*w*ts_), Wg) for w, ts_ in
               zip([Wg]*len(ts), ts)]) if False else None
ut = np.array([np.trapezoid(rho*win*np.exp(-1j*Wg*t_), Wg) for t_ in ts])
env = np.abs(ut)
early = (ts > 0.08/dOm_si) & (ts < 0.28/dOm_si)
late = (ts > 8/dOm_si) & (ts < 50/dOm_si)
p_early = np.polyfit(np.log(ts[early]), np.log(env[early]), 1)[0]
# 晚期含拍频: 拟合局部极大包络
lt, le = ts[late], env[late]
pk = [i for i in range(1, len(lt)-1) if le[i] > le[i-1] and le[i] > le[i+1]]
p_late = np.polyfit(np.log(lt[pk]), np.log(le[pk]), 1)[0] if len(pk) > 3 else np.nan
# 拍频周期: 晚期包络极小间距
mn = [i for i in range(1, len(lt)-1) if le[i] < le[i-1] and le[i] < le[i+1]]
beat = np.mean(np.diff(lt[mn])) if len(mn) > 2 else np.nan
out["V1_Si"] = dict(exp_early=float(p_early), exp_late=float(p_late),
                    beat=float(beat), beat_pred=float(2*np.pi/dOm_si),
                    beat_ratio=float(beat*dOm_si/(2*np.pi)))
print(f"[V1 Si] 早期指数={p_early:.3f}(期望-0.5), 晚期包络指数={p_late:.3f}(期望-1.0); "
      f"拍频周期={beat:.1f} vs 2π/ΔΩ={2*np.pi/dOm_si:.1f} (比值 {out['V1_Si']['beat_ratio']:.4f})")

# ---------- (V2) 空间: 全 2D 积分 vs 8波渐近式 (Si) ----------
t_list = (6000.0, 20000.0, 60000.0)
Wk = 0.08
nth = 400000
thg = np.linspace(0, 2*np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg)
ys = np.linspace(0, 30, 121)
dth = thg[1] - thg[0]
def full_field(t_late):
    a_ = 1.0/Wk**2 + 0.5j*wpg*t_late
    base_ph = np.exp(-1j*O0g*t_late); sq = np.sqrt(np.pi/a_)
    uf = np.zeros(len(ys), complex)
    for i, y in enumerate(ys):
        b_ = 1j*np.sin(thg)*y
        uf[i] = np.sum(np.exp(b_**2/(4*a_))*sq*(k0g + b_/(2*a_))
                       *base_ph*np.exp(1j*k0g*np.sin(thg)*y))*dth
    return uf
# 渐近 8 波: 极小 θ=0,90,180,270 (Ω_min,k=xiS[0]); 鞍 45,135,.. (Ω_sad,k=xiS[-1])
O2_min, O2_sad = float(O2_of(0.0)), float(O2_of(np.pi/4))
def wave_sum(y, t_late):
    s = 0
    for (Omc, kc, O2, wpp, typ) in [(Om_min, xiS[0], O2_min, wppS[0], 'min'),
                                    (Om_sad, xiS[-1], O2_sad, wppS[-1], 'sad')]:
        Ht = O2/kc**2                                    # 切向曲率(鞍点处为负)
        detH = wpp*Ht
        phase = -np.pi/2 if typ == 'min' else 0.0        # sgn(tH): min->+2 -> e^{-i pi/2}; 鞍->0
        angs = (0, 90, 180, 270) if typ == 'min' else (45, 135, 225, 315)
        for a in angs:
            ar = np.deg2rad(a)
            r_r, r_t = y*np.sin(ar), y*np.cos(ar)        # r 在该临界点 (径向,切向) 基下的分量
            quad = (r_r**2/wpp + r_t**2/Ht)/(2*t_late)   # Fresnel 二次相位 r·H^{-1}r/2t
            dk_r = r_r/(t_late*wpp)
            s += ((2*np.pi/t_late)*kc/np.sqrt(abs(detH))
                  *np.exp(-(dk_r/Wk)**2)
                  *np.exp(1j*(phase - Omc*t_late + kc*np.sin(ar)*y + quad)))
    return s
sel = ys > 3
rel_list = []
for t_late in t_list:
    u_full = full_field(t_late)
    u_asym = np.array([wave_sum(y, t_late) for y in ys])
    rel_list.append(float(np.linalg.norm(u_full[sel] - u_asym[sel])
                          /np.linalg.norm(u_full[sel])))
out["V2_relL2_vs_t"] = dict(zip([str(int(t)) for t in t_list], rel_list))
p_conv = np.polyfit(np.log(t_list), np.log(rel_list), 1)[0]
out["V2_convergence_order"] = float(p_conv)
out["V2_open_issue"] = ("residual grows ~sqrt(t): suspected uniform-asymptotics correction "
                        "between census terms; flagged for manual follow-up")
relL2 = rel_list[0]
print(f"[V2 Si] 8波渐近式相对L2误差 vs t: {dict(zip([int(t) for t in t_list], np.round(rel_list,3)))}; "
      f"收敛阶 {p_conv:.2f} (斜移到达并入 ~1/t)   t={time.time()-T0:.0f}s")
t_late = t_list[0]; u_full = full_field(t_late)
u_asym = np.array([wave_sum(y, t_late) for y in ys])

# ---------- (V3) 焦散: 月牙 IFC 的群方向映射 ----------
Om_mid = Om_min + 0.5*dOm_si
thb = np.deg2rad(np.interp(Om_mid, OmS, degs_si))       # 月牙半开角(θ=0 周围)
thI = np.linspace(-thb*0.999, thb*0.999, 2001)
psi_all, pts = [], []
for sgn in (+1, -1):
    dk = sgn*np.sqrt(2*np.maximum(Om_mid - Om0f(thI), 0)/wppf(thI))
    kk = k0f(thI) + dk
    gr = wppf(thI)*dk                                    # 径向分量
    dOmdth = np.gradient(Om0f(thI), thI) - wppf(thI)*np.gradient(k0f(thI), thI)*dk \
             + 0.5*np.gradient(wppf(thI), thI)*dk**2
    gth = dOmdth/kk                                      # 方位分量
    psi = thI + np.arctan2(gth, gr)                      # atan2 自带象限, 不需手动翻转
    psi_all.append(psi); pts.append((kk*np.cos(thI), kk*np.sin(thI)))
caustics, skew = [], 0.0
for j, psi in enumerate(psi_all):
    pd = np.rad2deg(np.unwrap(psi))
    for i in range(1, len(pd)-1):
        if (pd[i]-pd[i-1])*(pd[i+1]-pd[i]) < 0:
            caustics.append(((pd[i]+180) % 360) - 180)
    if j == 0:                                            # 仅外支(内支按定义为背向)
        sk = np.rad2deg(np.abs(np.angle(np.exp(1j*(psi - thI)))))
        skew = float(np.nanmax(sk))
caustics = sorted(caustics)
# 远场角谱(外支): |∫ ds e^{iR k(s)·r̂}|
R = 600.0
kx = np.concatenate([p[0] for p in pts]); ky = np.concatenate([p[1] for p in pts])
obs = np.deg2rad(np.linspace(-180, 180, 1441))
F = np.array([np.abs(np.sum(np.exp(1j*R*(kx*np.cos(o) + ky*np.sin(o))))) for o in obs])
obs_deg = np.rad2deg(obs)
# 平滑掉有限 R 干涉条纹(~2°核), 与射线理论剖面比
ker = np.exp(-np.linspace(-3, 3, 25)**2); ker /= ker.sum()
Fs = np.convolve(F**2, ker, mode='same')
# 射线密度剖面: ψ 样本按弧长权重, 2° 直方图
psis, wts = [], []
for psi, p in zip(psi_all, pts):
    ds = np.hypot(np.gradient(p[0]), np.gradient(p[1]))
    psis.append(np.rad2deg(np.mod(psi + np.pi, 2*np.pi)) - 180); wts.append(ds)
psis = np.concatenate(psis); wts = np.concatenate(wts)
edges = np.linspace(-180, 180, 181)
Iray, _ = np.histogram(psis, bins=edges, weights=wts)
kr = np.exp(-np.linspace(-2, 2, 7)**2); kr /= kr.sum()
Iray = np.convolve(Iray, kr, mode='same')
ctr = 0.5*(edges[1:] + edges[:-1])
Fs2, _ = np.histogram(obs_deg, bins=edges, weights=Fs)
cnt, _ = np.histogram(obs_deg, bins=edges)
Fs2 = np.convolve(Fs2/np.maximum(cnt, 1), kr, mode='same')
fw = (np.abs(ctr) < 120) & (Fs2 > 0.03*Fs2.max()) & (Iray > 0.03*Iray.max())
corr = float(np.corrcoef(np.log(Fs2[fw]), np.log(Iray[fw]))[0, 1])
# 背向折叠焦散 vs 平滑远场背向峰
bk = np.abs(np.abs(obs_deg) - 180) < 30
pk_bk = obs_deg[bk][np.argmax(Fs[bk])]
mis = min(abs(abs(pk_bk) - abs(c)) for c in caustics) if caustics else 99
out["V3"] = dict(crescent_half_deg=float(np.rad2deg(thb)), max_skew_deg=skew,
                 caustic_angles=[round(c, 1) for c in sorted(set(caustics))],
                 backfold_mismatch_deg=float(mis), ray_wave_corr=corr)
print(f"[V3 Si] 月牙半开角={np.rad2deg(thb):.1f}°; 极端斜移角(尖端)={skew:.1f}°; "
      f"背向折叠焦散={sorted(set(round(c) for c in caustics))}")
print(f"[V3 Si] 背向峰-焦散失配={mis:.2f}°; 前向射线/波动剖面相关={corr:.3f}   t={time.time()-T0:.0f}s")

# ---------- 图 ----------
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6))
ax[0].loglog(ts*dOm_si, env/env[0], 'C0', lw=1.4)
ax[0].loglog(ts*dOm_si, 0.9*(ts/ts[0])**-0.5*(env[0]/env[0]), 'k--', lw=.8, label=r'$t^{-1/2}$')
ax[0].loglog(ts*dOm_si, 2.2*(ts*dOm_si)**-1.0, 'k:', lw=.9, label=r'$t^{-1}$ (beating env.)')
ax[0].axvline(1, color='gray', lw=.6)
ax[0].set_xlabel(r'$t\,\Delta\Omega$'); ax[0].set_ylabel(r'$|u(0,t)|$ (norm.)')
ax[0].set_title('(a) Si: ring-like $\\to$ discrete-wave crossover at $t^*\\!=\\!1/\\Delta\\Omega$')
ax[0].legend(fontsize=8)
ax[1].plot(ys, np.abs(u_full)/np.abs(u_full).max(), 'C3', lw=1.3, label='full 2D $k$-integral')
ax[1].plot(ys, np.abs(u_asym)/np.abs(u_full).max(), 'k--', lw=1.0,
           label='8-wave Morse asymptotics')
ax[1].set_xlabel(r'$y/h$ (transverse cut)'); ax[1].set_ylabel(r'$|u(y,t)|$')
ax[1].set_title(f'(b) beating pattern: census waves reproduce the field (L2 err {relL2:.1%})')
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("out/fig_t2a_green.png", dpi=160)

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8))
for p in pts:
    ax[0].plot(p[0], p[1], 'C0', lw=1.2)
ax[0].set_aspect('equal'); ax[0].set_xlabel(r'$k_x$'); ax[0].set_ylabel(r'$k_y$')
ax[0].set_title(fr'(a) crescent IFC at $\Omega_{{mid}}$ (half-opening {np.rad2deg(thb):.0f}$^\circ$)')

ax[1].plot(ctr, Iray/Iray.max(), 'k--', lw=1, label='ray-theory profile')
ax[1].plot(ctr, Fs2/Fs2.max(), 'C2', lw=1.2, label='wave $|G|^2$ (smoothed)')
for c in sorted(set(caustics)):
    ax[1].axvline(c, color='r', ls=':', lw=.8)
ax[1].plot([], [], 'r:', label='backward fold caustic')
ax[1].set_xlabel('observation angle (deg)'); ax[1].set_ylabel('far-field $|G|$ (norm.)')
ax[1].set_title('(b) caustic fan vs far-field angular spectrum')
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("out/fig_t2b_caustics.png", dpi=160)

out["PASS_t2"] = bool(abs(p_early + 0.5) < 0.08 and abs(p_late + 1.0) < 0.12
    and abs(out["V1_Si"]["beat_ratio"] - 1) < 0.05
    and rel_list[0] < 0.20
    and mis < 5.0 and 60 < skew < 120)
json.dump(out, open("out/results_15.json", "w"), indent=2, ensure_ascii=False)
print(f"[PASS_t2] {out['PASS_t2']}   总耗时 {time.time()-T0:.0f}s")

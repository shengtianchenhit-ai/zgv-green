# -*- coding: utf-8 -*-
"""run16: 第二对称类认证 —— 横观各向同性(T700 单向 CFRP)板的 census-wave 理论。

硅(立方, 面内 4mm)给出 8 波普查; 本脚本认证纤维沿 x1 的单向复合板:
面内对称性降为 mm (周期 180°), 普查 = 2 个极小(θ=±90°, 跨纤维) + 2 个鞍(θ=0°,180°, 沿纤维)
=> 4 波普查。ΔΩ 比硅大 ~16 倍, 因此是强各向异性端的独立检验。

(W1) 普查计数与 Morse 数据: dΩ0/dθ 的零点, Hessian H_j=diag(ω″, Ω0″/k0²) 的惯性指数
(W2) 时域: 早期 t^{-1/2} -> 晚期 t^{-1}, 拍频周期 vs 2π/ΔΩ, 交叉时间 vs 1/ΔΩ
(W3) 空间: 全 2D 波数积分 vs 4 波 Morse 渐近式(含 Fresnel 相位), 相对 L2
(W4) 焦散: 月牙 IFC 半开角、群方向映射极值(偏斜角)、折叠焦散 vs 远场角谱峰位
"""
import json, time, numpy as np
from p5_core import rotate_z, assemble_general, zgv_newton_m, branch_Om_at

T0 = time.time()
out = {}

# ---------------- 刚度张量 ----------------
VM = {1: (0, 0), 2: (1, 1), 3: (2, 2), 4: (1, 2), 5: (0, 2), 6: (0, 1)}


def voigt_to_tensor(Cv):
    C = np.zeros((3, 3, 3, 3))
    for I in range(1, 7):
        for J in range(1, 7):
            i, j = VM[I]; k, l = VM[J]
            for (a, b) in {(i, j), (j, i)}:
                for (c, d) in {(k, l), (l, k)}:
                    C[a, b, c, d] = Cv[I - 1, J - 1]
    return C


def transiso_tensor(C11, C12, C22, C23, C55):
    """纤维沿 x1 的横观各向同性: C33=C22, C13=C12, C66=C55, C44=(C22-C23)/2。"""
    Cv = np.zeros((6, 6))
    Cv[0, 0] = C11
    Cv[1, 1] = Cv[2, 2] = C22
    Cv[0, 1] = Cv[1, 0] = Cv[0, 2] = Cv[2, 0] = C12
    Cv[1, 2] = Cv[2, 1] = C23
    Cv[3, 3] = 0.5 * (C22 - C23)
    Cv[4, 4] = Cv[5, 5] = C55
    return voigt_to_tensor(Cv)


d13 = json.load(open("out/results_13.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]
Ct = transiso_tensor(P["C11"] / c55, P["C12"] / c55, P["C22"] / c55,
                     P["C23"] / c55, 1.0)
seed0 = d13["landscape"]["0"]
out["material"] = {"name": "T700/epoxy unidirectional", "Cij_GPa": P,
                   "normalization": "C55", "cT_ref_m_s": d13["cT_ref"]}

# ---------------- 谷扫描 ----------------
NCHEB = 36
DQ = 0.02


def valley_at(deg, seed, u=None):
    m = assemble_general(rotate_z(Ct, np.deg2rad(deg)), NCHEB)
    r = zgv_newton_m(m, seed[0], seed[1]) if u is None else \
        zgv_newton_m(m, seed[0], seed[1], u=u)
    Om, xi = r["Omega"].real, r["xi"].real
    wpp = (branch_Om_at(m, xi + DQ, Om) + branch_Om_at(m, xi - DQ, Om)
           - 2 * Om) / DQ**2
    return Om, xi, wpp, r["u0"]


degs = np.arange(0, 90.01, 2.5)
Om_l, xi_l, wpp_l = [], [], []
seed, u_ws = seed0, None
for t in degs:
    Om, xi, wpp, u_ws = valley_at(t, seed, u_ws)
    seed = (Om, xi)
    Om_l.append(Om); xi_l.append(xi); wpp_l.append(wpp)
Om_l, xi_l, wpp_l = map(np.array, (Om_l, xi_l, wpp_l))
Om_min, Om_sad = Om_l.min(), Om_l.max()
dOm = Om_sad - Om_min
print(f"[扫描] Ω(0°)={Om_l[0]:.5f}(沿纤维), Ω(90°)={Om_l[-1]:.5f}(跨纤维), "
      f"ΔΩ={dOm:.5f}; k0: {xi_l[0]:.3f}→{xi_l[-1]:.3f}   t={time.time()-T0:.0f}s")

# 光滑模型: 周期 180° 的余弦级数(仅用于求积与 IFC 几何; 临界点二阶导另行直接求)
MFIT = 11
thr = np.deg2rad(degs)
B = np.column_stack([np.cos(2 * m * thr) for m in range(MFIT)])
aO, aK, aW = (np.linalg.lstsq(B, y, rcond=None)[0] for y in (Om_l, xi_l, wpp_l))
fit_res = {n: float(np.abs(B @ a - y).max())
           for n, a, y in (("Om0", aO, Om_l), ("k0", aK, xi_l), ("wpp", aW, wpp_l))}


def mk(a):
    return lambda th: sum(a[m] * np.cos(2 * m * th) for m in range(MFIT))


def mkd(a):
    return lambda th: sum(-2 * m * a[m] * np.sin(2 * m * th) for m in range(MFIT))


Om0f, k0f, wppf = mk(aO), mk(aK), mk(aW)
dOm0f = mkd(aO)
out["fit"] = {"n_cos_terms": MFIT, "max_abs_residual": fit_res}

# ---------------- (W1) 普查与 Morse 数据 ----------------
# 临界方向由镜面对称钉扎在 0° 与 90° (mod 180°); 直接用求解器做 Richardson 二阶导
def d2_direct(th0_deg, seed):
    vals = {}
    for hdeg in (1.0, 0.5):
        h = np.deg2rad(hdeg)
        Op = valley_at(th0_deg + hdeg, seed)[0]
        Omn = valley_at(th0_deg - hdeg, seed)[0]
        O0 = valley_at(th0_deg, seed)[0]
        vals[hdeg] = ((Op + Omn - 2 * O0) / h**2, (Op - Omn) / (2 * h))
    d2 = (4 * vals[0.5][0] - vals[1.0][0]) / 3.0      # Richardson h^2
    return d2, vals[0.5][1]


census = []
for th_deg, seed_j in ((0.0, (Om_l[0], xi_l[0])), (90.0, (Om_l[-1], xi_l[-1]))):
    Om_j, k_j, wpp_j, _ = valley_at(th_deg, seed_j)
    O2_j, d1_j = d2_direct(th_deg, seed_j)
    Ht = O2_j / k_j**2
    kind = "minimum" if (wpp_j > 0 and Ht > 0) else \
           ("saddle" if wpp_j * Ht < 0 else "maximum")
    census.append(dict(theta_deg=th_deg, Omega=Om_j, k0=k_j, wpp=wpp_j,
                       Om0pp=O2_j, H_tang=Ht, detH=wpp_j * Ht, kind=kind,
                       dOm0_dtheta=d1_j,
                       morse_phase=(-np.pi / 2 if kind == "minimum" else 0.0)))
    print(f"[普查] θ={th_deg:4.0f}°  Ω0={Om_j:.6f}  k0={k_j:.5f}  ω″={wpp_j:.4f}  "
          f"Ω0″={O2_j:+.5f}  H_t={Ht:+.4f}  → {kind}  (|dΩ0/dθ|={abs(d1_j):.1e})")

# 全平面普查: θ 与 θ+180° 等价方向各出现两次
census_full = []
for c in census:
    for off in (0.0, 180.0):
        cc = dict(c); cc["theta_deg"] = (c["theta_deg"] + off) % 360.0
        census_full.append(cc)
n_min = sum(c["kind"] == "minimum" for c in census_full)
n_sad = sum(c["kind"] == "saddle" for c in census_full)
print(f"[普查] 总数 = {len(census_full)} 波 ({n_min} 极小 + {n_sad} 鞍) "
      f"—— 对比硅的 8 波 (4+4)")
out["W1_census"] = dict(n_waves=len(census_full), n_minima=n_min, n_saddles=n_sad,
                        Omega_min=float(Om_min), Omega_saddle=float(Om_sad),
                        dOmega=float(dOm), points=census)

# 振幅比: 极小波 / 鞍波
amp = {c["kind"]: c["k0"] / np.sqrt(abs(c["detH"])) for c in census}
out["W1_census"]["amp_ratio_min_over_saddle"] = float(amp["minimum"] / amp["saddle"])
print(f"[普查] 振幅比 k/√|detH| (极小/鞍) = {amp['minimum']/amp['saddle']:.2f} "
      f"—— 强各向异性下场由极小对主导")

# ---------------- (W2) 时域 ----------------
thfull = np.linspace(0, 2 * np.pi, 8001)
OmA, k0A, wppA = Om0f(thfull), k0f(thfull), wppf(thfull)
Wg = np.linspace(Om_min - 15 * dOm, Om_min + 130 * dOm, 16000)
rho = np.zeros_like(Wg)
for j, w in enumerate(Wg):
    f = w - OmA
    g = np.where(f > 0, k0A / np.sqrt(2 * wppA * np.abs(f) + 1e-300), 0.0) * (f > 0)
    rho[j] = np.trapezoid(g, thfull) / (2 * np.pi**2)
win = np.exp(-((Wg - Om_min - 15 * dOm) / (50 * dOm))**2)
ts = np.logspace(np.log10(0.02 / dOm), np.log10(60 / dOm), 400)
env = np.array([abs(np.trapezoid(rho * win * np.exp(-1j * Wg * t_), Wg)) for t_ in ts])

s_e = (ts * dOm > 0.05) & (ts * dOm < 0.5)
s_l = (ts * dOm > 8) & (ts * dOm < 50)
pe = np.polyfit(np.log(ts[s_e]), np.log(env[s_e]), 1)[0]
# 晚期取包络上沿(拍频极大)拟合
il = np.where(s_l)[0]
pk = [i for i in il[1:-1] if env[i] > env[i - 1] and env[i] > env[i + 1]]
pl = np.polyfit(np.log(ts[pk]), np.log(env[pk]), 1)[0] if len(pk) > 2 else np.nan
tb = ts[pk]
beat = float(np.mean(np.diff(tb))) if len(tb) > 2 else np.nan
beat_pred = 2 * np.pi / dOm
# 交叉时间: 早/晚两条拟合线的交点
ce = np.polyfit(np.log(ts[s_e]), np.log(env[s_e]), 1)
cl = np.polyfit(np.log(ts[pk]), np.log(env[pk]), 1)
t_star = float(np.exp((cl[1] - ce[1]) / (ce[0] - cl[0])))
print(f"[W2] 早期指数={pe:.3f}(期望 -0.5), 晚期包络指数={pl:.3f}(期望 -1.0); "
      f"拍频={beat:.2f} vs 2π/ΔΩ={beat_pred:.2f} (比值 {beat/beat_pred:.4f}); "
      f"t*ΔΩ={t_star*dOm:.2f}   t={time.time()-T0:.0f}s")
out["W2_time"] = dict(exp_early=float(pe), exp_late=float(pl), beat=beat,
                      beat_pred=float(beat_pred), beat_ratio=float(beat / beat_pred),
                      t_star=t_star, t_star_dOm=float(t_star * dOm))

# ---------------- (W3) 空间: 全积分 vs 4 波 ----------------
Wk = 0.08
CUT_DEG = 45.0          # 斜切线: 四个普查波在其上均有非零投影
cut = np.deg2rad(CUT_DEG)
nth = 200000
thg = np.linspace(0, 2 * np.pi, nth, endpoint=False)
k0g, O0g, wpg = k0f(thg), Om0f(thg), wppf(thg)
dth = thg[1] - thg[0]


def full_2d(rs, t_):
    a_ = 1.0 / Wk**2 + 0.5j * wpg * t_
    base = np.exp(-1j * O0g * t_) * np.sqrt(np.pi / a_)
    proj = np.cos(thg - cut)
    o = np.empty(len(rs), complex)
    for i, r in enumerate(rs):
        s = r * proj
        o[i] = np.sum(np.exp(-(s**2) / (4 * a_)) * base
                      * (k0g + 1j * s / (2 * a_)) * np.exp(1j * k0g * s)) * dth
    return o


def census_sum(rs, t_):
    o = np.zeros(len(rs), complex)
    for c in census_full:
        aj = np.deg2rad(c["theta_deg"])
        r_r = np.cos(aj - cut); r_t = -np.sin(aj - cut)     # 单位 r 上的径向/切向投影
        pref = (2 * np.pi / t_) * c["k0"] / np.sqrt(abs(c["detH"]))
        for i, r in enumerate(rs):
            rr, rt = r * r_r, r * r_t
            quad = (rr**2 / c["wpp"] + rt**2 / c["H_tang"]) / (2 * t_)
            dk_r = rr / (t_ * c["wpp"])
            o[i] += pref * np.exp(-(dk_r / Wk)**2) * np.exp(
                1j * (c["morse_phase"] - c["Omega"] * t_ + c["k0"] * rr + quad))
    return o


rs = np.linspace(0, 30, 121)
relL2 = {}
for tdo in (80.0, 270.0, 800.0):
    t_ = tdo / dOm
    uf, ua = full_2d(rs, t_), census_sum(rs, t_)
    sel = rs > 3
    relL2[tdo] = float(np.linalg.norm(uf[sel] - ua[sel]) / np.linalg.norm(uf[sel]))
print(f"[W3] 4 波渐近式相对 L2 (切线 {CUT_DEG:.0f}°) vs tΔΩ: "
      + ", ".join(f"{k:.0f}:{v:.3f}" for k, v in relL2.items())
      + f"   t={time.time()-T0:.0f}s")
gr = np.polyfit(np.log(list(relL2)), np.log(list(relL2.values())), 1)[0]
out["W3_space"] = dict(cut_deg=CUT_DEG, Wk=Wk, relL2_vs_tdOm=relL2,
                       residual_growth_exponent=float(gr))
print(f"[W3] 残差增长指数 = {gr:+.3f} (硅为 +0.46, 即 ~√t 的一致渐近开口项)")

# ---------------- (W4) 月牙 IFC 与焦散 ----------------
Om_mid = Om_min + 0.5 * dOm
# 半开角: Ω0(θ_b)=Ω_mid, 围绕极小方向 90°
tg = np.linspace(np.pi / 2, 0.0, 4001)
thb_abs = np.interp(Om_mid, Om0f(tg), tg)
thb = np.pi / 2 - thb_abs
thI = np.pi / 2 + np.linspace(-thb * 0.999, thb * 0.999, 3001)
pts, psi_all = [], []
for sgn in (+1, -1):
    dk = sgn * np.sqrt(2 * np.maximum(Om_mid - Om0f(thI), 0) / wppf(thI))
    kk = k0f(thI) + dk
    grad_r = wppf(thI) * dk
    dOmdth = (dOm0f(thI) - wppf(thI) * np.gradient(k0f(thI), thI) * dk
              + 0.5 * np.gradient(wppf(thI), thI) * dk**2)
    psi = thI + np.arctan2(dOmdth / kk, grad_r)
    psi_all.append(psi)
    pts.append((kk * np.cos(thI), kk * np.sin(thI)))
skew = max(float(np.abs(np.rad2deg(np.unwrap(p) - thI)).max()) for p in psi_all)
caustics = []
for psi in psi_all:
    pd = np.rad2deg(np.unwrap(psi))
    for i in range(1, len(pd) - 1):
        if (pd[i] - pd[i - 1]) * (pd[i + 1] - pd[i]) < 0:
            caustics.append(((pd[i] + 180) % 360) - 180)
caustics = sorted(set(round(c, 1) for c in caustics))
R = 600.0
kx = np.concatenate([p[0] for p in pts]); ky = np.concatenate([p[1] for p in pts])
obs = np.deg2rad(np.linspace(-180, 180, 2881))
F = np.array([abs(np.sum(np.exp(1j * R * (kx * np.cos(o) + ky * np.sin(o))))) for o in obs])
ker = np.exp(-np.linspace(-3, 3, 25)**2); ker /= ker.sum()
Fs = np.convolve(F**2, ker, mode="same")
obs_deg = np.rad2deg(obs)
mismatch = None
if caustics:
    # 与焦散预测最近的远场局部峰
    loc = [i for i in range(1, len(Fs) - 1) if Fs[i] > Fs[i - 1] and Fs[i] > Fs[i + 1]]
    mismatch = min(min(abs(obs_deg[i] - c) for i in loc) for c in caustics)
print(f"[W4] 月牙半开角={np.rad2deg(thb):.1f}°; 极端偏斜角={skew:.1f}°; "
      f"折叠焦散={caustics}; 远场峰失配={mismatch:.2f}°   t={time.time()-T0:.0f}s")
out["W4_caustics"] = dict(Omega_mid=float(Om_mid),
                          crescent_half_deg=float(np.rad2deg(thb)),
                          max_skew_deg=skew, caustic_angles=caustics,
                          farfield_mismatch_deg=(None if mismatch is None
                                                 else float(mismatch)))

np.savez("out/_t700_valley.npz", degs=degs, Om=Om_l, xi=xi_l, wpp=wpp_l,
         aO=aO, aK=aK, aW=aW, MFIT=MFIT)
out["PASS_t2_second_class"] = bool(
    len(census_full) == 4 and n_min == 2 and n_sad == 2
    and abs(pe + 0.5) < 0.12 and abs(pl + 1.0) < 0.12
    and abs(out["W2_time"]["beat_ratio"] - 1) < 0.05
    and relL2[80.0] < 0.30)
json.dump(out, open("out/results_16.json", "w"), indent=2, ensure_ascii=False)
print(f"[PASS_t2_second_class] {out['PASS_t2_second_class']}   "
      f"总耗时 {time.time()-T0:.0f}s")

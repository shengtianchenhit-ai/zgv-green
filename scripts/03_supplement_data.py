# -*- coding: utf-8 -*-
"""run18_supplement.py — 支撑附件(Supplementary Material)的全部数值实验。

一律使用修正后的 census_core 实现(前因子不含多余的 k_j, census 参数与参考积分同源),
输出 data/output/results_18.json 与 figures/fig_S1.pdf。

S3  前因子的两种等价写法: 笛卡尔 A_j/√|det H_j| vs 极坐标 k_j A_j/√(ω″|Ω0″|)
S4  参数自洽性: 谷频率失配 δΩ 引起的 δΩ·t 相位漂移(四种参数组合 × 四个时间)
S6  稳健性: 切线角 / 源带宽 W_k / 角向求积点数 / 时域网格 / 拟合谐波数
S7  两个对称类的完整普查表
"""
import json, time, numpy as np
from zgvcensus.paths import DATA_IN, DATA_OUT, FIGURES
from zgvcensus import census as cc

T0 = time.time()
OUT = {}
TDO = (80.0, 270.0, 800.0, 2400.0)


def load(tag):
    d = np.load(DATA_OUT / f"valley_{tag}.npz")
    vm = cc.ValleyModel(d["degs"], d["Om"], d["xi"], d["wpp"], list(d["harm"]))
    return d, vm, float(d["Om"].min()), float(d["Om"].max() - d["Om"].min())


dSi, vSi, OmSi, dOSi = load("Si_cubic")
dT7, vT7, OmT7, dOT7 = load("T700_transiso")
cSi, cT7 = vSi.census(), vT7.census()

# ============================================================ S3 前因子等价性
eq = []
for tag, cen in (("Si_cubic", cSi), ("T700_transiso", cT7)):
    for c in cen:
        cart = 1.0 / np.sqrt(abs(c["detH"]))
        polar = c["k0"] / np.sqrt(abs(c["wpp"] * c["Om0pp"]))
        eq.append(dict(material=tag, theta_deg=round(c["theta_deg"], 2),
                       cartesian=cart, polar=polar,
                       rel_diff=abs(cart - polar) / cart))
OUT["S3_prefactor_equivalence"] = dict(
    max_rel_diff=max(e["rel_diff"] for e in eq), entries=eq)
print(f"[S3] 笛卡尔/极坐标前因子最大相对差 = "
      f"{OUT['S3_prefactor_equivalence']['max_rel_diff']:.2e}")


# ============================================================ S4 参数自洽性
def rel_curve(vm, cen, dOm, cut_deg, raw=None, kj=False, Wk=0.08):
    rs = np.linspace(0, 30, 121)
    cut = np.deg2rad(cut_deg)
    errs = {}
    for tdo in TDO:
        t = tdo / dOm
        uf = cc.reference_field(rs, t, cut, vm, Wk)
        ua = np.zeros(len(rs), complex)
        for c in cen:
            Om, k0, wp, Ht = c["Omega"], c["k0"], c["wpp"], c["H_tang"]
            if raw is not None:                      # 故意换成原始扫描极值
                key = int(np.argmin(raw["Om"])) if c["kind"] == "minimum" \
                    else int(np.argmax(raw["Om"]))
                Om, k0, wp = (float(raw["Om"][key]), float(raw["xi"][key]),
                              float(raw["wpp"][key]))
                Ht = c["Om0pp"] / k0 ** 2
            det = wp * Ht
            pr, pt = np.cos(c["theta"] - cut), -np.sin(c["theta"] - cut)
            rr, rt = rs * pr, rs * pt
            amp = (2 * np.pi / t) * (k0 if kj else 1.0) / np.sqrt(abs(det))
            ua += amp * np.exp(-((rr / (t * wp)) / Wk) ** 2) * np.exp(
                1j * (c["morse_phase"] - Om * t + k0 * rr
                      + (rr ** 2 / wp + rt ** 2 / Ht) / (2 * t)))
        errs[tdo] = cc.rel_L2(rs, uf, ua)
    order = float(np.polyfit(np.log(list(errs)), np.log(list(errs.values())), 1)[0])
    return errs, order


VAR = [("raw, spurious $k_j$", dSi, True),
       ("fit, spurious $k_j$", None, True),
       ("raw, correct", dSi, False),
       ("fit, correct", None, False)]
s4 = []
for lbl, raw, kj in VAR:
    e, o = rel_curve(vSi, cSi, dOSi, 90.0, raw=raw, kj=kj)
    s4.append(dict(variant=lbl, rel_L2=e, order=o))
    print(f"[S4] {lbl:38s} " + " ".join(f"{v:.4f}" for v in e.values())
          + f"   阶 {o:+.3f}")
dOm_mismatch = dict(
    Omega_min_raw=float(dSi["Om"].min()), Omega_min_fit=float(vSi.Om0(0.0)),
    Omega_sad_raw=float(dSi["Om"].max()), Omega_sad_fit=float(vSi.Om0(np.pi / 4)))
dOm_mismatch["delta_min"] = dOm_mismatch["Omega_min_fit"] - dOm_mismatch["Omega_min_raw"]
dOm_mismatch["delta_sad"] = dOm_mismatch["Omega_sad_fit"] - dOm_mismatch["Omega_sad_raw"]
OUT["S4_self_consistency"] = dict(variants=s4, mismatch=dOm_mismatch,
                                  t_range=list(TDO))
print(f"[S4] 谷频率失配 δΩ: 极小 {dOm_mismatch['delta_min']:+.2e}, "
      f"鞍 {dOm_mismatch['delta_sad']:+.2e}")

# ============================================================ S6 稳健性
rob = {}
rs = np.linspace(0, 30, 121)
t_ref = 800.0 / dOSi
rob["cut_angle_Si"] = {}
for cd in (0, 15, 30, 45, 60, 75, 90):
    uf = cc.reference_field(rs, t_ref, np.deg2rad(cd), vSi, 0.08)
    ua = cc.census_field(rs, t_ref, np.deg2rad(cd), cSi, 0.08)
    rob["cut_angle_Si"][cd] = cc.rel_L2(rs, uf, ua)
print("[S6] 切线角 (Si, tΔΩ=800): "
      + ", ".join(f"{k}°:{v:.4f}" for k, v in rob["cut_angle_Si"].items()))

rob["bandwidth_Si"] = {}
for Wk in (0.04, 0.08, 0.16, 0.32, 0.64):
    uf = cc.reference_field(rs, t_ref, np.deg2rad(90), vSi, Wk)
    ua = cc.census_field(rs, t_ref, np.deg2rad(90), cSi, Wk)
    rob["bandwidth_Si"][Wk] = cc.rel_L2(rs, uf, ua)
print("[S6] 源带宽 W_k: " + ", ".join(f"{k}:{v:.4f}"
                                     for k, v in rob["bandwidth_Si"].items()))

rob["quadrature_Si"] = {}
for nth in (50000, 100000, 200000, 300000, 600000):
    uf = cc.reference_field(rs, t_ref, np.deg2rad(90), vSi, 0.08, nth=nth)
    ua = cc.census_field(rs, t_ref, np.deg2rad(90), cSi, 0.08)
    rob["quadrature_Si"][nth] = cc.rel_L2(rs, uf, ua)
print("[S6] 角向求积: " + ", ".join(f"{k}:{v:.4f}"
                                  for k, v in rob["quadrature_Si"].items()))

rob["time_grid_T700"] = {}
for nW, nth in ((16000, 8001), (48000, 8001), (16000, 40001),
                (48000, 40001), (120000, 80001)):
    ts, env = cc.ringdown(vT7, OmT7, dOT7, nW=nW, nth=nth)
    pe, pl, _ = cc.fit_ringdown(ts, env, dOT7)
    rob["time_grid_T700"][f"{nW}/{nth}"] = dict(early=pe, late=pl)
print("[S6] T700 时域网格: " + ", ".join(
    f"{k}:{v['late']:+.3f}" for k, v in rob["time_grid_T700"].items()))

rob["harmonics_caustics"] = {}
for tag, d, harms in (("Si_cubic", dSi, ([0, 4, 8], [0, 4, 8, 12], [0, 4, 8, 12, 16])),
                      ("T700_transiso", dT7, (list(range(0, 13, 2)),
                                              list(range(0, 21, 2)),
                                              list(range(0, 33, 2))))):
    rob["harmonics_caustics"][tag] = []
    for h in harms:
        v = cc.ValleyModel(d["degs"], d["Om"], d["xi"], d["wpp"], h)
        cen = v.census()
        cm = min(cen, key=lambda c: c["Omega"])
        nxt = min(c["theta"] for c in cen if c["theta"] > cm["theta"] + 1e-6)
        dO = float(d["Om"].max() - d["Om"].min())
        thb, br = cc.crescent(v, float(d["Om"].min()) + 0.5 * dO, cm["theta"], nxt)
        sk, ca = cc.skew_and_caustics(br)
        rob["harmonics_caustics"][tag].append(
            dict(m_max=max(h), n_census=len(cen),
                 half_deg=float(np.rad2deg(thb)), skew_deg=sk, caustics=ca))
    print(f"[S6] {tag} 焦散稳定性: "
          + " | ".join(f"m≤{r['m_max']}: {r['n_census']}波 "
                       f"{r['half_deg']:.1f}° {r['skew_deg']:.1f}° {r['caustics']}"
                       for r in rob["harmonics_caustics"][tag]))
OUT["S6_robustness"] = rob

# ============================================================ S7 完整普查表
def census_table(cen):
    return [dict(theta_deg=round(c["theta_deg"], 2), kind=c["kind"],
                 Omega=c["Omega"], k0=c["k0"], wpp=c["wpp"], Om0pp=c["Om0pp"],
                 H_tang=c["H_tang"], detH=c["detH"],
                 morse_phase_over_pi=c["morse_phase"] / np.pi,
                 amplitude=1.0 / np.sqrt(abs(c["detH"]))) for c in cen]


OUT["S7_census"] = {"Si_cubic": census_table(cSi),
                    "T700_transiso": census_table(cT7)}

json.dump(OUT, open(DATA_OUT / "results_18.json", "w"), indent=1, ensure_ascii=False)

# ============================================================ 图 S1
from zgvcensus.plotstyle import newfig, save, C
from matplotlib import rcParams
from matplotlib import _mathtext
_mathtext.SHRINK_FACTOR = 0.8
rcParams.update({"savefig.bbox": None, "font.size": 10, "axes.labelsize": 10,
                 "xtick.labelsize": 10, "ytick.labelsize": 10,
                 "legend.fontsize": 10})
TW = 390.0 / 72.27
fig, ax = newfig(1, width=TW, height=3.2)
# 四条曲线: 两条"多余 k_j"的几乎重合, 用不同线型区分; 图例放顶部空白带并做交叠校验
STY = [dict(marker="o", ls="-", color=C["red"]),
       dict(marker="s", ls="--", color=C["orange"]),
       dict(marker="^", ls="-", color=C["green"]),
       dict(marker="D", ls="-", color=C["blue"])]
for v, st in zip(s4, STY):
    x = np.array(list(v["rel_L2"])); y = np.array(list(v["rel_L2"].values()))
    ax.loglog(x, y, ms=5, lw=1.3, **st,
              label=v["variant"] + f" (${v['order']:+.2f}$)")
xr = np.array([70, 3000])
ax.loglog(xr, 3.0 * xr ** -1.0, "k:", lw=1.0, label=r"theoretical $t^{-1}$")
ax.set_xlabel(r"$t\,\Delta\Omega$")
ax.set_ylabel(r"relative $L^2$ error")
ax.set_ylim(5e-4, 3.0)                    # 顶部留出无数据的空白带供图例落座


def _clash(ax, lg):
    """图例是否压住任何**线段**(而非仅顶点): 在对数坐标下沿每段加密采样再判断。
    只测顶点会漏掉四点折线整段穿过图例框的情形。"""
    fig.canvas.draw()
    bb = lg.get_window_extent().transformed(ax.transData.inverted())
    xlo, xhi = min(bb.x0, bb.x1), max(bb.x0, bb.x1)
    ylo, yhi = min(bb.y0, bb.y1), max(bb.y0, bb.y1)
    for ln in ax.get_lines():
        X = np.asarray(ln.get_xdata(), float); Y = np.asarray(ln.get_ydata(), float)
        if X.size < 2:
            continue
        lx, ly = np.log10(X), np.log10(Y)
        tt = np.linspace(0, 1, 400)
        idx = np.linspace(0, len(lx) - 1, len(lx))
        px = 10 ** np.interp(tt * (len(lx) - 1), idx, lx)
        py = 10 ** np.interp(tt * (len(lx) - 1), idx, ly)
        if ((px >= xlo) & (px <= xhi) & (py >= ylo) & (py <= yhi)).any():
            return True
    return False


lg = ax.legend(loc="upper center", ncol=2, fontsize=10, handlelength=1.6,
               borderpad=0.35, labelspacing=0.25, columnspacing=1.2)
for _ in range(8):
    if not _clash(ax, lg):
        break
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 10 ** (0.15 * np.log10(hi / lo)))
else:
    print("   [warn] fig_S1 图例仍与数据交叠")
save(fig, str(FIGURES / "fig_S1.pdf"))
print(f"[图 S1] 完成   总耗时 {time.time()-T0:.0f}s")

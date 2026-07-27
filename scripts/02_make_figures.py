# -*- coding: utf-8 -*-
"""figs_census.py — 全部出版图件(基于 census_core 的自洽实现)。

排版约定(使标注与图形内容的重叠在构造上不可能发生):
  * 面板标签一律画在**坐标轴外**(轴框左上角之上), 不占用数据区;
  * 图例所在角落先用 headroom() 撑出空白带;
  * 长说明性文字不进坐标轴, 一律移到 LaTeX 图注中。

  fig_t2_1  Si: (a) 时域交叉  (b) 空间截线 全积分 vs 8 波普查
  fig_t2_2  Si: (a) 月牙 IFC  (b) 焦散扇 vs 远场角谱
  fig_t2_3  Si: (a) 时域波形与拍频包络  (b) 早期细节
  fig_t2_4  Si: 月牙 IFC 随频率的拓扑演化
  fig_t2_5  Si: 群方向映射与功率流偏斜
  fig_t2_6  Si: 二维点源波场快照
  fig_t2_7  Si: 拍频周期与 ΔΩ 的标度
  fig_t2_8  T700 第二对称类: 谷函数 / 空间截线 / 背向折叠扇
  fig_t2_9  收敛证书: 两类均为 t^{-1}
"""
import json, time, numpy as np
from zgvcensus.paths import DATA_IN, DATA_OUT, FIGURES
from zgvcensus.plotstyle import newfig, save, C
import matplotlib.pyplot as plt
from matplotlib import rcParams
from zgvcensus import census as cc

# --- 版面锁定 -------------------------------------------------------------
# Ultrasonics (elsarticle, review, 12pt) 版心宽 = 390.0pt = 5.396 in。
# 图件按**最终插入尺寸**生成, 缩放因子恒为 1, 因此图中字号即正文所见字号。
# bbox="tight" 会裁掉留白从而改变缩放, 这里关闭以保证尺寸精确可控。
TW = 390.0 / 72.27          # 整栏宽 (in)
FRAC_SMALL = 0.72           # 单панel 图的插入比例
TWS = FRAC_SMALL * TW
# 数学上下标: matplotlib 默认收缩 0.7 倍, 会把 8pt 的 $t^{-1/2}$ 压到 5.6pt。
# 收紧到 0.8, 配合 10pt 基准字号, 使**包括指数在内**的最小字形恰为 8.0pt。
from matplotlib import _mathtext
_mathtext.SHRINK_FACTOR = 0.8
_mathtext.NUM_SIZE_LEVELS = 4

rcParams.update({
    "savefig.bbox": None,
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
FS = 10                     # 图内任何显式字号的下限(指数为其 0.8 倍 = 8.0pt)

T0 = time.time()
R17 = json.load(open(DATA_OUT / "results_17.json"))
Wk = 0.08


# ---------------------------------------------------------------- 排版助手
def plabel(ax, s):
    """面板标签: 画在坐标轴外的左上方。"""
    ax.text(-0.02, 1.03, s, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")


def headroom(ax, frac=0.35, log=False, where="top"):
    """在数据上/下方撑出空白带, 供图例落座。"""
    lo, hi = ax.get_ylim()
    if log:
        f = 10**(frac * np.log10(hi / lo))
        ax.set_ylim(lo / f, hi) if where == "bottom" else ax.set_ylim(lo, hi * f)
    else:
        d = (hi - lo) * frac
        ax.set_ylim(lo - d, hi) if where == "bottom" else ax.set_ylim(lo, hi + d)


def _legend_clashes(ax, lg):
    """图例是否压住了 (i) 任何数据点, 或 (ii) 任何插图(含其标题/刻度)。"""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb_disp = lg.get_window_extent()
    for ch in getattr(ax, "child_axes", []):          # 插图
        if bb_disp.overlaps(ch.get_tightbbox(rend)):
            return True
    bb = bb_disp.transformed(ax.transData.inverted())
    for ln in ax.get_lines():
        x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
        if x.size == 0:
            continue
        m = np.isfinite(x) & np.isfinite(y)
        if not m.any():
            continue
        if (((x[m] >= min(bb.x0, bb.x1)) & (x[m] <= max(bb.x0, bb.x1))
             & (y[m] >= min(bb.y0, bb.y1)) & (y[m] <= max(bb.y0, bb.y1)))).any():
            return True
    return False


def fit_legend(ax, loc, log=False, tries=8, alt=(), **kw):
    """放置图例并自动验证其不压住数据、也不压住插图。
    先在备选位置中挑一个干净的; 都不行再朝图例所在方向加大留白重试。"""
    for cand in (loc,) + tuple(alt):
        lg = ax.legend(loc=cand, **kw)
        if not _legend_clashes(ax, lg):
            return lg, 0
        lg.remove()
    lg = ax.legend(loc=loc, **kw)
    where = "bottom" if "lower" in loc else "top"
    for it in range(tries):
        if not _legend_clashes(ax, lg):
            return lg, it
        headroom(ax, 0.18, log=log, where=where)
    print(f"   [warn] legend overlap unresolved on {ax.get_ylabel()!r}")
    return lg, tries


def mark_caustics(ax, angles, frac=1.07, label=None):
    """在数据上方用向下三角标出折叠焦散角。
    贯穿全高的虚线在焦散点密集时会形成一片"帘子"盖住数据, 三角标记则不侵占数据区。"""
    lo, hi = ax.get_ylim()
    y = lo + (hi - lo) * frac
    ax.plot(list(angles), [y] * len(angles), ls="none", marker="v", ms=5,
            mfc=C["red"], mec=C["red"], clip_on=False, label=label, zorder=5)
    ax.set_ylim(lo, max(hi, y + 0.05 * (hi - lo)))
    for a in angles:
        ax.plot([a, a], [lo, lo + (hi - lo) * 0.045], color=C["red"], lw=1.0,
                zorder=5)


def place_inset(ax, w=0.34, h=0.44, cands=((0.60, 0.48), (0.32, 0.50), (0.06, 0.48))):
    """在主坐标轴内找一处**确无数据**的矩形放插图: 逐个候选位置换算成数据坐标,
    检查其覆盖的 x 区间内数据最大值是否低于矩形下沿, 通过才采用。"""
    x0d, x1d = ax.get_xlim(); y0d, y1d = ax.get_ylim()
    series = [(np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float))
              for l in ax.get_lines() if np.size(l.get_xdata()) > 2]
    for (fx, fy) in cands:
        xa = x0d + (x1d - x0d) * fx
        xb = x0d + (x1d - x0d) * (fx + w)
        yb = y0d + (y1d - y0d) * fy
        if all(not ((X >= xa) & (X <= xb)).any()
               or np.nanmax(Y[(X >= xa) & (X <= xb)]) <= yb for X, Y in series):
            return ax.inset_axes([fx, fy, w, h])
    print(f"   [warn] no clear inset slot on {ax.get_ylabel()!r}")
    return ax.inset_axes([cands[0][0], cands[0][1], w, h])


def wrap_to(deg, val, lo, hi, pad=10.0):
    """角度是周期量, 取哪一段窗口是自由的。按 360° 周期把角谱重排到 [lo, hi],
    窗口按各材料的特征位置选取, 使显著峰落在窗口内部而非贴死在边缘。"""
    d = np.concatenate([deg - 360.0, deg, deg + 360.0])
    v = np.concatenate([val, val, val])
    m = (d >= lo - pad) & (d <= hi + pad)
    o = np.argsort(d[m])
    return d[m][o], v[m][o]


def fold_to(angles, lo, hi):
    a = np.asarray(angles, float)
    a = np.where(a < lo, a + 360.0, a)
    return list(np.where(a > hi, a - 360.0, a))


def load(tag):
    d = np.load(DATA_OUT / f"valley_{tag}.npz")
    vm = cc.ValleyModel(d["degs"], d["Om"], d["xi"], d["wpp"], list(d["harm"]))
    return d, vm, float(d["Om"].min()), float(d["Om"].max() - d["Om"].min()), vm.census()


dSi, vSi, OmSi, dOSi, cSi = load("Si_cubic")
dT7, vT7, OmT7, dOT7, cT7 = load("T700_transiso")


def field_pair(vm, cen, dOm, tdo, cut_deg, rmax=30.0, n=121):
    t = tdo / dOm
    rs = np.linspace(0, rmax, n)
    cut = np.deg2rad(cut_deg)
    return rs, cc.reference_field(rs, t, cut, vm, Wk), \
        cc.census_field(rs, t, cut, cen, Wk), t


def crescent_pack(vm, cen, Om_min, dOm):
    cm = min(cen, key=lambda c: c["Omega"])
    nxt = min((c["theta"] for c in cen if c["theta"] > cm["theta"] + 1e-6),
              default=cm["theta"] + np.pi / 2)
    thb, br = cc.crescent(vm, Om_min + 0.5 * dOm, cm["theta"], nxt)
    skew, caus = cc.skew_and_caustics(br)
    kx = np.concatenate([b["kx"] for b in br]); ky = np.concatenate([b["ky"] for b in br])
    obs = np.deg2rad(np.linspace(-180, 180, 2881))
    F = np.array([abs(np.sum(np.exp(1j * 600.0 * (kx * np.cos(o) + ky * np.sin(o)))))
                  for o in obs])
    ker = np.exp(-np.linspace(-3, 3, 25)**2); ker /= ker.sum()
    return thb, br, skew, caus, np.rad2deg(obs), np.convolve(F**2, ker, mode="same")


thbS, brS, skS, caS, odS, FsS = crescent_pack(vSi, cSi, OmSi, dOSi)

# ===================================================== fig_t2_1
fig, ax = newfig(2, width=TW, height=3.1)
ts, env = cc.ringdown(vSi, OmSi, dOSi)
B = R17["Si_cubic"]["B_time"]
ax[0].loglog(ts * dOSi, env / env[0], color=C["blue"], lw=1.4)
ax[0].loglog(ts * dOSi, 0.9 * (ts / ts[0])**-0.5, "k--", lw=0.8,
             label=r"$t^{-1/2}$ ring-down (fit $%.3f$)" % B["exp_early"])
ax[0].loglog(ts * dOSi, 2.2 * (ts * dOSi)**-1.0, "k:", lw=0.9,
             label=r"$t^{-1}$ beat envelope (fit $%.3f$)" % B["exp_late"])
ax[0].axvline(1, color=C["gray"], lw=0.6)
ax[0].annotate(r"$t^{*}$", xy=(1, 1.005), xycoords=("data", "axes fraction"),
               ha="center", va="bottom", fontsize=FS+1, color=C["gray"])
ax[0].set_xlabel(r"$t\,\Delta\Omega$"); ax[0].set_ylabel(r"$|u(0,t)|$ (norm.)")
fit_legend(ax[0], "lower left", log=True)
plabel(ax[0], "(a)")

rs, uf, ua, _ = field_pair(vSi, cSi, dOSi, 80.0, 90.0)
e1 = cc.rel_L2(rs, uf, ua); mx = np.abs(uf).max()
ax[1].plot(rs, np.abs(uf) / mx, color=C["red"], lw=1.5, label="full 2D $k$-integral")
ax[1].plot(rs, np.abs(ua) / mx, "k--", lw=1.0, label="8-wave census asymptotics")
ax[1].set_xlabel(r"$y/h$ (transverse cut)"); ax[1].set_ylabel(r"$|u(y,t)|$ (norm.)")
ax[1].set_ylim(0, 1.0); headroom(ax[1], 0.34)
fit_legend(ax[1], "upper left", fontsize=FS)
plabel(ax[1], "(b)")
save(fig, str(FIGURES / "fig_t2_1.pdf"))
print(f"[fig_t2_1] L2={e1:.4f}   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_2
# 三面板: 缩放图从"插图"升格为独立面板 —— 谱的前向峰/背向峰/基线把主轴四角都占住了,
# 插图与图例无论怎么放都会互相压。独立面板后各元素互不争位, 也不再需要图例
# (曲线含义由纵轴标签给出, 三角含义由图注给出)。
fig, ax = newfig(3, width=TW, height=2.45)
th2 = np.linspace(0, 2 * np.pi, 4000)
f2 = (OmSi + 0.5 * dOSi) - vSi.Om0(th2)
for sgn in (+1, -1):
    dk = sgn * np.sqrt(2 * np.maximum(f2, 0) / vSi.wpp(th2))
    kk = np.where(f2 > 0, vSi.k0(th2) + dk, np.nan)
    ax[0].plot(kk * np.cos(th2), kk * np.sin(th2), color=C["blue"], lw=1.4)
for c in cSi:
    if c["kind"] == "minimum":
        ax[0].plot([0, 1.18 * c["k0"] * np.cos(c["theta"])],
                   [0, 1.18 * c["k0"] * np.sin(c["theta"])],
                   color=C["gray"], lw=0.6, ls="--", zorder=0)
ax[0].plot(0, 0, "k+", ms=7)
KL = 1.22
ax[0].set_xlim(-KL, KL); ax[0].set_ylim(-KL, KL)
ax[0].set_box_aspect(1)          # 范围对称 + 方形盒子 => 数据比例已等比
ax[0].set_xticks([-1, 0, 1]); ax[0].set_yticks([-1, 0, 1])
ax[0].set_xlabel(r"$k_x h$"); ax[0].set_ylabel(r"$k_y h$")
plabel(ax[0], "(a)")

# 取窗 [-90, 270]: 前向 0° 与背向 180° 落在 1/4 与 3/4 处, 边缘落在无信号的 ±90°
LO2, HI2 = -90.0, 270.0
odW, FsW = wrap_to(odS, FsS / FsS.max(), LO2, HI2)
ax[1].plot(odW, FsW, color=C["green"], lw=1.3)
ax[1].set_xlim(LO2, HI2); ax[1].set_xticks([0, 90, 180])
ax[1].set_ylim(0, 1.0)
mark_caustics(ax[1], fold_to(caS, LO2, HI2))
headroom(ax[1], 0.06)
ax[1].set_xlabel("observation angle (deg)")
ax[1].set_ylabel(r"$|G|^2$ (norm.)")
ax[1].set_box_aspect(1)
plabel(ax[1], "(b)")

# 两个折叠仅隔 2.4°, 主图无法分辨 -> 以背向方向为中心放大
bS, fS = odW - 180.0, FsW
m = np.abs(bS) <= 6
ax[2].plot(bS[m], fS[m], color=C["green"], lw=1.3)
for c in fold_to(caS, LO2, HI2):
    ax[2].axvline(c - 180.0, color=C["red"], ls=(0, (2, 1.6)), lw=1.1)
ax[2].set_xlim(-6, 6); ax[2].set_xticks([-5, 0, 5])
ax[2].set_ylim(0, 1.12 * float(np.nanmax(fS[m])))
ax[2].set_xlabel("offset from backward (deg)")
ax[2].set_ylabel(r"$|G|^2$ (norm.)")
ax[2].set_box_aspect(1)
plabel(ax[2], "(c)")
save(fig, str(FIGURES / "fig_t2_2.pdf"))
print(f"[fig_t2_2] 半开角={np.rad2deg(thbS):.1f}°, 偏斜={skS:.1f}°, 焦散={caS}")

# ===================================================== fig_t2_3
Wg = np.linspace(OmSi - 8 * dOSi, OmSi + 40 * dOSi, 9000)
rho3 = cc.dos(Wg, vSi, nth=20001)
win3 = np.exp(-((Wg - OmSi - 8 * dOSi) / (20 * dOSi))**2)
t3 = np.linspace(0, 30 / dOSi, 3000)
sig = np.array([np.trapezoid(rho3 * win3 * np.exp(-1j * Wg * t), Wg) for t in t3])
sn = np.abs(sig).max(); sr = np.real(sig) / sn; se = np.abs(sig) / sn
fig, ax = newfig(2, width=TW, height=3.1)
ax[0].plot(t3 * dOSi, sr, color=C["blue"], lw=0.7)
ax[0].plot(t3 * dOSi, se, color=C["red"], lw=1.2, label="beat envelope")
ax[0].plot(t3 * dOSi, -se, color=C["red"], lw=1.2)
ax[0].set_xlim(0, 30); ax[0].set_ylim(-1.05, 1.05); headroom(ax[0], 0.30)
ax[0].set_xlabel(r"$t\,\Delta\Omega$"); ax[0].set_ylabel(r"$u(0,t)$ (norm.)")
fit_legend(ax[0], "upper right", fontsize=FS)
plabel(ax[0], "(a)")
ax[1].plot(t3 * dOSi, sr, color=C["blue"], lw=0.8)
# 拍频周期不再在图上标注(说明移入图注), 面板只呈现波形本身
ax[1].set_xlim(0, 6); ax[1].set_ylim(-1.05, 1.05)
ax[1].set_xlabel(r"$t\,\Delta\Omega$"); ax[1].set_ylabel(r"$u(0,t)$ (norm.)")
plabel(ax[1], "(b)")
save(fig, str(FIGURES / "fig_t2_3.pdf"))
print(f"[fig_t2_3] 时域波形   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_4
fracs = [0.2, 0.5, 0.8, 1.05]
fig, axs = newfig(4, width=TW, height=1.75)
th4 = np.linspace(0, 2 * np.pi, 2880)
KL4 = 1.05 * float(np.max(vSi.k0(th4)
                          + np.sqrt(2 * np.maximum(
                              (OmSi + max(fracs) * dOSi) - vSi.Om0(th4), 0)
                              / vSi.wpp(th4))))
for axp, fr in zip(axs, fracs):
    f = (OmSi + fr * dOSi) - vSi.Om0(th4)
    for sgn in (+1, -1):
        dk = sgn * np.sqrt(2 * np.maximum(f, 0) / vSi.wpp(th4))
        kk = np.where(f > 0, vSi.k0(th4) + dk, np.nan)
        axp.plot(kk * np.cos(th4), kk * np.sin(th4), color=C["blue"], lw=1.0)
    axp.plot(0, 0, "k+", ms=6)
    axp.set_xlim(-KL4, KL4); axp.set_ylim(-KL4, KL4)          # 四子图共用坐标范围
    axp.set_aspect("equal"); axp.set_box_aspect(1)
    axp.set_xticks([]); axp.set_yticks([])
    axp.set_title(fr"$+{fr}\,\Delta\Omega$", fontsize=FS, pad=3)
save(fig, str(FIGURES / "fig_t2_4.pdf"))
print(f"[fig_t2_4] IFC 演化   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_5
fig, ax = newfig(2, width=TW, height=3.1)
for j, b in enumerate(brS):
    lab = "outer branch (forward)" if j == 0 else "inner branch (backward)"
    ax[0].plot(np.rad2deg(b["theta"]), np.rad2deg(np.unwrap(b["psi"])),
               color=(C["blue"] if j == 0 else C["orange"]), lw=1.4, label=lab)
ax[0].plot(np.rad2deg(brS[0]["theta"]), np.rad2deg(brS[0]["theta"]), "k--", lw=0.7,
           label=r"$\psi=\theta$ (isotropic)")
ax[0].set_xlabel(r"wavenumber direction $\theta$ (deg)")
ax[0].set_ylabel(r"group direction $\psi$ (deg)")
headroom(ax[0], 0.50)
fit_legend(ax[0], "upper left", fontsize=FS)
plabel(ax[0], "(a)")
for j, b in enumerate(brS):
    sk = np.rad2deg(np.angle(np.exp(1j * (b["psi"] - b["theta"]))))
    ax[1].plot(np.rad2deg(b["theta"]), sk,
               color=(C["blue"] if j == 0 else C["orange"]), lw=1.4)
ax[1].axhline(0, color=C["gray"], lw=0.6)
ax[1].set_xlabel(r"$\theta$ (deg)"); ax[1].set_ylabel(r"skew $\psi-\theta$ (deg)")
plabel(ax[1], "(b)")
save(fig, str(FIGURES / "fig_t2_5.pdf"))
print(f"[fig_t2_5] 群方向映射   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_6
# 两个对称类的二维点源波场, 均由各自的普查波重建 —— 八波 vs 四波的直接对照。
# 取同一个 tΔΩ=800, 此时定理 1 相对全积分的误差分别为 0.34% (Si) 与 5.3% (T700)。
def census_snapshot(cen, t, L=26.0, n=321):
    """返回 (场, imshow 的 extent)。linspace 给的是像素**中心**, 而 imshow 的 extent
    指定像素**外缘**, 二者相差半个像素; 不补这半格, 坐标轴会有 dx/2 的系统偏移。"""
    gx = np.linspace(-L, L, n)
    half = 0.5 * (gx[1] - gx[0])
    ext = [-L - half, L + half, -L - half, L + half]
    X, Y = np.meshgrid(gx, gx)
    U = np.zeros_like(X, dtype=complex)
    for c in cen:
        rh = (np.cos(c["theta"]), np.sin(c["theta"]))
        th_ = (-np.sin(c["theta"]), np.cos(c["theta"]))
        rr = X * rh[0] + Y * rh[1]
        rt = X * th_[0] + Y * th_[1]
        quad = (rr**2 / c["wpp"] + rt**2 / c["H_tang"]) / (2 * t)
        U += ((2 * np.pi / t) / np.sqrt(abs(c["detH"]))
              * np.exp(-((rr / (t * c["wpp"])) / Wk)**2)
              * np.exp(1j * (c["morse_phase"] - c["Omega"] * t
                             + c["k0"] * rr + quad)))
    return U, ext


L6 = 26.0
TDO6 = 800.0
fig, ax = newfig(2, width=TW, height=3.0)
for k, (cen, dOm, lab) in enumerate(
        ((cSi, dOSi, "Si (001): 8 census waves"),
         (cT7, dOT7, "T700 UD: 4 census waves"))):
    U, ext6 = census_snapshot(cen, TDO6 / dOm, L6)
    im = ax[k].imshow(np.real(U) / np.abs(U).max(), extent=ext6,
                      origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    for c in cen:
        ax[k].annotate("", xy=(0.9 * L6 * np.cos(c["theta"]),
                               0.9 * L6 * np.sin(c["theta"])), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", lw=0.9,
                                       color=("k" if c["kind"] == "minimum"
                                              else C["green"])))
    ax[k].set_xlabel(r"$x/h$")
    ax[k].set_ylabel(r"$y/h$" if k == 0 else "")
    ax[k].set_xticks([-20, 0, 20]); ax[k].set_yticks([-20, 0, 20])
    if k == 1:
        ax[k].set_yticklabels([])
    ax[k].set_box_aspect(1)
    plabel(ax[k], f"({'ab'[k]})")
ax[1].annotate("fibre", xy=(0.62, 0.53), xycoords="axes fraction", fontsize=FS,
               color="k", ha="left")
cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
cb.set_label(r"$\mathrm{Re}\,u$ (norm.)")
save(fig, str(FIGURES / "fig_t2_6.pdf"))
print(f"[fig_t2_6] 两类波场快照 (tΔΩ={TDO6:.0f})   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_7
scales = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
dl, Tl = [], []
for sc in scales:
    a = vSi.aO.copy(); a[1:] *= sc; a[0] = OmSi + sc * (vSi.aO[0] - OmSi)
    vs = cc.ValleyModel.__new__(cc.ValleyModel)
    vs.h, vs.aO, vs.aK, vs.aW = vSi.h, a, vSi.aK, vSi.aW
    dO_s = sc * dOSi
    Wg7 = np.linspace(OmSi - 15 * dO_s, OmSi + 130 * dO_s, 12000)
    r7 = cc.dos(Wg7, vs, nth=8001)
    w7 = np.exp(-((Wg7 - OmSi - 15 * dO_s) / (50 * dO_s))**2)
    t7 = np.linspace(0.05 / dO_s, 100 / dO_s, 8000)
    e7 = np.array([abs(np.trapezoid(r7 * w7 * np.exp(-1j * Wg7 * t), Wg7)) for t in t7])
    late = t7 > 4 / dO_s
    y = e7[late] * t7[late]; y = y - y.mean()
    fr = np.fft.rfftfreq(len(y), d=t7[1] - t7[0]); sp = np.abs(np.fft.rfft(y))
    ip = 1 + int(np.argmax(sp[1:]))
    a_, b_, c_ = sp[ip - 1], sp[ip], sp[ip + 1]
    f_pk = fr[ip] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_ + 1e-300) * (fr[1] - fr[0])
    dl.append(dO_s); Tl.append(1 / f_pk)
dl, Tl = np.array(dl), np.array(Tl)
slope = np.polyfit(np.log(dl), np.log(Tl), 1)[0]
fig, ax = newfig(1, width=TWS, height=3.0)
ax.loglog(dl, Tl, "o", color=C["blue"], ms=6,
          label=fr"measured (slope ${slope:.3f}$)")
ax.loglog(dl, 2 * np.pi / dl, "k--", lw=0.9, label=r"$2\pi/\Delta\Omega$")
ax.set_xlabel(r"$\Delta\Omega$"); ax.set_ylabel(r"$T_{\mathrm{beat}}$")
headroom(ax, 0.30, log=True)
fit_legend(ax, "upper right", log=True, fontsize=FS)
save(fig, str(FIGURES / "fig_t2_7.pdf"))
print(f"[fig_t2_7] 拍频标度 slope={slope:.3f}   t={time.time()-T0:.0f}s")

# ===================================================== fig_t2_8
# 三面板并排时 10pt 图例塞不进 1.8in 宽的面板 —— 改为 2x2, (c) 跨两列取全宽。
fig = plt.figure(figsize=(TW, 4.35), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92])
axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, :])

for vm, cen, col, lab, dO, Om0 in ((vSi, cSi, C["blue"], "Si, cubic: 8 waves", dOSi, OmSi),
                                   (vT7, cT7, C["red"], "T700 UD: 4 waves", dOT7, OmT7)):
    th = np.linspace(0, 2 * np.pi, 2000)
    axA.plot(np.rad2deg(th), (vm.Om0(th) - Om0) / dO, color=col, lw=1.4, label=lab)
    for c in cen:
        axA.plot(c["theta_deg"], (c["Omega"] - Om0) / dO,
                 "o" if c["kind"] == "minimum" else "s", ms=4.5,
                 mfc=col, mec="k", mew=0.5)
axA.set_xlim(0, 360); axA.set_xticks([0, 90, 180, 270, 360])
axA.set_ylim(-0.05, 1.05); headroom(axA, 0.42)
axA.set_xlabel(r"$\theta$ (deg)")
axA.set_ylabel(r"$[\Omega_0(\theta)-\Omega_{\min}]/\Delta\Omega$")
fit_legend(axA, "upper left", fontsize=FS)
plabel(axA, "(a)")

rs, uf, ua, _ = field_pair(vT7, cT7, dOT7, 800.0, 45.0)
e7f = cc.rel_L2(rs, uf, ua); m7 = np.abs(uf).max()
axB.plot(rs, np.abs(uf) / m7, color=C["red"], lw=1.5, label="full 2D $k$-integral")
axB.plot(rs, np.abs(ua) / m7, "k--", lw=1.0, label="4-wave census")
axB.set_xlabel(r"$r/h$"); axB.set_ylabel(r"$|u|$ (norm.)")
axB.set_ylim(0, 1.0); headroom(axB, 0.34)
fit_legend(axB, "upper left", fontsize=FS)
plabel(axB, "(b)")

thb7, br7, sk7, ca7, od7, Fs7 = crescent_pack(vT7, cT7, OmT7, dOT7)
od7W, Fs7W = wrap_to(od7, Fs7 / Fs7.max(), -180.0, 180.0)
axC.plot(od7W, Fs7W, color=C["green"], lw=1.3, label=r"far-field $|G|^2$")
axC.set_xlim(-190, 190); axC.set_xticks([-180, -90, 0, 90, 180])
axC.set_ylim(0, 1.0)
mark_caustics(axC, ca7, label="fold caustics")
headroom(axC, 0.24)
axC.set_xlabel("observation angle (deg)"); axC.set_ylabel(r"$|G|^2$ (norm.)")
fit_legend(axC, "upper left", fontsize=FS, ncol=2)
plabel(axC, "(c)")
save(fig, str(FIGURES / "fig_t2_8.pdf"))
print(f"[fig_t2_8] T700: L2={e7f:.4f}, 半开角={np.rad2deg(thb7):.1f}°, "
      f"偏斜={sk7:.1f}°, 焦散={ca7}")

# ===================================================== fig_t2_9
fig, ax = newfig(1, width=TWS, height=3.0)
for tag, col, mk, lab in (("Si_cubic", C["blue"], "o", "Si, cubic (8 waves)"),
                          ("T700_transiso", C["red"], "s", "T700 UD (4 waves)")):
    d = R17[tag]["C_space"]["rel_L2_vs_tdOm"]
    x = np.array([float(k) for k in d]); y = np.array(list(d.values()))
    o = R17[tag]["C_space"]["convergence_order"]
    ax.loglog(x, y, mk + "-", color=col, ms=5, lw=1.3,
              label=fr"{lab}: slope ${o:.3f}$")
xr = np.array([70, 3000])
ax.loglog(xr, 3.0 * xr**-1.0, "k--", lw=0.8, label=r"theoretical $t^{-1}$")
ax.set_xlabel(r"$t\,\Delta\Omega$")
ax.set_ylabel(r"relative $L^2$ error of Theorem 1")
fit_legend(ax, "lower left", log=True, fontsize=FS)
save(fig, str(FIGURES / "fig_t2_9.pdf"))
print(f"[fig_t2_9] 收敛证书   t={time.time()-T0:.0f}s")
print("[figs_census] 全部完成")

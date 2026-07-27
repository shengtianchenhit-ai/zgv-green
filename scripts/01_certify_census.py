# -*- coding: utf-8 -*-
"""run17_census_certification.py — 两个对称类的 census-wave 认证。

C1  立方 Si(001), 面内 4mm       -> 8 波普查 (4 极小 + 4 鞍)
C2  T700/环氧单向板, 面内 mm     -> 4 波普查 (2 极小 + 2 鞍), ΔΩ 大 16 倍

每类给出:
  (A) 普查计数 + Morse 数据(拟合模型解析值 vs 求解器 Richardson 直接值)
  (B) 时域: 早期 t^{-1/2} -> 晚期 t^{-1}, 拍频周期 vs 2π/ΔΩ
  (C) 空间: 全 2D 波数积分 vs 定理 1, 相对 L2 及其随 t 的收敛阶
  (D) 月牙 IFC: 半开角、极端功率流偏斜、折叠焦散 vs 远场角谱
"""
import json, time, numpy as np
from zgvcensus.paths import DATA_IN, DATA_OUT, FIGURES
from zgvcensus import census as cc

T0 = time.time()
OUT = {}
Wk = 0.08

# ================================================================ 材料
res = json.load(open(DATA_IN / "si_zgv_seed.json"))
d13 = json.load(open(DATA_IN / "t700_zgv_seed.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]

CLASSES = [
    dict(tag="Si_cubic", label="Si (001), cubic",
         C=cc.cubic_tensor_v(165.7 / 79.6, 63.9 / 79.6, 1.0),
         degs=np.arange(0, 45.01, 2.5),
         seed=(res["Si_100"]["Omega0"], res["Si_100"]["xi0"]),
         harmonics=[0, 4, 8, 12], cut_deg=90.0, tdo=(80, 270, 800, 2400)),
    dict(tag="T700_transiso", label="T700/epoxy unidirectional, transversely isotropic",
         C=cc.transiso_tensor(P["C11"] / c55, P["C12"] / c55, P["C22"] / c55,
                              P["C23"] / c55, 1.0),
         degs=np.arange(0, 90.01, 1.25),
         seed=tuple(d13["landscape"]["0"]),
         harmonics=list(range(0, 33, 2)),
         cut_deg=45.0, tdo=(80, 270, 800, 2400)),
]

for spec in CLASSES:
    tag = spec["tag"]
    print(f"\n{'='*72}\n{spec['label']}\n{'='*72}")
    Om, xi, wpp = cc.valley_sweep(spec["C"], spec["degs"], spec["seed"])
    vm = cc.ValleyModel(spec["degs"], Om, xi, wpp, spec["harmonics"])
    Om_min, Om_max = float(Om.min()), float(Om.max())
    dOm = Om_max - Om_min
    print(f"[谷] Ω∈[{Om_min:.5f},{Om_max:.5f}]  ΔΩ={dOm:.5f}  "
          f"k0∈[{xi.min():.3f},{xi.max():.3f}]  拟合残差 Ω={vm.residual['Om0']:.1e}")

    # ---------------- (A) 普查 ----------------
    cen = vm.census()
    n_min = sum(c["kind"] == "minimum" for c in cen)
    n_sad = sum(c["kind"] == "saddle" for c in cen)
    print(f"[A] 普查 = {len(cen)} 波 ({n_min} 极小 + {n_sad} 鞍)")
    checks = []
    for c in cen:
        if c["theta_deg"] < 91:      # 只在基本区间做直接核验
            d2, d1 = cc.d2_richardson(spec["C"], c["theta_deg"],
                                      (c["Omega"], c["k0"]))
            checks.append(dict(theta_deg=c["theta_deg"], kind=c["kind"],
                               Om0pp_model=c["Om0pp"], Om0pp_direct=float(d2),
                               rel_diff=float(abs(d2 - c["Om0pp"]) / abs(d2)),
                               dOm0_dtheta_direct=float(d1)))
            print(f"    θ={c['theta_deg']:6.1f}° {c['kind']:8s} k0={c['k0']:.5f} "
                  f"ω″={c['wpp']:.4f}  Ω0″ model={c['Om0pp']:+.5f} / "
                  f"direct={d2:+.5f} (Δ={checks[-1]['rel_diff']:.1%})  "
                  f"|dΩ0/dθ|={abs(d1):.1e}")
    # 振幅按定理 1 的前因子 A_j/√|det H_j| 定义 —— 不含极坐标雅可比 k_j
    amp = {k: [1.0 / np.sqrt(abs(c["detH"])) for c in cen if c["kind"] == k]
           for k in ("minimum", "saddle")}
    ratio = float(np.mean(amp["minimum"]) / np.mean(amp["saddle"]))
    print(f"[A] 极小/鞍 振幅比 = {ratio:.2f}")

    # ---------------- (B) 时域 ----------------
    ts, env = cc.ringdown(vm, Om_min, dOm)
    p_e, p_l, beat = cc.fit_ringdown(ts, env, dOm)
    beat_pred = 2 * np.pi / dOm
    print(f"[B] 早期指数={p_e:+.3f}(理论 −0.5)  晚期包络={p_l:+.3f}(理论 −1.0)  "
          f"拍频={beat:.2f} vs 2π/ΔΩ={beat_pred:.2f} (比值 {beat/beat_pred:.4f})")

    # ---------------- (C) 空间 ----------------
    cut = np.deg2rad(spec["cut_deg"])
    rs = np.linspace(0, 30, 121)
    errs = {}
    for tdo in spec["tdo"]:
        t = tdo / dOm
        uf = cc.reference_field(rs, t, cut, vm, Wk)
        ua = cc.census_field(rs, t, cut, cen, Wk)
        errs[tdo] = cc.rel_L2(rs, uf, ua)
    order = float(np.polyfit(np.log(list(errs)), np.log(list(errs.values())), 1)[0])
    print(f"[C] 相对 L2 (切线 {spec['cut_deg']:.0f}°): "
          + ", ".join(f"tΔΩ={k}:{v:.4f}" for k, v in errs.items())
          + f"   收敛阶 = {order:+.3f} (理论 −1)")

    # ---------------- (D) 月牙与焦散 ----------------
    cmin = min(cen, key=lambda c: c["Omega"])
    th_c = cmin["theta"]
    th_next = min((c["theta"] for c in cen if c["theta"] > th_c + 1e-6),
                  default=th_c + np.pi / 2)
    Om_mid = Om_min + 0.5 * dOm
    thb, br = cc.crescent(vm, Om_mid, th_c, th_next)
    skew, caus = cc.skew_and_caustics(br)
    R = 600.0
    kx = np.concatenate([b["kx"] for b in br]); ky = np.concatenate([b["ky"] for b in br])
    obs = np.deg2rad(np.linspace(-180, 180, 2881))
    F = np.array([abs(np.sum(np.exp(1j * R * (kx * np.cos(o) + ky * np.sin(o)))))
                  for o in obs])
    ker = np.exp(-np.linspace(-3, 3, 25)**2); ker /= ker.sum()
    Fs = np.convolve(F**2, ker, mode="same"); od = np.rad2deg(obs)
    loc = [i for i in range(1, len(Fs) - 1) if Fs[i] > Fs[i-1] and Fs[i] > Fs[i+1]]
    mis = (min(min(abs(od[i] - c) for i in loc) for c in caus) if caus else None)
    print(f"[D] 月牙半开角={np.rad2deg(thb):.1f}°  极端偏斜={skew:.1f}°  "
          f"折叠焦散={caus}  远场峰失配={'—' if mis is None else f'{mis:.2f}°'}")

    OUT[tag] = dict(
        label=spec["label"], harmonics=spec["harmonics"],
        fit_residual=vm.residual,
        valley=dict(Omega_min=Om_min, Omega_max=Om_max, dOmega=dOm,
                    k0_min=float(xi.min()), k0_max=float(xi.max())),
        A_census=dict(n_waves=len(cen), n_minima=n_min, n_saddles=n_sad,
                      amp_ratio_min_over_saddle=ratio,
                      points=[{k: v for k, v in c.items() if k != "theta"} for c in cen],
                      morse_direct_checks=checks),
        B_time=dict(exp_early=p_e, exp_late=p_l, beat=beat,
                    beat_pred=float(beat_pred), beat_ratio=float(beat / beat_pred),
                    t_star_pred=float(1 / dOm)),
        C_space=dict(cut_deg=spec["cut_deg"], Wk=Wk, rel_L2_vs_tdOm=errs,
                     convergence_order=order),
        D_caustics=dict(Omega_mid=float(Om_mid),
                        crescent_half_deg=float(np.rad2deg(thb)),
                        max_skew_deg=skew, caustic_angles=caus,
                        farfield_mismatch_deg=mis),
    )
    np.savez(DATA_OUT / f"valley_{tag}.npz", degs=spec["degs"], Om=Om, xi=xi, wpp=wpp,
             aO=vm.aO, aK=vm.aK, aW=vm.aW, harm=np.array(spec["harmonics"]))

# ================================================================ 判据
def ok(d):
    return (abs(d["B_time"]["exp_early"] + 0.5) < 0.10
            and abs(d["B_time"]["exp_late"] + 1.0) < 0.15
            and abs(d["B_time"]["beat_ratio"] - 1) < 0.05
            and d["C_space"]["convergence_order"] < -0.7
            and max(c["rel_diff"] for c in d["A_census"]["morse_direct_checks"]) < 0.05)


OUT["PASS"] = {t: bool(ok(OUT[t])) for t in ("Si_cubic", "T700_transiso")}
OUT["PASS_all"] = all(OUT["PASS"].values())
json.dump(OUT, open(DATA_OUT / "results_17.json", "w"), indent=2, ensure_ascii=False)
print(f"\n[PASS] {OUT['PASS']}  总耗时 {time.time()-T0:.0f}s")

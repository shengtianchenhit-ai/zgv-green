# -*- coding: utf-8 -*-
"""探针6: T700 的 (i) 晚期包络指数定义敏感性 (ii) ψ(θ) 驻点计数。"""
import numpy as np, json
import census_core as cc

d13 = json.load(open("out/results_13.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]
d = np.load("out/_valley_T700_transiso.npz")
vm = cc.ValleyModel(d["degs"], d["Om"], d["xi"], d["wpp"], list(d["harm"]))
Om_min, dOm = float(d["Om"].min()), float(d["Om"].max() - d["Om"].min())
cen = vm.census()

ts, env = cc.ringdown(vm, Om_min, dOm)
late = (ts > 8/dOm) & (ts < 50/dOm)
lt, le = ts[late], env[late]
pk = [i for i in range(1, len(lt)-1) if le[i] > le[i-1] and le[i] > le[i+1]]
mn = [i for i in range(1, len(lt)-1) if le[i] < le[i-1] and le[i] < le[i+1]]
print(f"晚期窗内 极大数={len(pk)}  极小数={len(mn)}  点数={len(lt)}")
print(f"  调制深度 (max-min)/max 典型值 = "
      f"{np.mean([(le[i]-le[j])/le[i] for i, j in zip(pk, mn[:len(pk)])]):.3f}")
print(f"  峰拟合指数   = {np.polyfit(np.log(lt[pk]), np.log(le[pk]), 1)[0]:+.3f}")
print(f"  全点拟合指数 = {np.polyfit(np.log(lt), np.log(le), 1)[0]:+.3f}")
for lo, hi in ((8, 50), (10, 60), (5, 40), (15, 55)):
    s = (ts > lo/dOm) & (ts < hi/dOm)
    print(f"  窗口({lo},{hi}) 全点指数 = "
          f"{np.polyfit(np.log(ts[s]), np.log(env[s]), 1)[0]:+.3f}")

print("\n--- 硅对照 ---")
ds = np.load("out/_valley_Si_cubic.npz")
vs = cc.ValleyModel(ds["degs"], ds["Om"], ds["xi"], ds["wpp"], list(ds["harm"]))
Oms, dOs = float(ds["Om"].min()), float(ds["Om"].max()-ds["Om"].min())
tss, envs = cc.ringdown(vs, Oms, dOs)
sl = (tss > 8/dOs) & (tss < 50/dOs)
lts, les = tss[sl], envs[sl]
pks = [i for i in range(1, len(lts)-1) if les[i] > les[i-1] and les[i] > les[i+1]]
print(f"  峰拟合={np.polyfit(np.log(lts[pks]), np.log(les[pks]), 1)[0]:+.3f}  "
      f"全点={np.polyfit(np.log(lts), np.log(les), 1)[0]:+.3f}  峰数={len(pks)}")

print("\n--- ψ(θ) 驻点 (T700) ---")
cmin = min(cen, key=lambda c: c["Omega"])
th_next = min((c["theta"] for c in cen if c["theta"] > cmin["theta"]+1e-6))
thb, br = cc.crescent(vm, Om_min + 0.5*dOm, cmin["theta"], th_next)
for j, b in enumerate(br):
    pd = np.rad2deg(np.unwrap(b["psi"]))
    dp = np.diff(pd)
    sc = np.where(dp[:-1]*dp[1:] < 0)[0]
    print(f"  支{j} ({'外' if j == 0 else '内'}): ψ 范围 [{pd.min():.1f},{pd.max():.1f}]°, "
          f"驻点数={len(sc)}, 位置 ψ={np.round(pd[sc+1], 1)}")

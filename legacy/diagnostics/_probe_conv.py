# -*- coding: utf-8 -*-
"""探针7: (a) 时域包络对 Ω/θ 网格的收敛; (b) 焦散集对拟合谐波数的稳定性。"""
import numpy as np, json
import census_core as cc

d = np.load("out/_valley_T700_transiso.npz")
degs, Om, xi, wpp = d["degs"], d["Om"], d["xi"], d["wpp"]
Om_min, dOm = float(Om.min()), float(Om.max()-Om.min())


def ringdown_exp(vm, nW, nth):
    Wg = np.linspace(Om_min-15*dOm, Om_min+130*dOm, nW)
    rho = cc.dos(Wg, vm, nth=nth)
    win = np.exp(-((Wg-Om_min-15*dOm)/(50*dOm))**2)
    ts = np.logspace(np.log10(0.02/dOm), np.log10(60/dOm), 400)
    env = np.array([abs(np.trapezoid(rho*win*np.exp(-1j*Wg*t), Wg)) for t in ts])
    e = (ts > 0.08/dOm) & (ts < 0.28/dOm)
    l = (ts > 8/dOm) & (ts < 50/dOm)
    lt, le = ts[l], env[l]
    pk = [i for i in range(1, len(lt)-1) if le[i] > le[i-1] and le[i] > le[i+1]]
    return (np.polyfit(np.log(ts[e]), np.log(env[e]), 1)[0],
            np.polyfit(np.log(lt[pk]), np.log(le[pk]), 1)[0])


vm = cc.ValleyModel(degs, Om, xi, wpp, list(d["harm"]))
print("(a) 时域指数收敛 (T700):")
for nW, nth in ((16000, 8001), (48000, 8001), (16000, 40001),
                (48000, 40001), (120000, 80001)):
    pe, pl = ringdown_exp(vm, nW, nth)
    print(f"   nW={nW:6d} nθ={nth:6d}   早期={pe:+.3f}  晚期={pl:+.3f}")

print("\n(b) 焦散集对谐波数的稳定性 (T700, Ω_mid):")
for H in (12, 16, 20, 24, 32):
    v = cc.ValleyModel(degs, Om, xi, wpp, list(range(0, H+1, 2)))
    cen = v.census()
    cm = min(cen, key=lambda c: c["Omega"])
    nxt = min((c["theta"] for c in cen if c["theta"] > cm["theta"]+1e-6))
    thb, br = cc.crescent(v, Om_min+0.5*dOm, cm["theta"], nxt)
    sk, ca = cc.skew_and_caustics(br)
    print(f"   H_max={H:2d} (残差Ω={v.residual['Om0']:.1e})  普查={len(cen)}  "
          f"半开角={np.rad2deg(thb):.1f}°  偏斜={sk:.1f}°  焦散={ca}")

print("\n(c) 硅对照 — 焦散稳定性:")
ds = np.load("out/_valley_Si_cubic.npz")
for H in ([0, 4, 8], [0, 4, 8, 12], [0, 4, 8, 12, 16]):
    v = cc.ValleyModel(ds["degs"], ds["Om"], ds["xi"], ds["wpp"], H)
    cen = v.census()
    cm = min(cen, key=lambda c: c["Omega"])
    nxt = min((c["theta"] for c in cen if c["theta"] > cm["theta"]+1e-6))
    dO = float(ds["Om"].max()-ds["Om"].min())
    thb, br = cc.crescent(v, float(ds["Om"].min())+0.5*dO, cm["theta"], nxt)
    sk, ca = cc.skew_and_caustics(br)
    print(f"   harm={H}  普查={len(cen)}  半开角={np.rad2deg(thb):.1f}°  "
          f"偏斜={sk:.1f}°  焦散={ca}")

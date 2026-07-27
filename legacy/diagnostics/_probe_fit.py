# -*- coding: utf-8 -*-
"""探针: T700 谷函数细扫 + 余弦级数拟合收敛性(决定 census 所需的 Ω0''、ω″ 精度)。"""
import numpy as np, json, time
from p5_core import rotate_z, assemble_general, zgv_newton_m, branch_Om_at
from _probe_t700 import transiso_tensor

T0 = time.time()
d13 = json.load(open("out/results_13.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]
Ct = transiso_tensor(P["C11"]/c55, P["C12"]/c55, P["C22"]/c55, P["C23"]/c55, 1.0)

degs = np.arange(0, 90.01, 2.5)
Om_l, xi_l, wpp_l = [], [], []
Om_ws, xi_ws, u_ws = d13["landscape"]["0"][0], d13["landscape"]["0"][1], None
for t in degs:
    m = assemble_general(rotate_z(Ct, np.deg2rad(t)), 36)
    r = (zgv_newton_m(m, Om_ws, xi_ws) if u_ws is None
         else zgv_newton_m(m, Om_ws, xi_ws, u=u_ws))
    Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
    dq = 0.02
    wpp = (branch_Om_at(m, xi_ws+dq, Om_ws) + branch_Om_at(m, xi_ws-dq, Om_ws)
           - 2*Om_ws)/dq**2
    Om_l.append(Om_ws); xi_l.append(xi_ws); wpp_l.append(wpp)
Om_l, xi_l, wpp_l = np.array(Om_l), np.array(xi_l), np.array(wpp_l)
print(f"扫描完成 {time.time()-T0:.0f}s")
print("Om range", Om_l.min(), Om_l.max(), " dOm =", Om_l.max()-Om_l.min())
print("xi range", xi_l.min(), xi_l.max())
print("wpp range", wpp_l.min(), wpp_l.max())

thr = np.deg2rad(degs)
for M in (3, 5, 7, 9, 11):
    B = np.column_stack([np.cos(2*m*thr) for m in range(M)])
    for nm, y in (("Om", Om_l), ("k0", xi_l), ("wpp", wpp_l)):
        a = np.linalg.lstsq(B, y, rcond=None)[0]
        r = B @ a - y
        print(f"M={M:2d} {nm:4s} maxres={np.abs(r).max():.3e} rel={np.abs(r).max()/np.ptp(y):.2e}")
    print()
np.savez("out/_t700_sweep.npz", degs=degs, Om=Om_l, xi=xi_l, wpp=wpp_l)

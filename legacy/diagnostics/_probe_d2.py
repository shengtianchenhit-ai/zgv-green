# -*- coding: utf-8 -*-
"""探针: 在 T700 的两个临界方向(0°=鞍, 90°=极小)直接求 Ω0''(θ) 与 ω″, 做步长收敛检验。"""
import numpy as np, json
from p5_core import rotate_z, assemble_general, zgv_newton_m, branch_Om_at
from _probe_t700 import transiso_tensor

d13 = json.load(open("out/results_13.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]
Ct = transiso_tensor(P["C11"]/c55, P["C12"]/c55, P["C22"]/c55, P["C23"]/c55, 1.0)
L = {int(k): v for k, v in d13["landscape"].items()}

def zgv_at(deg, seed):
    m = assemble_general(rotate_z(Ct, np.deg2rad(deg)), 36)
    r = zgv_newton_m(m, seed[0], seed[1])
    return r["Omega"].real, r["xi"].real, m

def wpp_at(m, Om, xi, dq=0.02):
    return (branch_Om_at(m, xi+dq, Om) + branch_Om_at(m, xi-dq, Om) - 2*Om)/dq**2

for th0, seed, lbl in [(0.0, L[0], "saddle (along fibre)"),
                       (90.0, L[90], "minimum (across fibre)")]:
    Om0, k0, m0 = zgv_at(th0, seed)
    w2 = wpp_at(m0, Om0, k0)
    print(f"\n--- theta={th0}  [{lbl}]  Om0={Om0:.8f}  k0={k0:.8f}  w''={w2:.6f}")
    for hdeg in (4.0, 2.0, 1.0, 0.5):
        h = np.deg2rad(hdeg)
        Op, _, _ = zgv_at(th0+hdeg, seed)
        Om_, _, _ = zgv_at(th0-hdeg, seed)
        d1 = (Op - Om_)/(2*h); d2 = (Op + Om_ - 2*Om0)/h**2
        print(f"   h={hdeg:4.1f}deg  Om0'={d1:+.3e}   Om0''={d2:+.6f}")

# -*- coding: utf-8 -*-
"""探针: 用 assemble_general 复现 T700 单向板的 ZGV 谷, 校验张量约定。"""
import numpy as np, json
from p5_core import rotate_z, assemble_general, zgv_newton_m, branch_Om_at

VM = {1: (0, 0), 2: (1, 1), 3: (2, 2), 4: (1, 2), 5: (0, 2), 6: (0, 1)}

def voigt_to_tensor(Cv):
    """Cv: 6x6 Voigt 矩阵 -> 3x3x3x3 张量"""
    C = np.zeros((3, 3, 3, 3))
    for I in range(1, 7):
        for J in range(1, 7):
            i, j = VM[I]; k, l = VM[J]
            v = Cv[I-1, J-1]
            for (a, b) in {(i, j), (j, i)}:
                for (c, d) in {(k, l), (l, k)}:
                    C[a, b, c, d] = v
    return C

def transiso_tensor(C11, C12, C22, C23, C55):
    """纤维沿 x1 的横观各向同性: C33=C22, C13=C12, C66=C55, C44=(C22-C23)/2"""
    Cv = np.zeros((6, 6))
    Cv[0, 0] = C11; Cv[1, 1] = Cv[2, 2] = C22
    Cv[0, 1] = Cv[1, 0] = Cv[0, 2] = Cv[2, 0] = C12
    Cv[1, 2] = Cv[2, 1] = C23
    Cv[3, 3] = (C22 - C23)/2.0
    Cv[4, 4] = Cv[5, 5] = C55
    return voigt_to_tensor(Cv)

d13 = json.load(open("out/results_13.json"))
P = d13["T700_Cij_GPa"]; c55 = P["C55"]
Ct = transiso_tensor(P["C11"]/c55, P["C12"]/c55, P["C22"]/c55, P["C23"]/c55, 1.0)
print("normalized: c11=%.4f c22=%.4f c12=%.4f c23=%.4f c44=%.4f"
      % (P["C11"]/c55, P["C22"]/c55, P["C12"]/c55, P["C23"]/c55,
         (P["C22"]-P["C23"])/2/c55))

L = {int(k): v for k, v in d13["landscape"].items()}
print("\n deg   ref_Om    got_Om     ref_xi    got_xi")
Om_ws, xi_ws, u_ws = L[0][0], L[0][1], None
for t in [0, 15, 30, 45, 60, 75, 90]:
    m = assemble_general(rotate_z(Ct, np.deg2rad(t)), 36)
    r = (zgv_newton_m(m, Om_ws, xi_ws) if u_ws is None
         else zgv_newton_m(m, Om_ws, xi_ws, u=u_ws))
    Om_ws, xi_ws, u_ws = r["Omega"].real, r["xi"].real, r["u0"]
    print(f"{t:4d}  {L[t][0]:.6f}  {Om_ws:.6f}   {L[t][1]:.6f}  {xi_ws:.6f}")

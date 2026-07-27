#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""reproduce_all.py — 依次运行三个脚本, 重建论文中的每一个数字、表格与图件。

    python reproduce_all.py

约 6 分钟(单核)。产物写入 data/output/ 与 figures/。
"""
import subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01_certify_census.py",  "census certification for both symmetry classes"),
    ("02_make_figures.py",    "the nine figures of the main text"),
    ("03_supplement_data.py", "supplementary data and Fig. S1"),
]

env_root = str(ROOT)
t0 = time.time()
for name, what in STEPS:
    print(f"\n=== {name} — {what} " + "=" * 20)
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name)],
                       cwd=ROOT, env={**__import__("os").environ,
                                      "PYTHONPATH": env_root})
    if r.returncode:
        sys.exit(f"FAILED: {name}")
    print(f"--- {name} done in {time.time()-t:.0f}s")
print(f"\nAll steps completed in {time.time()-t0:.0f}s.")
print("Outputs: data/output/  figures/")

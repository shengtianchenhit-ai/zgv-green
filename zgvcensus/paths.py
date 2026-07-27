# -*- coding: utf-8 -*-
"""集中定义数据与图件路径, 使脚本可从任意工作目录运行。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_IN = ROOT / "data" / "input"
DATA_OUT = ROOT / "data" / "output"
FIGURES = ROOT / "figures"
for _d in (DATA_OUT, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

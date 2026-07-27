# -*- coding: utf-8 -*-
"""pubstyle.py — 全系列统一出版级绘图样式(JASA/PRB 兼容)。
所有图: 矢量 PDF, Type-42 字体嵌入, 单栏 3.4in / 双栏 7.0in, 无标题(题注在 tex)。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 出版级 rc —— Times New Roman 风格(Liberation Serif 度量兼容 + STIX 数学字体)
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Tinos", "Nimbus Roman",
                   "FreeSerif", "DejaVu Serif"],
    "mathtext.fontset": "stix",          # STIX = Times 风格数学字体
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.formatter.use_mathtext": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.dpi": 150,
})

# 统一配色(色盲友好, Wong 调色板变体)
C = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "sky":    "#56B4E9",
    "yellow": "#F0E442",
    "black":  "#000000",
    "gray":   "#7F7F7F",
}
COL = list(C.values())

# 单/双栏宽度(英寸)
COL1 = 3.4
COL2 = 7.0

def newfig(ncols=1, nrows=1, width=None, height=None, **kw):
    w = width if width else (COL1 if ncols == 1 else COL2)
    h = height if height else 2.9*nrows
    # constrained_layout 自动避免标签/刻度/图例互相遮挡
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h),
                           constrained_layout=True, **kw)
    return fig, ax

def panel_label(ax, s, **kw):
    # 放在轴框内左上角, 半透明白底, 绝不与外部轴标签重叠
    ax.text(0.03, 0.95, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            **kw)

def save(fig, path):
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    return path

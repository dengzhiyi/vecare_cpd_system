# -*- coding: utf-8 -*-
"""
1209_dual 结果可视化脚本（可复现）

用法：
    python analysis/plot_1209.py

读取 data/1209_dual_results.json，生成 data/figs/ 下的 5 张 PNG：
  1_场景汇总.png            各场景检出率/误报率
  2_静止呼吸逐位置.png      S3 各位置检出率
  3_glevel分布.png          空车 vs 有人 g_level 分布
  4_双特征散点.png          g_level × g_dispersion 可分性
  5_逐文件运动帧.png        逐文件运动证据帧
"""
import json
import sys
import re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import statistics as st

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = ROOT / "data" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

C_GREEN = "#2e7d32"
C_BLUE = "#1565c0"
C_RED = "#c62828"
C_AMBER = "#e65100"


def load():
    d = json.load(open(ROOT / "data" / "1209_dual_results.json", encoding="utf-8"))
    return d["results"]


def fig1_summary(results):
    """场景汇总"""
    order = ["S1_empty", "S2_empty_noise", "S3_man_quiet", "S4_man_activate", "S5_man_infant"]
    labels = ["S1空舱", "S2抗干扰", "S3静止呼吸", "S4微动", "S5弱呼吸"]
    det, fa = [], []
    for s in order:
        g = [r for r in results if r["scene"] == s]
        if g and g[0]["is_empty"]:
            det.append(None)
            fa.append(sum(1 for r in g if r["presence"]) / len(g) * 100)
        else:
            det.append(sum(1 for r in g if r["presence"]) / len(g) * 100)
            fa.append(None)

    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    b1 = ax.bar(x - 0.2, [d if d is not None else 0 for d in det], 0.4,
                color=C_BLUE, label="检出率%")
    b2 = ax.bar(x + 0.2, [f if f is not None else 0 for f in fa], 0.4,
                color=C_GREEN, label="误报率%")
    for i, (d, f) in enumerate(zip(det, fa)):
        if d is not None:
            ax.text(i - 0.2, d + 1, f"{d:.0f}", ha="center", fontsize=9)
        if f is not None:
            ax.text(i + 0.2, f + 1, f"{f:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("百分比 %", fontsize=11)
    ax.set_title("1209_dual 五场景检出率/误报率汇总", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 110)
    plt.tight_layout()
    plt.savefig(OUT / "1_场景汇总.png", bbox_inches="tight")
    plt.close()


def fig2_pos(results):
    """S3 静止呼吸逐位置"""
    pos = defaultdict(lambda: [0, 0])
    for r in results:
        if r["scene"] == "S3_man_quiet":
            m = re.search(r"man_(zhujia|fujia|zuohou|youhou|floor)", r["name"])
            p = m.group(1) if m else "unknown"
            pos[p][1] += 1
            if r["presence"]:
                pos[p][0] += 1
    names = ["主驾", "副驾", "左后", "右后", "后排地板"]
    keys = ["zhujia", "fujia", "zuohou", "youhou", "floor"]
    rates = [pos[k][0] / pos[k][1] * 100 if pos[k][1] else 0 for k in keys]
    colors = [C_GREEN if r >= 80 else (C_AMBER if r >= 60 else C_RED) for r in rates]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bars = ax.bar(names, rates, color=colors)
    for b, r, k in zip(bars, rates, keys):
        ax.text(b.get_x() + b.get_width() / 2, r + 2, f"{pos[k][0]}/{pos[k][1]}",
                ha="center", fontsize=10)
    ax.set_ylabel("检出率 %", fontsize=11)
    ax.set_title("S3 静止呼吸：各位置检出率", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 110)
    plt.tight_layout()
    plt.savefig(OUT / "2_静止呼吸逐位置.png", bbox_inches="tight")
    plt.close()


def fig3_glevel(results):
    """空车 vs 有人 g_level 分布"""
    empty = [r["g_level_median"] for r in results if r["is_empty"]]
    people = [r["g_level_median"] for r in results if not r["is_empty"]]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    ax.hist(empty, bins=15, alpha=0.6, color=C_GREEN, label=f"空车(n={len(empty)})")
    ax.hist(people, bins=15, alpha=0.6, color=C_BLUE, label=f"有人(n={len(people)})")
    ax.set_xlabel("g_level 中位数", fontsize=11)
    ax.set_ylabel("文件数", fontsize=11)
    ax.set_title("空车 vs 有人 g_level 分布", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "3_glevel分布.png", bbox_inches="tight")
    plt.close()


def fig4_scatter(results):
    """双特征散点"""
    empty = [r for r in results if r["is_empty"]]
    people = [r for r in results if not r["is_empty"]]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ex = [r["g_level_median"] for r in empty]
    ey = [r["g_dispersion_median"] for r in empty]
    px = [r["g_level_median"] for r in people]
    py = [r["g_dispersion_median"] for r in people]
    ax.scatter(ex, ey, c=C_GREEN, label="空车", s=30, alpha=0.7)
    ax.scatter(px, py, c=C_BLUE, label="有人", s=30, alpha=0.7)
    # 标记误报/漏检
    for r in empty:
        if r["presence"]:
            ax.scatter([r["g_level_median"]], [r["g_dispersion_median"]],
                       c=C_RED, s=80, marker="x", label="空车误报")
    for r in people:
        if not r["presence"]:
            ax.scatter([r["g_level_median"]], [r["g_dispersion_median"]],
                       facecolors="none", edgecolors=C_AMBER, s=80, marker="o",
                       linewidths=1.5, label="有人漏检")
    # 去重图例
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), fontsize=10)
    ax.set_xlabel("g_level 中位数", fontsize=11)
    ax.set_ylabel("g_dispersion 中位数（越低越像局部散射体）", fontsize=11)
    ax.set_title("双特征可分性：g_level × g_dispersion", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "4_双特征散点.png", bbox_inches="tight")
    plt.close()


def fig5_motion(results):
    """逐文件运动帧"""
    items = sorted(results, key=lambda r: -r["motion_evidence_frames"])
    names = [r["name"] for r in items]
    motion = [r["motion_evidence_frames"] for r in items]
    colors = [C_GREEN if r["is_empty"] and not r["presence"] else
              (C_RED if r["is_empty"] else (C_BLUE if r["presence"] else C_AMBER))
              for r in items]
    fig, ax = plt.subplots(figsize=(14, 12), dpi=150)
    ax.barh(range(len(names)), motion, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("运动证据帧", fontsize=11)
    ax.set_title("逐文件运动证据帧（绿=空车正确 红=空车误报 蓝=有人检出 橙=有人漏检）",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "5_逐文件运动帧.png", bbox_inches="tight")
    plt.close()


def main():
    results = load()
    fig1_summary(results)
    fig2_pos(results)
    fig3_glevel(results)
    fig4_scatter(results)
    fig5_motion(results)
    print("5 张图片已生成到", OUT)


if __name__ == "__main__":
    main()

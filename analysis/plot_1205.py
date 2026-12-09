# -*- coding: utf-8 -*-
"""
1205/probe18k_30gain 批次可视化脚本（可复现）

用法：
    python analysis/plot_1205.py

读取 data/1205_acceptance.json（根目录）与 data/1205_dizao_acceptance.json（dizao），
生成 data/figs_1205/ 下的 4 张 PNG：
  1_逐文件判定.png      1205 逐文件判定（红=空车误报 蓝=有人检出 橙=有人漏检）
  2_三批阈值对比.png     1205/1209/xiaopeng 三批空车背景与标定阈值对比
  3_空车分布与阈值.png   1205 空车 g_level 分布 + 1205/1209 阈值线
  4_汇总指标.png         1205 汇总指标卡
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = ROOT / "data" / "figs_1205"
OUT.mkdir(parents=True, exist_ok=True)

C_GREEN = "#2e7d32"
C_BLUE = "#1565c0"
C_RED = "#c62828"
C_AMBER = "#e65100"

# 三批对比（1205 空车 g_level 由验证脚本实测得到）
BATCHES = [
    ("1205_30gain", 0.5094, 0.5276, 0.5655, 0.616),
    ("1209_dual", 0.5141, 0.5925, 0.6125, 0.627),
    ("xiaopeng", 0.5512, 0.6596, 0.8079, 0.670),
]


def load_root():
    return json.load(open(ROOT / "data" / "1205_acceptance.json", encoding="utf-8"))["xiaopeng"]


def fig1_per_file(results):
    items = sorted(results, key=lambda r: (r["empty"], -r["motion_evidence_frames"]))
    names = [r["name"] for r in items]
    motion = [r["motion_evidence_frames"] for r in items]
    breath = [r["breath_evidence_frames"] for r in items]
    colors = []
    for r in items:
        if r["empty"] and r["presence"]:
            colors.append(C_RED)
        elif r["empty"]:
            colors.append(C_GREEN)
        elif r["presence"]:
            colors.append(C_BLUE)
        else:
            colors.append(C_AMBER)

    y = np.arange(len(items))
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    ax.barh(y, motion, color=colors, alpha=0.85)
    ax.barh(y, breath, color="#455a64", alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("证据帧数", fontsize=11)
    ax.set_title("1205/probe18k_30gain 逐文件判定结果（红=空车误报 蓝=有人检出 橙=有人漏检）",
                 fontsize=12, fontweight="bold")
    legend = [
        Patch(color=C_RED, label="空车·误报(有人)"),
        Patch(color=C_BLUE, label="有人·检出"),
        Patch(color=C_AMBER, label="有人·漏检"),
        Patch(color="#455a64", alpha=0.5, label="呼吸证据帧"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "1_逐文件判定.png", bbox_inches="tight")
    plt.close()


def fig2_threshold():
    xpos = np.arange(len(BATCHES))
    med = [b[1] for b in BATCHES]
    th = [b[4] for b in BATCHES]
    mx = [b[3] for b in BATCHES]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    bar_w = 0.28
    ax.bar(xpos - bar_w, med, bar_w, color=C_BLUE, label="空车 g_level 中位")
    ax.bar(xpos, th, bar_w, color=C_AMBER, label="标定阈值")
    ax.bar(xpos + bar_w, mx, bar_w, color="#90a4ae", label="空车 g_level max")
    for i in range(len(BATCHES)):
        ax.text(xpos[i], th[i] + 0.008, f"{th[i]:.3f}", ha="center", fontsize=9,
                color=C_AMBER, fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["1205_30gain", "1209_dual", "xiaopeng(1203)"], fontsize=11)
    ax.set_ylabel("g_level", fontsize=11)
    ax.set_title("三批数据：空车背景分布 vs 各自标定阈值", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 0.9)
    ax.annotate("1205 与 1209 阈值仅差 0.011\n(空车中位差 0.005)",
                xy=(0.5, 0.627), xytext=(1.3, 0.78),
                arrowprops=dict(arrowstyle="->", color="#607d8b"),
                fontsize=9, color="#37474f")
    plt.tight_layout()
    plt.savefig(OUT / "2_三批阈值对比.png", bbox_inches="tight")
    plt.close()


def fig3_distribution():
    # 1205 空车 g_level（由 validate_1205.py 实测，这里内联）
    vals = [0.5655, 0.3643, 0.5009, 0.5132, 0.5090, 0.5098, 0.5276, 0.5045]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.hist(vals, bins=8, color=C_GREEN, alpha=0.7, edgecolor="white")
    ax.axvline(0.616, color=C_AMBER, linestyle="--", linewidth=2, label="1205 自己阈值 0.616")
    ax.axvline(0.627, color=C_RED, linestyle="--", linewidth=2, label="1209 阈值 0.627")
    ax.set_xlabel("空车 g_level 中位数", fontsize=11)
    ax.set_ylabel("文件数", fontsize=11)
    ax.set_title("1205 空车 g_level 分布（8段）—— 1209 阈值能否覆盖？", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "3_空车分布与阈值.png", bbox_inches="tight")
    plt.close()


def fig4_summary(results):
    det = sum(1 for r in results if not r["empty"] and r["presence"])
    tot_p = sum(1 for r in results if not r["empty"])
    fa = sum(1 for r in results if r["empty"] and r["presence"])
    tot_e = sum(1 for r in results if r["empty"])
    summary = [
        ("有人检出率", f"{det}/{tot_p} = {det/tot_p*100:.0f}%"),
        ("空车误报率", f"{fa}/{tot_e} = {fa/tot_e*100:.0f}%"),
        ("整体准确率", f"{det + (tot_e-fa)}/{tot_p+tot_e} = {(det+tot_e-fa)/(tot_p+tot_e)*100:.0f}%"),
        ("标定阈值", "0.616"),
        ("1209 阈值套用空车误报", "0/8 = 0%"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    ax.axis("off")
    for i, (k, v) in enumerate(summary):
        y = 0.85 - i * 0.18
        ax.text(0.05, y, k, fontsize=14, color="#37474f", va="center")
        ax.text(0.55, y, v, fontsize=16, color=C_BLUE if "检出" in k else (C_GREEN if "误报" in k else "#37474f"),
                va="center", fontweight="bold", ha="left")
    ax.text(0.05, 0.02, "注：1205 用 probe18k.wav / 48kHz / 40s / 双声道播放单麦录音，30dB 增益",
            fontsize=9, color="#90a4ae")
    plt.tight_layout()
    plt.savefig(OUT / "4_汇总指标.png", bbox_inches="tight")
    plt.close()


def main():
    results = load_root()
    fig1_per_file(results)
    fig2_threshold()
    fig3_distribution()
    fig4_summary(results)
    print("4 张图片已生成到", OUT)


if __name__ == "__main__":
    main()

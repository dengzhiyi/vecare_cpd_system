# -*- coding: utf-8 -*-
"""
通用验证结果可视化脚本（被 run_validation.py 自动调用，也可单独运行）

生成 3 类图：
  1_各场景准确率.png    各场景检出率/误报率柱状图
  2_逐文件判定.png      逐文件运动/呼吸证据帧（区分空车/有人/误报/漏检）
  3_失效场景.png        有人漏检的逐位置统计（若有人漏检）
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_GREEN = "#2e7d32"
C_BLUE = "#1565c0"
C_RED = "#c62828"
C_AMBER = "#e65100"


def plot_all(payload, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = payload["summary"]
    results = payload["results"]

    # ---- 图1：各场景准确率 ----
    fig1(summary, out_dir / "1_各场景准确率.png")

    # ---- 图2：逐文件判定 ----
    fig2(results, out_dir / "2_逐文件判定.png")

    # ---- 图3：失效场景（漏检逐位置） ----
    missed = [r for r in results if not r["empty"] and not r["presence"]]
    if missed:
        fig3(results, out_dir / "3_失效场景.png")


def fig1(summary, out_path):
    scenes = list(summary.keys())
    labels = [s.replace("S1空舱标定", "空舱标定").replace("S2空舱抗干扰", "抗干扰")
              .replace("S3有人静止", "静止呼吸").replace("S4有人微动", "微动")
              .replace("S5弱呼吸极限", "弱呼吸").replace("未知场景", "未知") for s in scenes]
    is_det = [("检出率%" in summary[s]) for s in scenes]

    x = np.arange(len(scenes))
    fig, ax = plt.subplots(figsize=(max(8, len(scenes) * 1.6), 5.2), dpi=150)
    for i, s in enumerate(scenes):
        if is_det[i]:
            v = summary[s].get("检出率%", 0)
            ax.bar(i, v, 0.5, color=C_BLUE)
            ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold")
        else:
            v = summary[s].get("误报率%", 0)
            ax.bar(i, v, 0.5, color=C_GREEN)
            ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("百分比 %", fontsize=11)
    ax.set_title("各场景准确率汇总（蓝=有人检出率，绿=空车误报率）",
                 fontsize=13, fontweight="bold")
    # 显式图例
    ax.legend(handles=[Patch(color=C_BLUE, label="有人·检出率%"),
                       Patch(color=C_GREEN, label="空车·误报率%")],
              fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 110)
    # 加 80% 达标参考线
    ax.axhline(80, color="#9e9e9e", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(len(scenes) - 0.5, 82, "80% 达标线", fontsize=8, color="#757575", ha="right")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def fig2(results, out_path):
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
    h = max(6, len(items) * 0.28)
    fig, ax = plt.subplots(figsize=(13, h), dpi=150)
    ax.barh(y, motion, color=colors, alpha=0.85)
    ax.barh(y, breath, color="#455a64", alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    # 漏检样本（有人但未检出）：即使证据帧≈0，也用红点圈出，避免条长为零导致肉眼看不见
    for yi, r in zip(y, items):
        if (not r["empty"]) and (not r["presence"]):
            maxv = max(motion[yi], breath[yi])
            ax.plot(maxv + max(5, 0.06 * max(1, motion[yi] + breath[yi])),
                    yi, "o", color=C_RED, markersize=6, zorder=5,
                    markerfacecolor="none", markeredgewidth=1.5)
            ax.text(maxv + max(11, 0.12 * max(1, motion[yi] + breath[yi])),
                    yi, "漏检", color=C_RED, fontsize=7, va="center", fontweight="bold")
    ax.set_xlabel("证据帧数（运动=彩色，呼吸=灰色）", fontsize=11)
    ax.set_title("逐文件判定结果（红圈=有人·漏检）", fontsize=13, fontweight="bold")
    legend = [
        Patch(color=C_GREEN, label="空车·正确"),
        Patch(color=C_RED, label="空车·误报"),
        Patch(color=C_BLUE, label="有人·检出"),
        Patch(color=C_AMBER, label="有人·漏检"),
        Patch(color="#455a64", alpha=0.5, label="呼吸证据帧"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                   markeredgecolor=C_RED, markersize=6, label="漏检标记"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def fig3(results, out_path):
    # 有人漏检的逐位置统计
    pos_det = defaultdict(lambda: [0, 0])  # [检出, 总数]
    for r in results:
        if r["empty"]:
            continue
        p = r.get("position", "unknown")
        pos_det[p][1] += 1
        if r["presence"]:
            pos_det[p][0] += 1

    pos_names = list(pos_det.keys())
    rates = [pos_det[p][0] / pos_det[p][1] * 100 for p in pos_names]
    colors = [C_GREEN if r >= 80 else (C_AMBER if r >= 60 else C_RED) for r in rates]

    fig, ax = plt.subplots(figsize=(max(8, len(pos_names) * 1.5), 4.5), dpi=150)
    bars = ax.bar(pos_names, rates, color=colors)
    for b, p in zip(bars, pos_names):
        ax.text(b.get_x() + b.get_width() / 2, rates[pos_names.index(p)] + 2,
                f"{pos_det[p][0]}/{pos_det[p][1]}", ha="center", fontsize=10)
    ax.set_ylabel("检出率 %", fontsize=11)
    ax.set_title("有人检出率·逐位置（失效场景定位）", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 110)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # 单独运行：读最近一次的结果 JSON
    import glob
    jsons = sorted(glob.glob("data/validation_output/*_results.json"))
    if not jsons:
        print("未找到结果 JSON，请先运行 run_validation.py")
        sys.exit(1)
    latest = jsons[-1]
    payload = json.load(open(latest, encoding="utf-8"))
    out_dir = Path(latest).with_name(Path(latest).stem.replace("_results", "_charts"))
    plot_all(payload, out_dir)
    print(f"图片已生成到 {out_dir}")

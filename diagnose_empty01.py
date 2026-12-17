# -*- coding: utf-8 -*-
"""
排查 demo_empty01.wav 的持续扰动源：定位是哪一段载波频段在持续波动。

方法：直接 load_csi 拿到每帧每载波的 |H|（amp，形状 [n_frames, n_carriers]），
对比 empty01（误报）与若干"干净"空车（empty02/03/04），画三张图：
  1. 每载波时间均值幅度频谱（dB）：empty01 是否有某段频段整体偏高
  2. 每载波时间标准差（时间域抖动）：哪段频段在持续波动（人体/环境扰动体现在抖动上）
  3. 时间×载波热力图：扰动是持续性还是间歇性，是否集中在特定频段

不修改任何核心代码，只读数据 + 出图。
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.replay import load_csi
from core.acceptance import probe_from_wav
from core.audio import carrier_bins

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path(r"F:\chengxu\body_detect\recordings\youqian_zuohou_dual\empty")
PROBE_WAV = ROOT / "probe18k.wav"
PROBE_PERIOD = 960
HW_F_MAX = 18000
OUT_DIR = ROOT / "data" / "validation_output" / "empty01_perturbation"

# 对比文件：empty01（误报）+ 三个正常空车
TARGETS = ["demo_empty01.wav", "demo_empty02.wav", "demo_empty03.wav", "demo_empty04.wav"]


def load_amp(name: str):
    probe = probe_from_wav(str(PROBE_WAV), PROBE_PERIOD, HW_F_MAX)
    carriers = carrier_bins(probe)
    path = DATA_DIR / name
    amp, times, meta = load_csi(str(path), probe=probe, carriers=carriers,
                                min_match_ratio=0.0)
    return amp, times, meta, carriers


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = probe_from_wav(str(PROBE_WAV), PROBE_PERIOD, HW_F_MAX)
    carriers = carrier_bins(probe)
    freqs_khz = carriers / 1000.0

    data = {}
    for name in TARGETS:
        amp, times, meta, _ = load_amp(name)
        # 归一化：去掉各载波直流电平，保留"相对幅度"便于横向对比
        amp_db = 20 * np.log10(np.abs(amp) + 1e-12)
        # 每载波时间均值（dB，相对整体中位数，去直流以便看频段形状）
        mean_db = amp_db.mean(axis=0)
        mean_db -= np.median(mean_db)
        # 每载波时间标准差（幅度相对抖动）
        rel_jitter = amp.std(axis=0) / (np.abs(amp).mean(axis=0) + 1e-12)
        data[name] = {
            "amp_db": amp_db,
            "times": times,
            "mean_db": mean_db,
            "rel_jitter": rel_jitter,
            "frames": amp.shape[0],
        }
        print(f"  {name:24s} 帧={amp.shape[0]:4d} 载波={amp.shape[1]:3d}  "
              f"时长={times[-1]:.1f}s")

    # ============ 图1：每载波时间均值幅度频谱（相对 dB）============
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    for i, name in enumerate(TARGETS):
        c = "#c62828" if "empty01" in name else plt.cm.tab10(i)
        ax.plot(freqs_khz, data[name]["mean_db"], label=name.replace("demo_", ""),
                color=c, lw=2 if "empty01" in name else 1.3,
                marker="o" if "empty01" in name else None, markersize=3)
    ax.set_xlabel("载波频率 (kHz)")
    ax.set_ylabel("时间均值幅度（相对 dB，去直流）")
    ax.set_title("每载波时间均值幅度频谱：empty01 vs 正常空车")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(OUT_DIR / "1_每载波均值频谱.png"); plt.close()

    # ============ 图2：每载波时间标准差（相对抖动）============
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    for i, name in enumerate(TARGETS):
        c = "#c62828" if "empty01" in name else plt.cm.tab10(i)
        ax.plot(freqs_khz, data[name]["rel_jitter"], label=name.replace("demo_", ""),
                color=c, lw=2 if "empty01" in name else 1.3)
    ax.set_xlabel("载波频率 (kHz)")
    ax.set_ylabel("时间相对抖动 std/mean")
    ax.set_title("每载波时间抖动：empty01 vs 正常空车（抖动高=持续波动）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(OUT_DIR / "2_每载波抖动.png"); plt.close()

    # ============ 图3：时间×载波热力图（empty01 单独）============
    a = data["demo_empty01.wav"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=150,
                             gridspec_kw={"height_ratios": [3, 1]})
    im = axes[0].imshow(a["amp_db"].T, aspect="auto", cmap="viridis",
                        extent=[a["times"][0], a["times"][-1],
                                freqs_khz[0], freqs_khz[-1]],
                        origin="lower")
    axes[0].set_xlabel("时间 (s)")
    axes[0].set_ylabel("载波频率 (kHz)")
    axes[0].set_title("demo_empty01 时间×载波 CSI 幅度热力图（dB）")
    fig.colorbar(im, ax=axes[0], label="dB")
    # 底部：每个载波的时间均值（dB）
    axes[1].plot(freqs_khz, a["mean_db"], color="#1565c0", lw=1.5)
    axes[1].set_xlabel("载波频率 (kHz)")
    axes[1].set_ylabel("均值 dB")
    axes[1].grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(OUT_DIR / "3_empty01热力图.png"); plt.close()

    print(f"\n✓ 图已生成到 {OUT_DIR}")


if __name__ == "__main__":
    main()

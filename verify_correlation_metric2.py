# -*- coding: utf-8 -*-
"""
补充图：empty01 高抖动载波的极低频漂移频谱对比。

结论：empty01 的扰动是"少数载波被同一源同步、以 0.05~0.08 Hz 极低频缓慢漂移"，
非声学振动（>几十Hz）。画频谱对比，佐证是硬件/时钟缓慢失步导致的 CSI 相位慢漂，
而非"全局气流"。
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

REC = Path(r"F:\chengxu\body_detect\recordings\youqian_zuohou_dual")
PROBE_WAV = ROOT / "probe18k.wav"
OUT_DIR = ROOT / "data" / "validation_output" / "correlation_metric"

def load(name):
    probe = probe_from_wav(str(PROBE_WAV), 960, 18000)
    carriers = carrier_bins(probe)
    amp, t, m = load_csi(str(REC / "empty" / name), probe=probe, carriers=carriers,
                         min_match_ratio=0.0)
    return amp, t, m, carriers

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a01, t01, m01, carriers = load("demo_empty01.wav")
    a02, t02, m02, _ = load("demo_empty02.wav")
    csi_fs = m01["csi_fs"]
    f = carriers / 1000

    # 选抖动最强的载波 11.3k(索引3) 做频谱
    idx = 3
    def spectrum(a):
        sig = a[:, idx] - a[:, idx].mean()
        n = len(sig)
        sig = sig - np.polyval(np.polyfit(np.arange(n), sig, 1), np.arange(n))
        spec = np.abs(np.fft.rfft(sig)) ** 2
        freq = np.fft.rfftfreq(n, 1 / csi_fs)
        return freq, spec

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), dpi=150)
    # 上图：时间序列（去趋势后）
    for ax, (name, a) in zip(axes, [("empty01", a01), ("empty02", a02)]):
        sig = a[:, idx] - a[:, idx].mean()
        n = len(sig)
        sig = sig - np.polyval(np.polyfit(np.arange(n), sig, 1), np.arange(n))
        c = "#c62828" if name == "empty01" else "#2e7d32"
        ax.plot(t01[:n], sig, color=c, lw=0.8, label=f"{name} 载波{f[idx]:.1f}kHz")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("去趋势幅度")
        ax.set_title(f"{name}：载波 {f[idx]:.1f} kHz 去趋势时间序列")
        ax.legend(); ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(OUT_DIR / "3_漂移时序.png"); plt.close()

    # 频谱图
    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=150)
    for name, a in [("empty01", a01), ("empty02", a02)]:
        freq, spec = spectrum(a)
        c = "#c62828" if name == "empty01" else "#2e7d32"
        ax.plot(freq, spec / spec.max(), label=name, color=c, lw=1.5)
    ax.set_xlabel("波动频率 (Hz)")
    ax.set_ylabel("归一化功率")
    ax.set_title("载波 11.3 kHz 的波动频谱（empty01 红 vs empty02 绿）")
    ax.set_xlim(0, 5)
    ax.legend(); ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(OUT_DIR / "4_漂移频谱.png"); plt.close()
    print(f"✓ 补充图已生成到 {OUT_DIR}")


if __name__ == "__main__":
    main()

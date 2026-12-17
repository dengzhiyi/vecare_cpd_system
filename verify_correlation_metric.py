# -*- coding: utf-8 -*-
"""
验证新指标「载波间时间相关性」能否区分：
  - empty01（空车·全局气流扰动·误报）
  - 正常空车（empty02/03/04）
  - 有人静止（quiet，局部散射，应低相关）
  - 有人微动（activate，局部散射，应低相关）

指标定义（在滑动时间窗内，对帧×载波幅度矩阵算）：
  corr = 载波间 Pearson 相关系数的上三角均值
  全局气流 -> 所有载波同步波动 -> corr 高（接近 +1）
  人体局部散射 -> 载波各自独立波动 -> corr 低（接近 0）

同时算一个对照指标 g_dispersion（p90/median，原离散度门）作横向比较，
以及 subcarrier_coherence（第一奇异向量方差占比，项目已有的同步性度量）。

只读数据 + 出图，不修改核心代码。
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
PROBE_PERIOD = 960
HW_F_MAX = 18000
OUT_DIR = ROOT / "data" / "validation_output" / "correlation_metric"

WINDOW_S = 2.0   # 滑动窗时长（秒），与 motion 相干窗一致
HOP_S = 0.5      # 滑动步长


def load_amp(path: Path, probe, carriers):
    amp, times, meta = load_csi(str(path), probe=probe, carriers=carriers,
                                min_match_ratio=0.0)
    return amp, times, meta


def carrier_correlation_metric(amp: np.ndarray, times: np.ndarray, csi_fs: float,
                               window_s: float = WINDOW_S, hop_s: float = HOP_S):
    """返回逐窗的载波间时间相关系数（上三角均值），及对应窗中心时间。

    对每个窗内的 (n_frames, n_carriers) 矩阵，先对每列去均值，算列间 Pearson
    相关矩阵，取严格上三角的平均（排除对角线自相关 1.0）。
    """
    amp = np.asarray(amp, dtype=float)
    n_frames, n_carriers = amp.shape
    win = int(round(window_s * csi_fs))
    hop = int(round(hop_s * csi_fs))
    if win < 8 or n_carriers < 2:
        return np.array([]), np.array([])
    # 去直流（每载波减自身窗内均值），只保留"波动"成分
    corrs = []
    centers = []
    for start in range(0, n_frames - win + 1, hop):
        seg = amp[start:start + win]
        seg = seg - seg.mean(axis=0, keepdims=True)
        # 去掉完全静止的载波（方差≈0 会污染相关系数）
        std = seg.std(axis=0)
        alive = std > 1e-12
        if alive.sum() < 2:
            continue
        seg = seg[:, alive]
        # 标准化后相关矩阵 = 内积矩阵
        segn = seg / (seg.std(axis=0, keepdims=True) + 1e-12)
        R = segn.T @ segn / seg.shape[0]
        # 严格上三角均值
        iu = np.triu_indices(R.shape[0], k=1)
        corrs.append(float(R[iu].mean()))
        centers.append(float(times[start + win // 2]))
    return np.array(corrs), np.array(centers)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = probe_from_wav(str(PROBE_WAV), PROBE_PERIOD, HW_F_MAX)
    carriers = carrier_bins(probe)

    groups = {
        "empty01(空车·全局扰动)": [REC / "empty" / "demo_empty01.wav"],
        "正常空车": [REC / "empty" / f"demo_empty0{i}.wav" for i in (2, 3, 4)],
        "有人·静止": [REC / "man_quite" / f"demo_man_fujia_quiet0{i}.wav" for i in (1, 2, 3)],
        "有人·微动": [REC / "man_activate" / "demo_man_fujia_activate1.wav"],
    }

    results = {}  # group -> list of per-window corr values
    for gname, files in groups.items():
        all_corr = []
        for fp in files:
            amp, times, meta = load_amp(fp, probe, carriers)
            c, _ = carrier_correlation_metric(amp, times, float(meta["csi_fs"]))
            all_corr.extend(c.tolist())
        results[gname] = np.array(all_corr)
        print(f"  {gname:26s} 窗数={len(all_corr):4d}  "
              f"corr 均值={results[gname].mean():.3f}  中位={np.median(results[gname]):.3f}  "
              f"p10={np.percentile(results[gname],10):.3f}  p90={np.percentile(results[gname],90):.3f}")

    # ============ 图1：四组相关性的分布（小提琴/箱线）============
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    gnames = list(groups.keys())
    data = [results[g] for g in gnames]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticks(range(1, len(gnames) + 1))
    ax.set_xticklabels(gnames)
    colors = ["#c62828", "#2e7d32", "#1565c0", "#e65100"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    # 叠加散点
    for i, d in enumerate(data):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(d))
        ax.scatter(np.full(len(d), i + 1) + jitter, d, s=8, alpha=0.4, color=colors[i])
    ax.axhline(0.0, color="#9e9e9e", ls="--", lw=1, alpha=0.6)
    ax.set_ylabel("载波间时间相关系数（均值）")
    ax.set_title("载波间时间相关性：全局气流 vs 人体局部散射")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout(); plt.savefig(OUT_DIR / "1_相关性分布.png"); plt.close()

    # ============ 图2：empty01 与 正常空车 的相关性时间曲线 ============
    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=150)
    for name, fp in [("empty01", REC / "empty" / "demo_empty01.wav"),
                     ("empty02", REC / "empty" / "demo_empty02.wav")]:
        amp, times, meta = load_amp(fp, probe, carriers)
        c, ct = carrier_correlation_metric(amp, times, float(meta["csi_fs"]))
        c_color = "#c62828" if name == "empty01" else "#2e7d32"
        ax.plot(ct, c, label=name, color=c_color, lw=1.5)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("载波间相关系数")
    ax.set_title("相关性时间轨迹：empty01(全局扰动) vs empty02(正常)")
    ax.legend(); ax.grid(alpha=0.2); ax.set_ylim(-0.6, 1.0)
    plt.tight_layout(); plt.savefig(OUT_DIR / "2_相关性时间轨迹.png"); plt.close()

    print(f"\n✓ 图已生成到 {OUT_DIR}")
    # 输出可复用的判别阈值建议
    print("\n== 判别阈值建议 ==")
    print(f"  empty01 corr 中位: {np.median(results[gnames[0]]):.3f}")
    print(f"  正常空车 corr 中位: {np.median(results[gnames[1]]):.3f}")
    print(f"  有人静止 corr 中位: {np.median(results[gnames[2]]):.3f}")
    print(f"  有人微动 corr 中位: {np.median(results[gnames[3]]):.3f}")


if __name__ == "__main__":
    main()

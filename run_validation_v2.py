# -*- coding: utf-8 -*-
"""
run_validation_v2.py —— 算法优化实验脚本（不改动 run_validation.py）

目标：在不动原有 run_validation.py 的前提下，探索是否能通过调整判定参数
提升 front_dual 批次的检出率（同时不显著恶化空车误报）。

原理回顾（关键瓶颈）：
  front_dual 是「前门双扬声器」布置，后排（左后/右后/地板）是声学死角，
  63 个漏检样本里 100% 呼吸证据帧 = 0。呼吸通道被三道门卡死：
    1) 空车零分布门 breath_null（默认 quantile=1.0 = 取空车最大值），
       要求呼吸峰 height/prominence 高于空车最大值；
    2) breath_conf_threshold = 0.50；
    3) breath_g_over_peak_max = 2.0（g_level > 2*height 就否决）。
  弱呼吸信号在这三道门下全部被拒，于是 presence 锁存不了。

本脚本策略：
  1. 复用 core.acceptance.extract_group_stats 提取特征（只付一次代价）；
  2. 用「留一空车标定」复现 baseline（g_level_threshold / g_dispersion_threshold /
     breath_null），但把 breath_null 的分位数、置信度门、g_over_peak 等做成可扫参数；
  3. 对每组参数重放一个**可参数化的判定器**，统计检出率/误报率；
  4. 输出对比表，找「检出率↑且误报不涨」的最优工作点。

用法：
    python run_validation_v2.py
  （在项目根目录、vecare 环境里运行）
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.replay import load_csi
from core.acceptance import probe_from_wav, extract_group_stats
from core.calibration import build_profile_from_stats
from core.config import DetectorConfig, DECISION_FS

# ============================================================
# 待验证目录（与 run_validation.py 一致，改这里即可）
# ============================================================
DATA_DIR = Path(r"F:\chengxu\body_detect\recordings\front_dual")

PROBE_WAV = "probe18k.wav"
PROBE_PERIOD = 960
HW_F_MAX = 18000
MIN_SYNC_RATIO = 0.0
EMPTY_KEYWORD = "empty"
OUTPUT_DIR = ROOT / "data" / "validation_output"


def scan_wavs(data_dir: Path):
    wavs = sorted(data_dir.rglob("*.wav"))
    empty = [w for w in wavs if EMPTY_KEYWORD in w.name.lower()]
    people = [w for w in wavs if EMPTY_KEYWORD not in w.name.lower()]
    return empty, people


def infer_position(name: str) -> str:
    import re
    m = re.search(r"(zhujia|fujia|zuohou|youhou|zhonghou|floor)", name, re.I)
    if not m:
        return "unknown"
    return {"zhujia": "主驾", "fujia": "副驾", "zuohou": "左后",
            "youhou": "右后", "zhonghou": "中后", "floor": "后排地板"}[m.group(1).lower()]


def infer_scene(name: str) -> str:
    n = name.lower()
    if "empty" in n and "noise" in n:
        return "S2空舱抗干扰"
    if "empty" in n:
        return "S1空舱标定"
    if "infant" in n:
        return "S5弱呼吸极限"
    if "active" in n or "activate" in n:
        return "S4有人微动"
    if "quiet" in n or "man" in n:
        return "S3有人静止"
    return "未知场景"


def parameterized_presence(
    stats: dict,
    profile: dict,
    cfg: DetectorConfig,
    *,
    breath_null_quantile: float,
    breath_conf_threshold: float,
    breath_g_over_peak_max: float,
    presence_ratio: float,
    evidence_window_s: float,
) -> dict:
    """用给定参数重放判定器，返回 presence + 证据帧数。

    与 core.detector.CPDDetector.update 对齐，但把呼吸门/判决占比做成可扫参数。
    """
    g_level_th = profile.get("g_level_threshold")
    g_disp_th = profile.get("g_dispersion_threshold")

    # 重新计算呼吸零分布门（用新的 quantile）
    breath_null = profile.get("breath_null", {})
    # 空车 peak 分布用标定集重建更准确，但这里沿用 profile 已存的门，
    # 通过 quantile 缩放近似放宽/收紧。为简化，直接对 profile 存的空车分布重算：
    height_floor = float(breath_null.get("height", cfg.breath_min_height))
    prom_floor = float(breath_null.get("prominence", cfg.breath_min_prominence))
    conf_floor = float(breath_null.get("confidence", 0.0))

    records = stats["records"]
    n = len(records)

    evidence = np.zeros(n, dtype=bool)
    motion_ev = 0
    breath_ev = 0

    # 逐帧判定（与 detector.update 简化对齐，但参数可调）
    for i, rec in enumerate(records):
        m = rec["motion"]
        p = rec["peak"]
        g_level = m["g_level"]
        g_disp = m["g_dispersion"]
        interference = m["interference"]

        # ---- 运动判据 ----
        motion_det = False
        if g_level_th is not None and g_level is not None:
            disp_ok = g_disp_th is None or g_disp > g_disp_th
            motion_det = (not interference) and g_level > g_level_th and disp_ok

        # ---- 呼吸判据（可参数化） ----
        peak_ok = bool(p["valid"])
        height = p["height"]
        prom = p["prominence"]
        conf = p["confidence"]
        # 空车零分布门：高度/突出度必须高于门
        if peak_ok and height < height_floor:
            peak_ok = False
        if peak_ok and prom < prom_floor:
            peak_ok = False
        # g_level <= 2*height 约束（可调）
        if peak_ok and g_level is not None and height is not None:
            if g_level > breath_g_over_peak_max * height:
                peak_ok = False
        breath_det = peak_ok and conf >= breath_conf_threshold

        ev = motion_det or breath_det
        if interference:
            ev = False

        evidence[i] = ev
        if motion_det:
            motion_ev += 1
        if breath_det:
            breath_ev += 1

    # ---- 5s 窗 + 占比锁存 ----
    win = int(round(evidence_window_s * DECISION_FS))
    presence = False
    # 用滑动窗占比判定
    min_samples = max(1, int(round(evidence_window_s * DECISION_FS * presence_ratio)))
    for i in range(len(evidence)):
        lo = max(0, i - win + 1)
        seg = evidence[lo:i + 1]
        if len(seg) >= min_samples and seg.mean() >= presence_ratio:
            presence = True
            break

    return {
        "presence": presence,
        "motion_evidence_frames": motion_ev,
        "breath_evidence_frames": breath_ev,
        "frames": n,
    }


def evaluate_with_params(
    all_files, stats_by_name, cfg, empties, probe,
    breath_null_quantile, breath_conf_threshold, breath_g_over_peak_max,
    presence_ratio, evidence_window_s,
):
    """留一标定 + 参数化判定，返回逐文件结果。"""
    rows = []
    for name, stats in stats_by_name.items():
        calib = [stats_by_name[n] for n in empties if n != name]
        # 用新的 breath_null_quantile 重新生成 profile
        cfg2 = DetectorConfig()
        cfg2.breath_null_quantile = breath_null_quantile
        cfg2.breath_conf_threshold = breath_conf_threshold
        cfg2.breath_g_over_peak_max = breath_g_over_peak_max
        profile = build_profile_from_stats(
            calib, cfg=cfg2,
            hw_f_max=probe.band.hw_f_max if probe.band else None, write=False,
        )
        verdict = parameterized_presence(
            stats, profile, cfg2,
            breath_null_quantile=breath_null_quantile,
            breath_conf_threshold=breath_conf_threshold,
            breath_g_over_peak_max=breath_g_over_peak_max,
            presence_ratio=presence_ratio,
            evidence_window_s=evidence_window_s,
        )
        rows.append({
            "name": name,
            "empty": EMPTY_KEYWORD in name,
            "scene": infer_scene(name),
            "position": infer_position(name),
            "presence": verdict["presence"],
            "motion_evidence_frames": verdict["motion_evidence_frames"],
            "breath_evidence_frames": verdict["breath_evidence_frames"],
            "frames": verdict["frames"],
            "g_level_threshold": profile.get("g_level_threshold"),
            "g_dispersion_threshold": profile.get("g_dispersion_threshold"),
        })
    return rows


def summarize(rows):
    """返回 (检出率, 误报率, 各场景检出率dict, 准确率)"""
    det_n = det_hit = fa_n = fa_hit = 0
    scenes = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["empty"]:
            fa_n += 1
            if r["presence"]:
                fa_hit += 1
        else:
            det_n += 1
            if r["presence"]:
                det_hit += 1
            scenes[r["scene"]][0] += 1
            if r["presence"]:
                scenes[r["scene"]][1] += 1
    det_rate = det_hit / det_n * 100 if det_n else 0
    fa_rate = fa_hit / fa_n * 100 if fa_n else 0
    acc = (det_hit + (fa_n - fa_hit)) / (det_n + fa_n) * 100
    return det_rate, fa_rate, acc, scenes


def main():
    print(f"== 待验证目录: {DATA_DIR} ==")
    empty, people = scan_wavs(DATA_DIR)
    print(f"   空车 {len(empty)} 段,  有人 {len(people)} 段")
    all_files = [str(w) for w in empty + people]

    probe = probe_from_wav(str(ROOT / PROBE_WAV), period_samples=PROBE_PERIOD,
                           hw_f_max=HW_F_MAX)
    cfg = DetectorConfig()

    # 只提取一次特征
    print(f"\n== 提取特征（共 {len(all_files)} 段，仅一次）==")
    stats_by_name, meta_by_name, excluded = extract_group_stats(
        all_files, probe, cfg=cfg, min_sync_ratio=MIN_SYNC_RATIO, verbose=False)
    print(f"   成功 {len(stats_by_name)} 段，排除 {len(excluded)} 段")

    empties = [n for n in stats_by_name if EMPTY_KEYWORD in n]
    if len(empties) < 2:
        print("空车不足 2 段，无法标定")
        sys.exit(1)
    print(f"   空车标定集 {len(empties)} 段")

    # ============================================================
    # 参数扫描网格
    # ============================================================
    print("\n" + "=" * 90)
    print("参数扫描：检出率 vs 误报率（目标：检出率↑ 且 误报率≤10%）")
    print("=" * 90)

    grid = [
        # (label, breath_null_quantile, breath_conf_threshold, breath_g_over_peak_max, presence_ratio, evidence_window_s)
        ("基线(默认)", 1.0, 0.50, 2.0, 0.30, 5.0),
        ("放开呼吸门q=0.75", 0.75, 0.50, 2.0, 0.30, 5.0),
        ("放开呼吸门q=0.50", 0.50, 0.50, 2.0, 0.30, 5.0),
        ("放开呼吸门q=0.25", 0.25, 0.50, 2.0, 0.30, 5.0),
        ("降置信门0.40", 1.0, 0.40, 2.0, 0.30, 5.0),
        ("降置信门0.30", 1.0, 0.30, 2.0, 0.30, 5.0),
        ("g_over_peak=3", 1.0, 0.50, 3.0, 0.30, 5.0),
        ("g_over_peak=4", 1.0, 0.50, 4.0, 0.30, 5.0),
        ("降占比0.20", 1.0, 0.50, 2.0, 0.20, 5.0),
        ("组合:q0.5+conf0.4", 0.50, 0.40, 2.0, 0.30, 5.0),
        ("组合:q0.5+conf0.4+peak4", 0.50, 0.40, 4.0, 0.30, 5.0),
        ("组合:q0.5+conf0.4+占比0.25", 0.50, 0.40, 2.0, 0.25, 5.0),
    ]

    results_summary = []
    for label, q, conf_th, gop, pr, ew in grid:
        rows = evaluate_with_params(
            all_files, stats_by_name, cfg, empties, probe,
            breath_null_quantile=q, breath_conf_threshold=conf_th,
            breath_g_over_peak_max=gop, presence_ratio=pr, evidence_window_s=ew,
        )
        det_rate, fa_rate, acc, scenes = summarize(rows)
        results_summary.append({
            "label": label, "det_rate": det_rate, "fa_rate": fa_rate,
            "acc": acc, "scenes": dict(scenes),
        })
        print(f"  {label:28s}  检出 {det_rate:5.1f}%  误报 {fa_rate:5.1f}%  准确率 {acc:5.1f}%")

    # 额外：按位置拆解最优组合的检出率
    print("\n" + "=" * 90)
    print("各组合 S3 静止场景检出率对比（核心场景）")
    print("=" * 90)
    for s in results_summary:
        sc = s["scenes"].get("S3有人静止", [0, 0])
        rate = sc[1] / sc[0] * 100 if sc[0] else 0
        print(f"  {s['label']:28s}  S3 {sc[1]}/{sc[0]} = {rate:.1f}%")

    # 保存结果
    out = {
        "data_dir": str(DATA_DIR),
        "excluded": excluded,
        "grid_results": results_summary,
    }
    out_path = OUTPUT_DIR / "front_dual_v2_scan.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print(f"\n扫描结果已写入 {out_path}")


if __name__ == "__main__":
    main()

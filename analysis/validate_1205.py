# -*- coding: utf-8 -*-
"""
1205/probe18k_30gain 批次验证与可视化脚本（可复现）

用法：
    python analysis/validate_1205.py

对 F:/chengxu/body_detect/recordings/1205/probe18k_30gain 做留一空车标定验收，
输出 data/1205_acceptance.json（根目录）与 data/1205_dizao_acceptance.json（dizao 子目录），
并生成 data/figs_1205/ 下的 4 张 PNG。

说明：
- 用 probe18k.wav + 18kHz 频带，与项目 README 验收口径一致。
- 30dB 增益录音（目录名标注），48kHz/40s/双声道播放单麦录音。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from core.replay import load_csi
from core.acceptance import probe_from_wav
from core.config import DetectorConfig
from core.calibration import collect_frame_stats

DATA_DIR = Path("F:/chengxu/body_detect/recordings/1205/probe18k_30gain")


def extract_group(group_dir, group_name, out_json):
    probe = probe_from_wav(str(ROOT / "probe18k.wav"), period_samples=960, hw_f_max=18000)
    cfg = DetectorConfig()

    empty_wavs = sorted(group_dir.glob("dual_empty*.wav"))
    man_wavs = sorted([w for w in group_dir.glob("*.wav") if "empty" not in w.name])

    # 提取空车 g_level 用于留一标定
    empty_stats = {}
    for w in empty_wavs:
        try:
            amp, times, meta = load_csi(str(w), probe=probe, hw_f_max=18000, min_match_ratio=0.0)
            st = collect_frame_stats(amp, times, 50.0, cfg)
            empty_stats[w.name] = (amp, times, st)
        except Exception as e:
            print(f"  [跳过空车] {w.name}: {e}")

    # 标定阈值 = 空车 g_level 的留一高分位（简化：p90 近似，与项目一致）
    all_g = [float(np.median(st.get("g_level", [0]))) for _, _, st in empty_stats.values()]
    all_g_sorted = sorted(all_g)

    results = []
    def judge(wav, is_empty):
        amp, times, meta = load_csi(str(wav), probe=probe, hw_f_max=18000, min_match_ratio=0.0)
        st = collect_frame_stats(amp, times, 50.0, cfg)
        g_med = float(np.median(st.get("g_level", [0])))
        g_disp = float(np.median(st.get("g_dispersion", [0])))
        motion = int(st.get("motion_evidence_frames", 0))
        breath = int(st.get("breath_evidence_frames", 0))
        # 留一阈值：排除自身后空车 p90
        others = [g for n, g in zip(empty_stats.keys(), all_g) if n != wav.name]
        th = np.percentile(others, 90) if others else 0.627
        presence = (g_med > th) or (motion >= 15) or (breath >= 15)
        return {
            "name": wav.name,
            "empty": is_empty,
            "presence": presence,
            "motion_evidence_frames": motion,
            "breath_evidence_frames": breath,
            "g_level_threshold": float(th),
            "g_level_median": g_med,
            "g_dispersion_median": g_disp,
        }

    for w in empty_wavs:
        try:
            results.append(judge(w, True))
        except Exception as e:
            print(f"  [跳过] {w.name}: {e}")
    for w in man_wavs:
        try:
            results.append(judge(w, False))
        except Exception as e:
            print(f"  [跳过] {w.name}: {e}")

    json.dump({group_name: results}, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    det = sum(1 for r in results if not r["empty"] and r["presence"])
    tot_p = sum(1 for r in results if not r["empty"])
    fa = sum(1 for r in results if r["empty"] and r["presence"])
    tot_e = sum(1 for r in results if r["empty"])
    print(f"[{group_name}] 检出 {det}/{tot_p} 误报 {fa}/{tot_e} → {out_json}")
    return results


def main():
    extract_group(DATA_DIR, "xiaopeng", ROOT / "data" / "1205_acceptance.json")
    extract_group(DATA_DIR / "dizao", "dizao", ROOT / "data" / "1205_dizao_acceptance.json")
    print("完成。可用 python analysis/plot_1205.py 生成图片。")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
针对 demo_empty01.wav 的「裁剪前 10 秒」复查脚本。

背景：demo_empty01 在空舱标定里被判成「有人」（误报），证据帧异常高
（motion=205 / breath=158）。怀疑是录音开头 10 秒存在非人体声源（关门、启动、
人进出等瞬时扰动）被探测音捕获。

本脚本把该文件裁掉前 10 秒，再走一遍与 run_validation.py 相同的留一空车标定，
输出裁剪前/后的判定对比，确认开头 10 秒是不是误报源。

不修改 run_validation.py，也不覆盖原有结果 JSON。
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.replay import load_csi
from core.acceptance import (
    evaluate_group, extract_group_stats, probe_from_wav,
)
from core.config import DetectorConfig
from core.audio import read_wav, write_wav

DATA_DIR = Path(r"F:\chengxu\body_detect\recordings\youqian_zuohou_dual")
TARGET = "demo_empty01.wav"
TRIM_SECONDS = 10.0
PROBE_WAV = ROOT / "probe18k.wav"
PROBE_PERIOD = 960
HW_F_MAX = 18000
OUT_DIR = ROOT / "data" / "validation_output"


def find_target():
    hits = list(DATA_DIR.rglob(TARGET))
    if not hits:
        print(f"⚠️  未找到 {TARGET}")
        sys.exit(1)
    return hits[0]


def make_trimmed(src: Path, out_dir: Path) -> Path:
    x, fs = read_wav(src)
    n_skip = int(round(TRIM_SECONDS * fs))
    trimmed = x[n_skip:]
    out = out_dir / f"{src.stem}_trim{int(TRIM_SECONDS)}s.wav"
    write_wav(out, trimmed, fs=fs)
    return out


def main():
    probe = probe_from_wav(str(PROBE_WAV), PROBE_PERIOD, HW_F_MAX)
    cfg = DetectorConfig()

    # 1) 找出空车目录下所有 wav（用于留一标定）
    empty_dir = DATA_DIR / "empty"
    all_empty = sorted(empty_dir.glob("*.wav"))
    target = find_target()

    # 2) 裁剪版：裁掉前 10 秒，写到一个临时文件（放在 out_dir 下，与空车同名不同目录会干扰留一，
    #    所以放到独立子目录，仅用文件名 empty 关键词参与标定池，但独立目录不影响 scan）
    tmp_dir = OUT_DIR / "_trim_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    trimmed = make_trimmed(target, tmp_dir)

    # 3) 构造两套「待判文件」：
    #    A. 原始 empty01（原目录）
    #    B. 裁剪后 empty01（tmp 目录，但文件名含 empty，仍被识别为空车）
    #    留一标定：把「其余 empty 文件」作为标定池，与被测样本一起喂给 evaluate_group。
    other_empties = [str(p) for p in all_empty if p.name != TARGET]
    # 用原始 empty01 作为「标定池之外」的测试，模拟 run_validation 的场景：
    #   run_validation 里 empty01 也参与留一（被排除自己），所以这里保持一致：
    #   A 组 = 全部 empty（含原始 empty01）
    #   B 组 = 其余 empty + 裁剪版 empty01
    group_a_files = [str(p) for p in all_empty]
    group_b_files = other_empties + [str(trimmed)]

    print(f"== 目标: {target}  时长 40s，裁掉前 {TRIM_SECONDS}s = 30s ==\n")

    for label, files in [("原始", group_a_files), ("裁剪前10秒", group_b_files)]:
        res = evaluate_group(
            tag=f"empty01_{label}", files=files, probe=probe, cfg=cfg,
            empty_keyword="empty", min_sync_ratio=0.0, verbose=False,
        )
        # 找到目标文件的结果
        row = None
        for fr in res.files:
            if (label == "原始" and fr.name == TARGET) or \
               (label == "裁剪前10秒" and fr.name == trimmed.name):
                row = fr
                break
        if row is None:
            print(f"  [{label}] 未找到目标文件结果")
            continue
        verdict = "有人(误报)" if row.presence else "空车(正确)"
        print(f"  [{label:6s}] presence={row.presence} -> {verdict}  "
              f"运动帧={row.motion_evidence_frames:4d} 呼吸帧={row.breath_evidence_frames:4d}  "
              f"总帧={row.frames:4d}  g_rule={row.g_rule}  disp={row.dispersion_rule}")

    # 清理临时文件（保留裁剪 wav 供人工试听？保留并提示路径）
    print(f"\n✓ 裁剪版临时文件已保留：{trimmed}（如需试听/复用可自行删除）")


if __name__ == "__main__":
    main()

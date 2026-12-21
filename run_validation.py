# -*- coding: utf-8 -*-
"""
VeCare 通用录音验证脚本（一键式）

============================================================
【你只需要改下面这一行：把 DATA_DIR 改成你的录音目录即可】
============================================================

脚本会自动完成：
  1. 扫描目录下所有 WAV 录音（支持子目录），按文件名关键词识别「空车」和「有人」
  2. 用空车录音做留一标定（复用项目 core.acceptance 的官方判定逻辑）
  3. 对全部录音做「有人/空车」判定
  4. 输出结果 JSON + 打印各工况准确率
  5. 生成可视化图片（准确率柱状图 + 逐文件判定 + 失效场景清单）

运行方式：
    python run_validation.py

依赖：numpy、matplotlib、以及项目自身的 core 模块。
"""

import json
import re
import sys
from pathlib import Path
from collections import defaultdict

# ============================================================
# ★★★ 改这里：待验证的录音目录 ★★★
# ============================================================
DATA_DIR = Path(r"F:\chengxu\body_detect\recordings\1217\front_micro_zuohou_youhou_dual")

# ============================================================
# 可选配置（一般不用改）
# ============================================================
PROBE_WAV = "probe18k.wav"      # 录音时播放的探测音文件（项目根目录下）
PROBE_PERIOD = 960              # 探测周期采样数
HW_F_MAX = 18000                # 硬件频响上限 Hz（18kHz 硬件）
MIN_SYNC_RATIO = 0.0            # 帧同步质检门，0 表示放宽（手机录音时钟漂移）
EMPTY_KEYWORD = "empty"         # 空车文件名关键词
# 标定池排除关键词：将 S2 抗干扰段（含 "noise"）排除出标定池，仅用于盲测误报率；
# 设为 None 可回退到历史 S1+S2 混合标定口径。
CALIB_EXCLUDE_KEYWORD = "noise"
# 前/后麦双优算法开关：开启后启用「S1 迭代离群剔除 + 逐载波白化 Top-8 + 低频敲击自适应门控」
CALIB_REJECT_OUTLIERS = True
USE_WHITENED_TOPK = True
WHITENED_TOPK = 8
USE_AUDIBLE_KNOCK_GATE = True
AUDIBLE_KNOCK_MODE = "adaptive"  # "adaptive"（动态抬升门限，不盲目静音）或 "blank"
MAN_KEYWORDS = ["man", "youhou", "zuohou", "zhujia", "fujia", "floor",
                "infant", "quiet", "active", "activate"]  # 有人文件名关键词（可选）
# OUTPUT_DIR = Path("data/validation_output/with_disp")  # 结果输出目录
OUTPUT_DIR = Path("data/validation_output")  # 结果输出目录
# ============================================================
# 以下为脚本逻辑，无需修改
# ============================================================
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.replay import load_csi
from core.acceptance import evaluate_group, probe_from_wav
from core.config import DetectorConfig


def scan_wavs(data_dir: Path):
    """扫描目录下所有 wav，按关键词识别空车/有人。"""
    wavs = sorted(data_dir.rglob("*.wav"))
    if not wavs:
        print(f"⚠️  未在 {data_dir} 下找到任何 .wav 文件")
        sys.exit(1)
    empty, people = [], []
    for w in wavs:
        if EMPTY_KEYWORD in w.name.lower():
            empty.append(w)
        else:
            people.append(w)
    return empty, people


def infer_position(name: str) -> str:
    """从文件名推断位置（主驾/副驾/左后/右后/中后/地板/其他）。"""
    m = re.search(r"(zhujia|fujia|zuohou|youhou|zhonghou|floor)", name, re.I)
    if not m:
        return "unknown"
    pos = m.group(1).lower()
    return {"zhujia": "主驾", "fujia": "副驾", "zuohou": "左后",
            "youhou": "右后", "zhonghou": "中后", "floor": "后排地板"}.get(pos, pos)


def infer_scene(name: str) -> str:
    """从文件名推断场景（空舱/抗干扰/静止/活跃/弱呼吸）。"""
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


def main():
    data_dir = DATA_DIR
    if not data_dir.exists():
        print(f"⚠️  目录不存在: {data_dir}")
        sys.exit(1)

    print(f"== 待验证目录: {data_dir} ==")
    empty, people = scan_wavs(data_dir)
    print(f"   空车录音: {len(empty)} 段,  有人录音: {len(people)} 段")
    if len(empty) < 2:
        print("⚠️  空车录音不足 2 段，无法做留一标定（建议 ≥5 段）")
        if not empty:
            print("   请确认空车录音文件名包含关键词 'empty'")
            sys.exit(1)

    # 准备 probe + 载波
    probe = probe_from_wav(str(ROOT / PROBE_WAV), period_samples=PROBE_PERIOD,
                           hw_f_max=HW_F_MAX)
    cfg = DetectorConfig(
        use_dispersion_gate=False,
        calib_reject_outliers=CALIB_REJECT_OUTLIERS,
        use_whitened_topk=USE_WHITENED_TOPK,
        whitened_topk=WHITENED_TOPK,
        use_audible_knock_gate=USE_AUDIBLE_KNOCK_GATE,
        audible_knock_mode=AUDIBLE_KNOCK_MODE,
    )

    # 合并所有文件，跑官方留一标定验收
    all_files = [str(w) for w in empty + people]
    print(f"\n== 开始留一空车标定验收（共 {len(all_files)} 段）==\n")
    result = evaluate_group(
        tag=data_dir.name,
        files=all_files,
        probe=probe,
        cfg=cfg,
        empty_keyword=EMPTY_KEYWORD,
        calib_exclude_keyword=CALIB_EXCLUDE_KEYWORD,
        min_sync_ratio=MIN_SYNC_RATIO,
        verbose=True,
    )

    # 整理结果
    rows = []
    for fr in result.files:
        scene = infer_scene(fr.name)
        pos = infer_position(fr.name) if not fr.empty else ""
        rows.append({
            "name": fr.name,
            "empty": fr.empty,
            "scene": scene,
            "position": pos,
            "presence": fr.presence,
            "motion_evidence_frames": fr.motion_evidence_frames,
            "breath_evidence_frames": fr.breath_evidence_frames,
            "frames": fr.frames,
            "g_rule": fr.g_rule,
            "dispersion_rule": fr.dispersion_rule,
            "g_level_threshold": fr.g_level_threshold,
            "below_sync_gate": fr.below_sync_gate,
        })

    # 按场景汇总
    scenes = defaultdict(lambda: {"total": 0, "det": 0, "fa": 0})
    for r in rows:
        if r["empty"]:
            scenes[r["scene"]]["total"] += 1
            if r["presence"]:
                scenes[r["scene"]]["fa"] += 1
        else:
            scenes[r["scene"]]["total"] += 1
            if r["presence"]:
                scenes[r["scene"]]["det"] += 1

    # 失效场景清单
    missed = [r for r in rows if not r["empty"] and not r["presence"]]
    false_alarm = [r for r in rows if r["empty"] and r["presence"]]

    # 输出结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / f"{data_dir.name}_results.json"
    summary = {}
    print("\n" + "=" * 60)
    print("各场景准确率汇总")
    print("=" * 60)
    for scene in sorted(scenes):
        s = scenes[scene]
        if s["total"] == 0:
            continue
        if scene.startswith("S1") or scene.startswith("S2"):
            rate = s["fa"] / s["total"] * 100
            summary[scene] = {"n": s["total"], "误报": s["fa"], "误报率%": round(rate, 1)}
            print(f"  {scene:14s}  误报 {s['fa']}/{s['total']} = {rate:.1f}%")
        else:
            rate = s["det"] / s["total"] * 100
            summary[scene] = {"n": s["total"], "检出": s["det"], "检出率%": round(rate, 1)}
            print(f"  {scene:14s}  检出 {s['det']}/{s['total']} = {rate:.1f}%")

    print("\n" + "=" * 60)
    print(f"失效场景清单（有人漏检 {len(missed)} 段）")
    print("=" * 60)
    if missed:
        for r in missed:
            print(f"  {r['name']:36s} 位置={r['position']:6s} "
                  f"运动帧={r['motion_evidence_frames']:4d} 呼吸帧={r['breath_evidence_frames']:4d}")
    else:
        print("  无漏检")

    print("\n" + "=" * 60)
    print(f"空车误报清单（{len(false_alarm)} 段）")
    print("=" * 60)
    if false_alarm:
        for r in false_alarm:
            print(f"  {r['name']:36s} 运动帧={r['motion_evidence_frames']:4d} 呼吸帧={r['breath_evidence_frames']:4d}")
    else:
        print("  无误报")

    payload = {
        "data_dir": str(data_dir),
        "summary": summary,
        "results": rows,
        "missed": [r["name"] for r in missed],
        "false_alarm": [r["name"] for r in false_alarm],
        "excluded": result.excluded,
    }
    json.dump(payload, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n✓ 结果已写入 {out_json}")

    # 生成可视化
    try:
        from plot_validation import plot_all
        plot_all(payload, OUTPUT_DIR / f"{data_dir.name}_charts")
        print(f"✓ 可视化图片已生成到 {OUTPUT_DIR / (data_dir.name + '_charts')}")
    except ImportError:
        print("  （plot_validation.py 未找到，跳过绘图；可单独运行 plot_validation.py）")


if __name__ == "__main__":
    main()

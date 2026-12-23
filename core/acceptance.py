"""实测验收：留一空车标定 + 逐文件判定 + 门槛核对。

为什么需要它
------------
仓库此前的验证链路是「仿真 → WAV → 回放」闭环，只能证明**前端**没坏；真实座舱
录音从未被系统性地评过。本模块提供一条可复现的验收路径：

1. 对每个录音只做一次特征提取（``collect_frame_stats``），缓存逐判决帧统计；
2. 对每个待测文件，用**其余**空车录音做标定（``build_profile_from_stats``），
   得到 ḡ 阈值与呼吸零分布门 —— 即「留一标定」，避免用被测样本自己标定自己；
3. 用该基线重放检测器，统计是否确认存在、运动/呼吸证据帧数；
4. 按组汇总：有人检出率、空舱误报率、空舱呼吸证据帧占比，并与门槛比较。

门槛默认：检出率 ≥80%、误报率 ≤10%、空舱呼吸证据帧占比 ≤5%。

命令行
------
    python -m core.acceptance \
        --probe /path/probe18k.wav --probe-period 960 --hw-f-max 18000 \
        --group xiaopeng=/path/recordings/1203/xiaopeng \
        --group 18k_high=/path/recordings/1203/18k_high
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import Probe, carrier_bins, read_wav
from .calibration import build_profile_from_stats, collect_frame_stats
from .config import BAND_CHOICES, DetectorConfig, plan_band
from .detector import CPDDetector

DEFAULT_MIN_DETECTION_RATE = 0.80
DEFAULT_MAX_FALSE_ALARM_RATE = 0.10
DEFAULT_MAX_EMPTY_BREATH_RATIO = 0.05
# 判决帧（10 Hz）下限：5 s 窗 30% 的判决至少需要 15 帧，但帧数太少时连一个
# 完整判决窗都凑不齐，presence 在结构上就不可能成立。150 帧 ≈ 15 s 可用数据。
DEFAULT_MIN_DECISION_FRAMES = 150


@dataclass
class FileResult:
    name: str
    path: str
    empty: bool
    presence: bool
    presence_at: float | None
    motion_evidence_frames: int
    breath_evidence_frames: int
    frames: int
    carriers_used: int
    sync_ratio: float
    sync_strict: float
    g_rule: str | None
    dispersion_rule: str | None
    g_level_threshold: float | None
    g_dispersion_threshold: float | None
    calib_files: int
    internal_contaminated: int | None
    below_sync_gate: bool = False


@dataclass
class GroupResult:
    tag: str
    files: list[FileResult] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)

    @property
    def n_empty(self) -> int:
        return sum(1 for f in self.files if f.empty)

    @property
    def n_man(self) -> int:
        return sum(1 for f in self.files if not f.empty)

    @property
    def detected(self) -> int:
        return sum(1 for f in self.files if not f.empty and f.presence)

    @property
    def false_alarms(self) -> int:
        return sum(1 for f in self.files if f.empty and f.presence)

    @property
    def detection_rate(self) -> float:
        return self.detected / max(self.n_man, 1)

    @property
    def false_alarm_rate(self) -> float:
        return self.false_alarms / max(self.n_empty, 1)

    @property
    def accuracy(self) -> float:
        return (self.detected + (self.n_empty - self.false_alarms)) / max(len(self.files), 1)

    @property
    def empty_breath_ratio(self) -> float:
        frames = sum(f.frames for f in self.files if f.empty)
        ev = sum(f.breath_evidence_frames for f in self.files if f.empty)
        return ev / max(frames, 1)

    def passed(
        self,
        min_detection: float = DEFAULT_MIN_DETECTION_RATE,
        max_false_alarm: float = DEFAULT_MAX_FALSE_ALARM_RATE,
        max_empty_breath: float = DEFAULT_MAX_EMPTY_BREATH_RATIO,
    ) -> bool:
        return (
            self.detection_rate >= min_detection
            and self.false_alarm_rate <= max_false_alarm
            and self.empty_breath_ratio <= max_empty_breath
        )


def probe_from_wav(
    path: str | Path,
    period_samples: int = 960,
    hw_f_max: float | None = None,
) -> Probe:
    """用外部探测音 WAV 构造 :class:`Probe`（周期默认 960 采样 = 20 ms）。"""
    x, fs = read_wav(path)
    if x.size < period_samples:
        raise ValueError(f"{Path(path).name}: 长度不足一个周期（{period_samples} 采样）")
    band = plan_band(hw_f_max)
    return Probe(samples=x[:period_samples].copy(), fs=int(fs), kind="external", band=band)


def replay_detector(records: list[dict], profile: dict, cfg: DetectorConfig) -> dict:
    """用给定基线重放检测器，返回判定与证据统计。"""
    det = CPDDetector(cfg, background=profile)
    motion_ev = 0
    breath_ev = 0
    presence_at = None
    for rec in records:
        snap = det.update(rec["t"], rec["motion"], rec["peak"])
        if snap.get("motion_detected"):
            motion_ev += 1
        if snap.get("bpm") is not None:
            breath_ev += 1
        if snap.get("presence") and presence_at is None:
            presence_at = float(rec["t"])
    return {
        "presence": bool(det.presence),
        "presence_at": presence_at,
        "motion_evidence_frames": motion_ev,
        "breath_evidence_frames": breath_ev,
        "frames": len(records),
    }


def extract_group_stats(
    files: list[str],
    probe: Probe,
    carriers: np.ndarray | None = None,
    cfg: DetectorConfig | None = None,
    min_duration_s: float = 10.0,
    min_sync_ratio: float = 9.0,
    min_decision_frames: int = DEFAULT_MIN_DECISION_FRAMES,
    verbose: bool = True,
) -> tuple[dict[str, dict], dict[str, dict], list[str]]:
    """把一组录音逐个跑过前端与流水线，返回 (逐帧统计, meta, 被排除的文件)。

    抽出来是为了让「同一批录音、不同判据参数」的对比只付一次特征提取的代价。
    判决帧不足 ``min_decision_frames`` 的录音会被排除并记入第三个返回值 ——
    它们不是检测失败，而是录音本身撑不起一个 5 s 判决窗。
    """
    from .replay import load_csi

    cfg = cfg or DetectorConfig()
    carriers = carrier_bins(probe) if carriers is None else carriers
    stats_by_name: dict[str, dict] = {}
    meta_by_name: dict[str, dict] = {}
    excluded: list[str] = []
    for path in files:
        name = os.path.basename(path)
        if os.path.getsize(path) < 1024:
            continue
        try:
            amp, times, meta = load_csi(
                path, probe=probe, carriers=carriers, min_match_ratio=min_sync_ratio
            )
        except (RuntimeError, ValueError) as exc:
            if verbose:
                print(f"  [跳过] {name}: {exc}")
            excluded.append(f"{name}（同步失败）")
            continue
        if float(meta.get("duration_s", 0.0)) < min_duration_s:
            if verbose:
                print(f"  [跳过] {name}: 时长 {meta.get('duration_s')} s < {min_duration_s} s")
            excluded.append(f"{name}（时长不足）")
            continue
        b_rms = meta.pop("_band_rms", None)
        a_rms = meta.pop("_audible_rms", None)
        stats = collect_frame_stats(
            amp, times, float(meta["csi_fs"]), cfg, band_rms=b_rms, audible_rms=a_rms
        )
        if stats["frames"] < min_decision_frames:
            if verbose:
                print(f"  [跳过] {name}: 判决帧 {stats['frames']} < {min_decision_frames}")
            excluded.append(f"{name}（判决帧 {stats['frames']}）")
            continue
        stats_by_name[name] = stats
        meta_by_name[name] = meta
    return stats_by_name, meta_by_name, excluded


def evaluate_group(
    tag: str,
    files: list[str],
    probe: Probe,
    carriers: np.ndarray | None = None,
    cfg: DetectorConfig | None = None,
    empty_keyword: str = "empty",
    calib_exclude_keyword: str | None = None,
    min_duration_s: float = 10.0,
    min_sync_ratio: float = 9.0,
    min_decision_frames: int = DEFAULT_MIN_DECISION_FRAMES,
    verbose: bool = True,
    stats: tuple[dict[str, dict], dict[str, dict], list[str]] | None = None,
) -> GroupResult:
    """对一组录音做留一空车标定验收。

    ``min_sync_ratio`` 默认沿用 :func:`core.replay.load_csi` 的 9.0 质检门；
    放宽它只用于**评测**（例如喇叭离麦克风较远、匹配质量 6~8 的录音），
    被放宽而纳入的文件会在结果里带上 ``below_sync_gate`` 标记。
    ``calib_exclude_keyword`` 不为空时（如 ``"noise"``），含该关键词的空车抗干扰录音
    仍按空车统计误报率，但**不进入标定池**，确保抗干扰集为严格盲测。
    ``stats`` 可直接传入 :func:`extract_group_stats` 的结果以复用特征。
    """
    cfg = cfg or DetectorConfig()
    result = GroupResult(tag=tag)

    if stats is None:
        stats_by_name, meta_by_name, excluded = extract_group_stats(
            files, probe, carriers, cfg,
            min_duration_s=min_duration_s, min_sync_ratio=min_sync_ratio,
            min_decision_frames=min_decision_frames, verbose=verbose,
        )
    else:
        stats_by_name, meta_by_name, excluded = stats
    result.excluded = list(excluded)

    empties = [
        n for n in stats_by_name
        if empty_keyword in n and (not calib_exclude_keyword or calib_exclude_keyword not in n.lower())
    ]
    if len(empties) < 2:
        raise ValueError(f"{tag}: 空车录音不足 2 段，无法做留一标定（现有 {len(empties)} 段）")

    for name, stats in stats_by_name.items():
        calib = [stats_by_name[n] for n in empties if n != name]
        profile = build_profile_from_stats(
            calib, cfg=cfg, hw_f_max=probe.band.hw_f_max if probe.band else None,
            write=False,
        )
        verdict = replay_detector(stats["records"], profile, cfg)
        meta = meta_by_name[name]
        wtk_choice = profile.get("whitened_topk")
        choice = profile.get("gbar_operating_point", {})
        g_rule_out = (
            f"zTopK{wtk_choice['k']}:{wtk_choice['rule']}"
            if (cfg.use_whitened_topk and wtk_choice is not None)
            else choice.get("g_rule")
        )
        g_thr_out = (
            wtk_choice["threshold"]
            if (cfg.use_whitened_topk and wtk_choice is not None)
            else profile.get("g_level_threshold")
        )
        result.files.append(FileResult(
            name=name,
            path=files[[os.path.basename(f) for f in files].index(name)],
            empty=empty_keyword in name,
            presence=verdict["presence"],
            presence_at=verdict["presence_at"],
            motion_evidence_frames=verdict["motion_evidence_frames"],
            breath_evidence_frames=verdict["breath_evidence_frames"],
            frames=verdict["frames"],
            carriers_used=int(stats["carriers_used"]),
            sync_ratio=float(meta["sync"]["match_ratio"]),
            sync_strict=float(meta["sync"].get("strict_ratio", 0.0)),
            g_rule=g_rule_out,
            dispersion_rule=choice.get("dispersion_rule"),
            g_level_threshold=g_thr_out,
            g_dispersion_threshold=profile.get("g_dispersion_threshold"),
            calib_files=len(calib),
            internal_contaminated=choice.get("internal_contaminated"),
            below_sync_gate=float(meta["sync"]["match_ratio"]) < 9.0,
        ))
    return result


def format_group(res: GroupResult, show_files: bool = True) -> str:
    lines = [f"【{res.tag}】 空舱 {res.n_empty} / 有人 {res.n_man}"]
    if show_files:
        lines.append(f"  {'文件':38s} {'真值':>5s} {'判定':>6s} {'运动帧':>7s} {'呼吸帧':>7s} "
                     f"{'ḡ规则':>10s} {'离散规则':>10s}")
        for f in sorted(res.files, key=lambda x: (not x.empty, x.name)):
            truth = "空舱" if f.empty else "有人"
            pred = "有人" if f.presence else "空舱"
            ok = "✓" if (f.presence != f.empty) else "✗"
            lines.append(
                f"  {f.name:38s} {truth:>5s} {pred:>6s}{ok} {f.motion_evidence_frames:7d} "
                f"{f.breath_evidence_frames:7d} {str(f.g_rule):>10s} {str(f.dispersion_rule):>10s}"
            )
    lines.append(
        f"  检出 {res.detected}/{res.n_man} ({res.detection_rate*100:.1f}%)  "
        f"误报 {res.false_alarms}/{res.n_empty} ({res.false_alarm_rate*100:.1f}%)  "
        f"准确率 {res.accuracy*100:.1f}%  空舱呼吸证据帧占比 {res.empty_breath_ratio*100:.2f}%"
    )
    below = [f.name for f in res.files if f.below_sync_gate]
    if below:
        lines.append(f"  注意：{len(below)} 个文件匹配质量 <9（质检门会拒绝，仅评测纳入）")
    if res.excluded:
        lines.append(f"  已排除 {len(res.excluded)} 个录音（数据不足，不计入检出/误报）："
                     + "、".join(res.excluded))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="实测录音留一空车标定验收")
    parser.add_argument("--probe", required=True, help="探测音 WAV（录音时播放的那个）")
    parser.add_argument("--probe-period", type=int, default=960, help="探测周期采样数（默认 960）")
    parser.add_argument("--hw-f-max", type=float, choices=BAND_CHOICES, default=None,
                        help="硬件 -3 dB 上限；决定载波频带")
    parser.add_argument("--group", action="append", required=True,
                        metavar="TAG=DIR", help="一组录音目录（可重复）")
    parser.add_argument("--empty-keyword", default="empty", help="空舱文件名关键字")
    parser.add_argument("--min-duration", type=float, default=10.0, help="最短有效时长（秒）")
    parser.add_argument("--min-sync-ratio", type=float, default=9.0,
                        help="帧同步匹配质量下限（默认 9.0，与质检门一致；放宽仅用于评测）")
    parser.add_argument("--min-frames", type=int, default=DEFAULT_MIN_DECISION_FRAMES,
                        help="判决帧下限（默认 150 ≈ 15 s 可用数据）")
    parser.add_argument("--min-detection", type=float, default=DEFAULT_MIN_DETECTION_RATE)
    parser.add_argument("--max-false-alarm", type=float, default=DEFAULT_MAX_FALSE_ALARM_RATE)
    parser.add_argument("--max-empty-breath", type=float, default=DEFAULT_MAX_EMPTY_BREATH_RATIO)
    parser.add_argument("--frame-fraction-limit", type=float, default=None,
                        help="覆盖标定内部留一的超阈帧占比上限")
    parser.add_argument("--contaminated-divisor", type=int, default=None,
                        help="覆盖允许污染标定文件数 = 标定文件数 // N")
    parser.add_argument("--null-quantile", type=float, default=None,
                        help="覆盖呼吸零分布分位数（1.0 = 取空车最大值）")
    parser.add_argument("--json", help="把逐文件结果写入该 JSON 文件")
    parser.add_argument("--no-files", action="store_true", help="不打印逐文件明细")
    args = parser.parse_args(argv)

    probe = probe_from_wav(args.probe, args.probe_period, args.hw_f_max)
    cfg = DetectorConfig()
    if args.frame_fraction_limit is not None:
        cfg.calib_frame_fraction_limit = args.frame_fraction_limit
    if args.contaminated_divisor is not None:
        cfg.calib_contaminated_divisor = args.contaminated_divisor
    if args.null_quantile is not None:
        cfg.breath_null_quantile = args.null_quantile
    print(f"探测音: {args.probe}  周期 {probe.length} 采样  CSI {probe.csi_fs:.1f} Hz")
    print(f"载波带: {probe.band.describe() if probe.band else '默认'}")

    all_ok = True
    payload: dict[str, list[dict]] = {}
    for spec in args.group:
        if "=" not in spec:
            parser.error(f"--group 需要 TAG=DIR 形式：{spec}")
        tag, d = spec.split("=", 1)
        files = sorted(glob.glob(os.path.join(d, "**", "*.wav"), recursive=True))
        if not files:
            print(f"[错误] {tag}: {d} 下没有 wav")
            all_ok = False
            continue
        res = evaluate_group(tag, files, probe, cfg=cfg,
                             empty_keyword=args.empty_keyword,
                             min_duration_s=args.min_duration,
                             min_sync_ratio=args.min_sync_ratio,
                             min_decision_frames=args.min_frames)
        print()
        print(format_group(res, show_files=not args.no_files))
        ok = res.passed(args.min_detection, args.max_false_alarm, args.max_empty_breath)
        all_ok &= ok
        print(f"  门槛（检出≥{args.min_detection*100:.0f}% 误报≤{args.max_false_alarm*100:.0f}% "
              f"空舱呼吸帧≤{args.max_empty_breath*100:.0f}%）: {'通过' if ok else '未通过'}")
        payload[tag] = [f.__dict__ for f in res.files]

    if args.json:
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n逐文件结果已写入 {args.json}")
    print(f"\n总体: {'全部通过' if all_ok else '存在未通过项'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

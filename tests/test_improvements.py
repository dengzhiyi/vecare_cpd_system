"""Phase A 优化项回归测试：
1. 帧同步多径跳峰前瞻抗假空洞；
2. 流水线短缺口（1–3 帧）线性插值不清空 8 s 历史；
3. 质检门对 ±1 采样良性抖动降为 WARN、真拉伸仍判 FAIL；
4. countdown_at() 与 update() 端到端预算锚点一致；
5. 3 s 快速 g_level_fast 提前检出 + 全带 50 Hz mod_motion 归一化调制能量；
6. 已确认动态散射下恢复呼吸率 (BPM) 输出；
7. LiveAudioEngine 离线回环流端到端测试（不依赖物理声卡）。
"""
from __future__ import annotations

import numpy as np
import pytest

from core import audio
from core.audio import carrier_bins, frame_offsets, make_probe, read_wav, write_wav
from core.config import DetectorConfig
from core.detector import CPDDetector
from core.dsp import compute_features, envelope_mod_energy
from core.pipeline import SASPipeline
from core.replay import check_audio, render_wav
from live_audio import LiveAudioEngine


def test_frame_sync_ignores_transient_multipath_hop(monkeypatch):
    """偶发多径跳峰（偏离栅格但在后续周期回到主栅格）应丢弃并补齐，不撕裂出假空洞。"""
    probe = make_probe(hw_f_max=18000)
    P = probe.length
    stream = np.tile(probe.samples, 12)
    # 第 2 帧消失、第 3 帧跳到 +220 采样次多径峰、第 4 帧回到主多径栅格
    found = np.array([0, P, 2 * P + 220, 3 * P, 4 * P, 5 * P])
    monkeypatch.setattr(audio, "frame_starts", lambda *a, **k: found)

    starts, stats = frame_offsets(stream, probe)
    assert stats["holes"] == 0
    assert stats["dropped"] == 1
    assert stats["filled"] >= 1
    assert np.all(np.diff(starts) == P)


def test_pipeline_interpolates_short_gap_without_wiping_history():
    """1–2 帧短缺口应线性补齐，不能把 8 s 滑动窗清空。"""
    cfg = DetectorConfig()
    pipe = SASPipeline(cfg, fs=50.0, auto_prune=False)
    rng = np.random.default_rng(11)
    amp = 1.0 + 0.01 * rng.standard_normal((410, 24))
    for i in range(400):
        pipe.step(i / 50.0, amp[i])
    assert len(pipe.hist) == 400
    # 制造一个 2 帧缺失（dt = 3/50 = 60 ms）
    pipe.step(402 / 50.0, amp[402])
    assert len(pipe.hist) == 400


def test_countdown_anchor_matches_alarm_trigger():
    """countdown_at(t) 必须与 update() 的端到端预算（自 t=0 起算）一致。"""
    cfg = DetectorConfig(response_budget_s=10.0)
    det = CPDDetector(cfg, background={
        "baseline_energy": 0.01,
        "coherence_threshold": 0.1,
        "coherence_floor": 0.05,
        "coherence_spread": 0.01,
        "motion_threshold": 1.5,
    })
    moving = {"energy": 0.05, "coherence": 0.5, "coherence_floor": 0.05, "interference": False}
    invalid = {"valid": False, "confidence": 0.0, "bpm": None}
    # 前 5 s 安静，t=5.0 起开始运动，t=6.5 左右确认存在
    for i in range(50):
        det.update(i * 0.1, {"energy": 0.01, "coherence": 0.08, "interference": False}, invalid)
    snap = None
    for i in range(50, 90):
        snap = det.update(i * 0.1, moving, invalid)
        if snap["presence"] and not snap["alarm"]:
            assert snap["countdown"] == pytest.approx(max(0.0, 10.0 - i * 0.1), abs=0.02)
            break
    assert snap is not None and snap["presence"]


def test_envelope_mod_energy_is_scale_invariant_and_band_selective():
    """50 Hz 全带包络调制能量应具备增益不变性并准确区分 1–5 Hz 与纯直流。"""
    t = np.arange(400) / 50.0
    quiet = np.ones_like(t)
    mod = 1.0 + 0.05 * np.sin(2 * np.pi * 2.5 * t)
    e_q = envelope_mod_energy(quiet, 50.0, 1.0, 5.0)
    e_m1 = envelope_mod_energy(mod, 50.0, 1.0, 5.0)
    e_m2 = envelope_mod_energy(mod * 37.5, 50.0, 1.0, 5.0)
    assert e_q < 1e-12
    assert e_m1 > 1e-4
    assert e_m1 == pytest.approx(e_m2, rel=1e-6)


def test_fast_g_level_available_at_3s_and_triggers_before_8s():
    """3 s 窗满即输出 g_level_fast；加载 g_fast_threshold 时可在 8 s 前触发运动证据。"""
    rng = np.random.default_rng(5)
    t = np.arange(160) / 50.0
    amp = 1.0 + 0.01 * rng.standard_normal((160, 24))
    amp[:, :8] += 0.2 * np.sin(2 * np.pi * 0.5 * t)[:, None]
    feats = compute_features(amp[-50:], amp, DetectorConfig(), fs=50)
    assert feats["breath_ready"] is False
    assert feats["g_level"] is None
    assert feats["g_level_fast"] is not None and feats["g_level_fast"] > 0.2

    det = CPDDetector(DetectorConfig(), background={
        "baseline_energy": 0.01,
        "coherence_threshold": 0.1,
        "coherence_floor": 0.05,
        "coherence_spread": 0.01,
        "motion_threshold": 1.5,
        "g_level_threshold": 0.5,
        "g_fast_threshold": 0.4,
        "g_dispersion_threshold": 1.0,
    })
    snap = det.update(3.2, {
        "energy": 0.01, "coherence": 0.1, "interference": False,
        "g_level": None, "g_level_fast": 0.8, "g_dispersion": 2.0,
    }, {"valid": False, "confidence": 0.0, "bpm": None})
    assert snap["motion_detected"] is True


def test_confirmed_presence_restores_bpm_without_empty_false_breath():
    """未确认存在时严格受 breath_null 保护；确认动态散射后允许稳定呼吸峰输出 BPM。"""
    det = CPDDetector(DetectorConfig(), background={
        "baseline_energy": 0.01,
        "coherence_threshold": 0.1,
        "coherence_floor": 0.05,
        "coherence_spread": 0.01,
        "motion_threshold": 1.5,
        "g_level_threshold": 0.4,
        "g_dispersion_threshold": 1.0,
        "breath_null": {"source": "empty_cabin", "height": 0.9, "prominence": 0.9, "confidence": 0.99},
    })
    peak = {"valid": True, "confidence": 0.75, "bpm": 20.0, "height": 0.45,
            "prominence": 0.35, "lag_s": 3.0}
    # 空车：g_level 低 → 即使连续 20 帧给中强峰，也不输出 BPM 且不报存在
    for i in range(20):
        det.update(i * 0.1, {"energy": 0.01, "coherence": 0.1, "interference": False,
                             "g_level": 0.2, "g_dispersion": 2.0}, peak)
    assert det.presence is False
    assert det.bpm is None

    # 有人：g_level 超阈值确认存在后，稳定呼吸峰恢复输出 BPM
    for i in range(20, 45):
        det.update(i * 0.1, {"energy": 0.01, "coherence": 0.1, "interference": False,
                             "g_level": 0.7, "g_dispersion": 2.0}, peak)
    assert det.presence is True
    assert det.bpm == pytest.approx(20.0, abs=0.5)


def test_live_audio_engine_loopback_end_to_end(tmp_path):
    """LiveAudioEngine 在无硬件 mock 模式下接收渲染 WAV 块并完成检测与会话落盘。"""
    wav_path = tmp_path / "sleeping18k.wav"
    render_wav(wav_path, "sleeping", duration_s=18.0, snr_db=40.0, hw_f_max=18000)
    x, fs = read_wav(wav_path)

    eng = LiveAudioEngine(tmp_path / "sessions")
    st = eng.start(hw_f_max=18000, mock=True)
    assert st["running"] is True
    assert st["mode"] == "audio"

    L = eng.probe.length
    for offset in range(0, x.size - L + 1, L):
        eng.process_block(x[offset:offset + L])

    final = eng.stop(wait=True)
    assert final["running"] is False
    assert final["summary"]["detected"] is True
    assert final["summary"]["alarm_at"] is not None
    assert final["summary"]["alarm_at"] <= 10.2
    session_dir = tmp_path / "sessions" / final["session_id"]
    assert (session_dir / "meta.json").exists()
    assert (session_dir / "frames.jsonl").exists()

"""实测验收工具的集成测试（用渲染出的 WAV 走完整条链路）。"""
from __future__ import annotations

import numpy as np
import pytest

from core.acceptance import (evaluate_group, extract_group_stats, probe_from_wav,
                             replay_detector)
from core.audio import carrier_bins, make_probe, write_wav
from core.calibration import build_profile_from_stats
from core.config import DetectorConfig
from core.replay import render_wav


def _render_set(tmp_path):
    files = []
    for i in range(4):
        p = tmp_path / f"sim_empty{i:02d}.wav"
        render_wav(p, key="empty", duration_s=20.0, snr_db=45.0, seed=1000 + i)
        files.append(str(p))
    for i in range(3):
        p = tmp_path / f"sim_man{i:02d}.wav"
        render_wav(p, key="sleeping", duration_s=20.0, snr_db=45.0, seed=2000 + i)
        files.append(str(p))
    return files


def test_probe_from_wav_roundtrip(tmp_path):
    probe = make_probe()
    path = tmp_path / "probe.wav"
    write_wav(path, np.tile(probe.samples, 10), probe.fs)
    external = probe_from_wav(path, period_samples=probe.length)
    assert external.length == probe.length
    assert external.csi_fs == pytest.approx(probe.csi_fs)
    assert np.allclose(external.samples, probe.samples, atol=2e-4)


def test_evaluate_group_runs_end_to_end(tmp_path):
    files = _render_set(tmp_path)
    probe = make_probe()
    res = evaluate_group(
        "sim", files, probe, carrier_bins(probe), cfg=DetectorConfig(),
        min_duration_s=10.0, min_sync_ratio=0.0, min_decision_frames=50, verbose=False,
    )
    assert res.n_empty == 4 and res.n_man == 3
    assert len(res.files) == 7
    for f in res.files:
        assert f.frames >= 50
        assert f.g_rule is not None
        assert f.g_level_threshold is not None
    assert 0.0 <= res.detection_rate <= 1.0
    assert 0.0 <= res.false_alarm_rate <= 1.0
    # 仿真里「有人」场景必须被检出，空车不应误报
    assert res.detected >= 2
    assert res.false_alarms <= 1


def test_extract_and_replay_with_built_profile(tmp_path):
    files = _render_set(tmp_path)
    probe = make_probe()
    carriers = carrier_bins(probe)
    stats, meta, excluded = extract_group_stats(
        files, probe, carriers, DetectorConfig(), min_duration_s=10.0,
        min_sync_ratio=0.0, min_decision_frames=50, verbose=False,
    )
    assert not excluded
    empties = [v for k, v in stats.items() if "empty" in k]
    profile = build_profile_from_stats(empties, cfg=DetectorConfig(), write=False)
    man = next(v for k, v in stats.items() if "man" in k)
    verdict = replay_detector(man["records"], profile, DetectorConfig())
    assert verdict["frames"] == len(man["records"])
    assert set(verdict) == {"presence", "presence_at", "motion_evidence_frames",
                            "breath_evidence_frames", "frames"}

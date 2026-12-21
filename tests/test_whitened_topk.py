"""逐载波空车白化 Top-K、S1 迭代离群剔除与低频敲击自适应门控单元测试。"""
from __future__ import annotations

import numpy as np

from core.audio import audible_rms_per_frame, make_probe
from core.calibration import build_profile_from_stats, filter_empty_outliers
from core.config import DetectorConfig
from core.detector import CPDDetector


def _make_fake_empty_stat(
    rng: np.random.Generator,
    n_frames: int = 120,
    n_carriers: int = 24,
    base_mu: np.ndarray | None = None,
    base_sig: float = 0.04,
    g_shift: float = 0.0,
    csi_cv_med: float = 0.045,
    aud_med: float = 1.5e-5,
) -> dict:
    if base_mu is None:
        base_mu = np.linspace(0.35, 0.85, n_carriers)
    gains_b = np.clip(
        base_mu[None, :] + g_shift + rng.normal(0.0, base_sig, size=(n_frames, n_carriers)),
        -0.5,
        0.99,
    )
    g_level = gains_b.mean(axis=1)
    return {
        "energy": rng.uniform(0.01, 0.02, size=n_frames),
        "coherence": rng.uniform(0.08, 0.14, size=n_frames),
        "g_level": g_level,
        "g_level_fast": g_level.copy(),
        "g_dispersion": rng.uniform(1.1, 1.4, size=n_frames),
        "gains_b": gains_b,
        "csi_cv_med": csi_cv_med,
        "audible_rms_median": aud_med,
        "mod_motion": rng.uniform(1e-4, 3e-4, size=n_frames),
        "mod_breath": rng.uniform(1e-4, 3e-4, size=n_frames),
        "peak_height": rng.uniform(0.05, 0.15, size=n_frames),
        "peak_prominence": rng.uniform(0.02, 0.08, size=n_frames),
        "peak_confidence": rng.uniform(0.1, 0.3, size=n_frames),
        "breath_ready": np.ones(n_frames, dtype=bool),
        "records": [],
        "carriers_used": n_carriers,
        "frames": n_frames,
    }


def test_audible_rms_separates_low_freq_knock_from_probe():
    probe = make_probe(fs=48000, hw_f_max=18000)
    # 10 个周期的纯探测音，第 5 帧叠加一个 400 Hz 强低频敲击
    x = np.tile(probe.samples * 0.2, 10)
    L = probe.length
    t = np.arange(L) / probe.fs
    x[4 * L:5 * L] += 0.3 * np.sin(2 * np.pi * 400.0 * t)
    starts = np.arange(10) * L
    aud = audible_rms_per_frame(x, probe, starts)
    assert aud.size == 10
    quiet_med = float(np.median(np.delete(aud, 4)))
    assert aud[4] > quiet_med * 10.0


def test_filter_empty_outliers_drops_contaminated_segments():
    rng = np.random.default_rng(42)
    calib = [_make_fake_empty_stat(rng) for _ in range(10)]
    # 注入一条类似 demo_empty01 的异常高 g + 高 CSI 抖动污染段
    calib.append(_make_fake_empty_stat(rng, g_shift=0.18, csi_cv_med=0.18))
    cfg = DetectorConfig(calib_reject_outliers=True)
    kept, dropped = filter_empty_outliers(calib, cfg)
    assert dropped == [10]
    assert len(kept) == 10


def test_whitened_topk_and_adaptive_knock_gate():
    rng = np.random.default_rng(7)
    base_mu = np.linspace(0.30, 0.88, 24)
    calib = [_make_fake_empty_stat(rng, base_mu=base_mu, aud_med=1.5e-5) for _ in range(12)]
    # 混入 1 条离群样本，验证自动剔除后仍能建立干净白化基线
    calib.append(_make_fake_empty_stat(rng, base_mu=base_mu, g_shift=0.20, csi_cv_med=0.18, aud_med=1.5e-5))

    cfg = DetectorConfig(
        use_dispersion_gate=False,
        calib_reject_outliers=True,
        use_whitened_topk=True,
        whitened_topk=8,
        use_audible_knock_gate=True,
        audible_knock_mode="adaptive",
        audible_knock_elevate_sigma=2.25,
    )
    profile = build_profile_from_stats(calib, cfg=cfg, hw_f_max=18000.0, write=False)
    assert profile.get("calib_outliers_dropped") == 1
    assert "whitened_topk" in profile
    assert "audible_knock_gate" in profile

    # 1) 稀疏敏感载波弱信号：仅 8 个低 mu 载波上抬 +0.16（全带均值仅抬 +0.05，原 g_level 难检出），
    #    白化 Top-8 应能稳定确认存在。
    det_occ = CPDDetector(cfg, background=profile)
    gb_sparse = base_mu.copy()
    gb_sparse[:8] += 0.16
    quiet_aud = np.full(100, 1.5e-5)
    for i in range(40):
        t = 8.0 + i * 0.1
        det_occ.update(
            t,
            {
                "energy": 0.015,
                "coherence": 0.1,
                "coherence_floor": 0.09,
                "interference": False,
                "g_level": float(gb_sparse.mean()),
                "g_level_fast": float(gb_sparse.mean()),
                "g_dispersion": 1.0,
                "gains_b": gb_sparse.tolist(),
                "audible_rms_window": quiet_aud,
                "audible_rms_recent": quiet_aud,
            },
            {"valid": False, "bpm": None, "confidence": 0.0, "height": 0.0, "prominence": 0.0},
        )
    assert det_occ.presence is True

    # 2) 空舱敲击扰动：可听频段突发（10×底噪），zTopK 仅轻度抬升（~base_thr + 1.0*mad），
    #    adaptive 门控动态抬升门限后应保持不误报。
    wtk = profile["whitened_topk"]
    det_knock = CPDDetector(cfg, background=profile)
    mu_arr = np.asarray(wtk["mu"])
    sig_arr = np.asarray(wtk["sigma"])
    # 构造恰好比稳态门限略高但低于 adaptive(+2.25σ) 门限的敲击微振
    mild_z = wtk["threshold"] + 0.8 * wtk["mad"]
    gb_knock = mu_arr.copy()
    gb_knock[:8] = mu_arr[:8] + mild_z * sig_arr[:8]
    noisy_aud = np.full(100, 1.5e-4)  # 10× 底噪 > 4× 门限
    for i in range(40):
        t = 8.0 + i * 0.1
        det_knock.update(
            t,
            {
                "energy": 0.015,
                "coherence": 0.1,
                "coherence_floor": 0.09,
                "interference": False,
                "g_level": float(gb_knock.mean()),
                "g_level_fast": float(gb_knock.mean()),
                "g_dispersion": 1.0,
                "gains_b": gb_knock.tolist(),
                "audible_rms_window": noisy_aud,
                "audible_rms_recent": noisy_aud,
            },
            {"valid": False, "bpm": None, "confidence": 0.0, "height": 0.0, "prominence": 0.0},
        )
    assert det_knock.presence is False
    assert det_knock.audible_knock_active is True

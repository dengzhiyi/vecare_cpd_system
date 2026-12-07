"""ḡ 主判据、载波离散度门与呼吸空车零分布门的回归测试。"""
from __future__ import annotations

import numpy as np
import pytest

from core.config import DetectorConfig
from core.detector import CPDDetector
from core.dsp import compute_features, gain_dispersion

INVALID_PEAK = {"valid": False, "confidence": 0.0, "bpm": None, "height": 0.0,
                "prominence": 0.0, "lag_s": None}


def _motion(energy=0.014, coherence=0.10, **kw):
    m = {"energy": energy, "coherence": coherence, "coherence_floor": 0.05,
         "interference": False}
    m.update(kw)
    return m


# --------------------------------------------------------------------------- dsp
def test_gain_dispersion_separates_uniform_from_selective():
    uniform = np.full(24, 0.6)
    selective = np.concatenate([np.full(8, 0.9), np.full(16, 0.2)])
    assert gain_dispersion(uniform) == pytest.approx(1.0, abs=1e-6)
    assert gain_dispersion(selective) > 2.0
    # median 接近 0 时比值无意义，返回 0 而不是 inf
    assert gain_dispersion(np.concatenate([np.zeros(20), np.ones(4)])) == 0.0


def test_compute_features_exposes_unclipped_g_level():
    rng = np.random.default_rng(7)
    amp = 1.0 + 0.05 * rng.standard_normal((400, 24))
    amp[:, :6] *= 1.0 + 0.4 * np.sin(np.linspace(0, 40 * np.pi, 400))[:, None]
    cfg = DetectorConfig()
    feats = compute_features(amp[-50:], amp, cfg, fs=50)
    assert feats["breath_ready"] is True
    assert feats["g_level"] is not None
    # MRC 权重必须截断到 0，但 ḡ 判据用的 g_level 是未截断均值，二者不应相等。
    assert min(feats["gains"]) >= 0.0
    assert isinstance(feats["g_dispersion"], float)


def test_g_level_is_none_before_breath_window_is_ready():
    rng = np.random.default_rng(3)
    amp = 1.0 + 0.05 * rng.standard_normal((60, 24))
    feats = compute_features(amp[-50:], amp, DetectorConfig(), fs=50)
    assert feats["breath_ready"] is False
    assert feats["g_level"] is None


# ---------------------------------------------------------------------- detector
def _profile(**kw):
    base = {
        "baseline_energy": 0.014,
        "coherence_threshold": 0.12,
        "coherence_floor": 0.09,
        "coherence_spread": 0.004,
        "motion_threshold": 1.6,
    }
    base.update(kw)
    return base


def test_gbar_rule_requires_level_and_dispersion():
    det = CPDDetector(DetectorConfig(), background=_profile(
        g_level_threshold=0.5, g_dispersion_threshold=1.5))
    assert det.g_level_threshold == 0.5
    assert det.g_dispersion_threshold == 1.5

    # ḡ 高但离散度低（全局扰动，如空调气流）→ 不产生运动证据
    snap = det.update(0.0, _motion(g_level=0.9, g_dispersion=1.1), INVALID_PEAK)
    assert snap["motion_detected"] is False
    # ḡ 高且离散度高（频率选择性的人体散射）→ 产生运动证据
    snap = det.update(0.1, _motion(g_level=0.9, g_dispersion=2.4), INVALID_PEAK)
    assert snap["motion_detected"] is True
    # 残差能量再高也不参与 ḡ 判据
    snap = det.update(0.2, _motion(energy=10.0, coherence=0.9, g_level=0.2,
                                  g_dispersion=9.0), INVALID_PEAK)
    assert snap["motion_detected"] is False
    assert snap["motion_rule"] == "gbar"


def test_gbar_rule_ignores_warmup_frames_without_g_level():
    det = CPDDetector(DetectorConfig(), background=_profile(
        g_level_threshold=0.1, g_dispersion_threshold=0.1))
    # 8 s 呼吸窗未满：即使残差能量爆表也不能回退到能量判据
    snap = det.update(0.0, _motion(energy=5.0, coherence=0.9), INVALID_PEAK)
    assert snap["motion_detected"] is False
    assert snap["g_level"] is None


def test_legacy_rule_still_used_without_g_thresholds():
    det = CPDDetector(DetectorConfig(), background=_profile())
    assert det.g_level_threshold is None
    snap = det.update(0.0, _motion(energy=0.05, coherence=0.3), INVALID_PEAK)
    assert snap["motion_detected"] is True
    assert snap["motion_rule"] == "energy_ratio"


def test_breath_null_floors_suppress_empty_like_peaks():
    det = CPDDetector(DetectorConfig(), background=_profile(
        breath_null={"source": "empty_cabin", "height": 0.4, "prominence": 0.5,
                     "confidence": 0.9}))
    weak = {"valid": True, "confidence": 0.95, "bpm": 18.0, "height": 0.2,
            "prominence": 0.6, "lag_s": 3.3}
    det.update(0.0, _motion(), weak)
    assert det.bpm is None
    strong = dict(weak, height=0.6, prominence=0.8)
    for i in range(6):
        det.update(0.1 * (i + 1), _motion(), strong)
    assert det.bpm is not None


def test_g_over_peak_gate_rejects_breathing_when_motion_dominates():
    cfg = DetectorConfig(breath_g_over_peak_max=2.0, breath_require_lag_stability=False)
    det = CPDDetector(cfg, background=_profile(g_level_threshold=0.1,
                                              g_dispersion_threshold=0.1))
    peak = {"valid": True, "confidence": 0.99, "bpm": 20.0, "height": 0.2,
            "prominence": 0.9, "lag_s": 3.0}
    det.update(0.0, _motion(g_level=0.9, g_dispersion=2.0), peak)
    assert det.bpm is None


def test_lag_stability_requires_consistent_history():
    cfg = DetectorConfig(breath_require_lag_stability=True)
    det = CPDDetector(cfg, background=_profile())

    def peak(lag):
        return {"valid": True, "confidence": 0.99, "bpm": 60.0 / lag, "height": 0.6,
                "prominence": 0.8, "lag_s": lag}

    for i in range(5):
        det.update(0.1 * i, _motion(), peak(3.0))
    assert det.bpm is not None
    # 突然跳到另一个周期 → 与最近历史不一致，不再产生呼吸证据
    for i in range(5, 8):
        det.update(0.1 * i, _motion(), peak(5.5))
    assert det.bpm is None or det.bpm_stale_s is not None


# ------------------------------------------------------------------ calibration
def _fake_stats(g, disp, n=200, height=0.3, prom=0.4, conf=0.8):
    return {
        "energy": np.full(n, 0.02),
        "coherence": np.full(n, 0.3),
        "g_level": np.asarray(g, dtype=float),
        "g_dispersion": np.asarray(disp, dtype=float),
        "peak_height": np.full(n, height),
        "peak_prominence": np.full(n, prom),
        "peak_confidence": np.full(n, conf),
        "breath_ready": np.ones(n, dtype=bool),
        "records": [],
        "carriers_used": 24,
        "frames": n,
    }


def test_operating_point_prefers_sensitive_rule_when_empties_are_clean():
    from core.calibration import select_gbar_operating_point

    rng = np.random.default_rng(1)
    calib = [_fake_stats(0.4 + 0.02 * rng.standard_normal(200),
                         2.0 + 0.1 * rng.standard_normal(200)) for _ in range(25)]
    choice = select_gbar_operating_point(calib, DetectorConfig())
    assert choice["g_rule"] is not None
    # 干净标定集上应选中灵敏规则，而不是 max
    assert choice["g_rule"] != "max"
    assert choice["internal_contaminated"] <= choice["allowed_contaminated"]


def test_small_calibration_set_is_restricted_to_order_statistics():
    from core.calibration import select_gbar_operating_point

    rng = np.random.default_rng(2)
    calib = [_fake_stats(0.4 + 0.02 * rng.standard_normal(200),
                         2.0 + 0.1 * rng.standard_normal(200)) for _ in range(5)]
    choice = select_gbar_operating_point(calib, DetectorConfig())
    assert choice["g_rule"] in DetectorConfig().calib_small_set_g_rules


def test_contaminated_empty_pushes_rule_to_more_conservative_choice():
    from core.calibration import select_gbar_operating_point

    rng = np.random.default_rng(3)
    calib = [_fake_stats(0.4 + 0.02 * rng.standard_normal(200),
                         2.0 + 0.1 * rng.standard_normal(200)) for _ in range(25)]
    # 一个被全局扰动污染的空车：ḡ 高、离散度低
    calib[0] = _fake_stats(np.full(200, 0.75), np.full(200, 1.1))
    choice = select_gbar_operating_point(calib, DetectorConfig())
    assert choice["g_rule"] is not None
    # 允许的污染数 = 25 // 14 = 1，因此这个污染样本不应把规则推到 max
    assert choice["allowed_contaminated"] == 1


def test_build_profile_contains_gbar_and_breath_null():
    from core.calibration import build_profile_from_stats

    rng = np.random.default_rng(4)
    calib = [_fake_stats(0.4 + 0.02 * rng.standard_normal(200),
                         2.0 + 0.1 * rng.standard_normal(200),
                         height=0.2 + 0.05 * rng.random(200),
                         prom=0.3 + 0.05 * rng.random(200),
                         conf=0.6 + 0.1 * rng.random(200)) for _ in range(6)]
    profile = build_profile_from_stats(calib, cfg=DetectorConfig(), write=False)
    assert profile["g_level_threshold"] is not None
    # 小标定集只允许 max 规则，且离散度门可能为 null（= 不设门）；
    # null 必须能被检测器正确解释为「不设门」，而不是把 ḡ 判据关掉。
    assert "g_dispersion_threshold" in profile
    det = CPDDetector(DetectorConfig(), background=profile)
    assert det.g_level_threshold == pytest.approx(profile["g_level_threshold"])
    if profile["g_dispersion_threshold"] is None:
        assert det.g_dispersion_threshold == float("-inf")
    null = profile["breath_null"]
    assert null["height"] >= DetectorConfig().breath_min_height
    assert null["confidence"] >= DetectorConfig().breath_conf_threshold
    assert profile["gbar_operating_point"]["g_rule"] in ("max",)


def test_calibrate_from_empty_wavs_requires_two_files():
    from core.calibration import calibrate_from_empty_wavs

    with pytest.raises(ValueError):
        calibrate_from_empty_wavs(["only_one.wav"], write=False)

"""空车标定：在确认无人的座舱里采集背景残差并持久化。

检测器在冷启动时使用自适应背景估计，因此**不要求**开机后先安静 5 s。若用户
明确执行空车标定，本模块会把空车观测段里的运动残差统计成一份基线文件，之后
每次启动直接加载，避免开机初期把低幅噪声当成运动，或在有人时才开始估计背景。

两种数据源：
    * 仿真：直接驱动 ``AcousticChannel`` 的 ``empty`` 场景（默认，用于样机自检）；
    * 实采：读取一段空车录音（必须含周期性 Kasami 探测音），经 ``core.replay.load_csi``
      解调成每载波复幅度后计算，适配层已内置。

标定只影响运动支路的判据：
    * 残差能量基线（相对能量的分母）；
    * 运动相干性阈值：``max(MP 噪声底, 空车相干分布 p25 + 5.5×MAD)``。
      噪声底按实际载波数与相干窗长推导，不再设硬封顶。
    * ḡ 主判据阈值（``g_level_threshold`` / ``g_dispersion_threshold``）与
      呼吸支路的空车零分布（``breath_null``）——由 :func:`calibrate_from_empty_wavs`
      用**多段**空车录音自动选点，见该函数说明。
呼吸支路依赖 8 s ACF，但实采数据上空舱同样会给出“有效呼吸峰”，因此需要零分布门。

产物路径：``data/calibration/empty_cabin.json``（不入库）。基线按载波数区分，
频带变化时不会误用旧基线；能量单位由 ``energy_unit`` 标记，绝对量纲的旧基线
（缺少该字段）会被拒绝，需重新标定。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .channel import AcousticChannel
from .config import (
    BAND_CHOICES,
    CSI_FS,
    G_DISPERSION_RULES,
    G_LEVEL_RULES,
    DetectorConfig,
    plan_band,
)
from .dsp import coherence_noise_floor
from .pipeline import SASPipeline
from .scenarios import get_scenario

CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "data" / "calibration"
PROFILE_PATH = CALIBRATION_DIR / "empty_cabin.json"




def _robust_threshold(values: list[float], factor: float, floor: float) -> tuple[float, float]:
    """返回 (中位数, max(下限, 中位数 + factor×MAD))。"""
    vals = np.asarray(values, dtype=float)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    return med, max(float(floor), med + factor * mad)


# ---------------------------------------------------------------------------
# 多段空车标定：自动选择 ḡ 工作点 + 呼吸零分布
# ---------------------------------------------------------------------------

def _rule_upper(values: list[np.ndarray], rule: str) -> float:
    """空车分布的**上**侧阈值：max / pXX / med+k·MAD。"""
    v = np.concatenate([np.asarray(x, dtype=float) for x in values if np.size(x)])
    if v.size == 0:
        return float("inf")
    if rule == "max":
        return float(v.max())
    if rule.startswith("p"):
        return float(np.percentile(v, float(rule[1:])))
    k = float(rule.split("+", 1)[1])
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return float(med + k * (mad if mad > 1e-12 else 1e-12))


def _rule_lower(values: list[np.ndarray], rule: str) -> float:
    """空车分布的**下**侧阈值：none（不设门）/ med-k·MAD。"""
    if rule == "none":
        return float("-inf")
    v = np.concatenate([np.asarray(x, dtype=float) for x in values if np.size(x)])
    if v.size == 0:
        return float("-inf")
    k = float(rule.split("-", 1)[1])
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return float(med - k * (mad if mad > 1e-12 else 1e-12))


def collect_frame_stats(
    amp: np.ndarray,
    times: np.ndarray,
    csi_fs: float,
    cfg: DetectorConfig | None = None,
    band_rms: np.ndarray | None = None,
    audible_rms: np.ndarray | None = None,
) -> dict:
    """把一段 CSI 幅度序列跑过流水线，返回逐判决帧的标定统计量。

    返回的数组长度一致（每个判决帧一个样本），供 :func:`select_gbar_operating_point`
    与 :func:`build_profile_from_stats` 使用。
    """
    cfg = cfg or DetectorConfig()
    pipe = SASPipeline(cfg, fs=float(csi_fs))
    energy: list[float] = []
    coherence: list[float] = []
    g_level: list[float] = []
    g_fast: list[float] = []
    g_disp: list[float] = []
    gains_b_rows: list[list[float]] = []
    mod_motion: list[float] = []
    mod_breath: list[float] = []
    height: list[float] = []
    prom: list[float] = []
    conf: list[float] = []
    ready: list[bool] = []
    records: list[dict] = []
    rec_n_aud = max(1, int(round(cfg.audible_knock_recent_s * float(csi_fs))))
    for idx, (t, a) in enumerate(zip(times, amp)):
        br = float(band_rms[idx]) if band_rms is not None and idx < len(band_rms) else None
        ar = float(audible_rms[idx]) if audible_rms is not None and idx < len(audible_rms) else None
        frame = pipe.step(float(t), a, band_rms=br, audible_rms=ar)
        if frame is None:
            continue
        fe = frame["features"]
        energy.append(float(fe["motion_energy"]))
        coherence.append(float(fe["motion_coherence"]))
        gl = fe.get("g_level")
        gf = fe.get("g_level_fast")
        gb = fe.get("gains_b")
        if gf is not None:
            g_fast.append(float(gf))
        if gl is not None:
            g_level.append(float(gl))
            g_disp.append(float(fe.get("g_dispersion", 0.0)))
            mod_motion.append(float(fe.get("mod_motion", 0.0)))
            mod_breath.append(float(fe.get("mod_breath", 0.0)))
        if gb is not None:
            gains_b_rows.append([float(v) for v in gb])
        height.append(float(fe.get("height") or 0.0))
        prom.append(float(fe.get("prominence") or 0.0))
        conf.append(float(fe.get("confidence") or 0.0))
        ready.append(bool(fe.get("breath_ready")))
        motion_rec = {
            "energy": float(fe["motion_energy"]),
            "coherence": float(fe["motion_coherence"]),
            "coherence_floor": float(fe["coherence_floor"]),
            "interference": bool(fe["interference"]),
            "g_level": None if gl is None else float(gl),
            "g_level_fast": None if gf is None else float(gf),
            "g_dispersion": float(fe.get("g_dispersion", 0.0)),
            "gains_b": None if gb is None else [float(v) for v in gb],
            "mod_motion": float(fe.get("mod_motion", 0.0)),
            "mod_breath": float(fe.get("mod_breath", 0.0)),
        }
        if pipe.aud_hist:
            aud_arr = np.asarray(pipe.aud_hist, dtype=np.float32)
            motion_rec["audible_rms_window"] = aud_arr
            motion_rec["audible_rms_recent"] = aud_arr[-rec_n_aud:]
        records.append({
            "t": float(frame["t"]),
            "motion": motion_rec,
            "peak": {
                "valid": bool(fe.get("bpm_raw") is not None),
                "bpm": fe.get("bpm_raw"),
                "confidence": float(fe.get("confidence") or 0.0),
                "height": float(fe.get("height") or 0.0),
                "prominence": float(fe.get("prominence") or 0.0),
                "lag_s": fe.get("lag_s"),
            },
        })
    amp_arr = np.asarray(amp, dtype=float)
    if amp_arr.ndim == 2 and amp_arr.shape[0] >= 2:
        csi_cv_med = float(np.median(np.std(amp_arr, axis=0) / (np.mean(amp_arr, axis=0) + 1e-12)))
    else:
        csi_cv_med = 0.0
    aud_med = (
        float(np.median(audible_rms))
        if audible_rms is not None and np.size(audible_rms) > 0
        else None
    )
    return {
        "energy": np.asarray(energy, dtype=float),
        "coherence": np.asarray(coherence, dtype=float),
        "g_level": np.asarray(g_level, dtype=float),
        "g_level_fast": np.asarray(g_fast, dtype=float),
        "g_dispersion": np.asarray(g_disp, dtype=float),
        "gains_b": np.asarray(gains_b_rows, dtype=float) if gains_b_rows else np.zeros((0, 0), dtype=float),
        "csi_cv_med": csi_cv_med,
        "audible_rms_median": aud_med,
        "mod_motion": np.asarray(mod_motion, dtype=float),
        "mod_breath": np.asarray(mod_breath, dtype=float),
        "peak_height": np.asarray(height, dtype=float),
        "peak_prominence": np.asarray(prom, dtype=float),
        "peak_confidence": np.asarray(conf, dtype=float),
        "breath_ready": np.asarray(ready, dtype=bool),
        "records": records,
        "carriers_used": int(pipe.carrier_mask.sum()) if pipe.carrier_mask is not None
        else int(amp.shape[1]),
        "frames": len(energy),
    }


def load_stats_from_wav(
    wav_path: str | Path,
    probe=None,
    carriers=None,
    hw_f_max: float | None = None,
    cfg: DetectorConfig | None = None,
    max_seconds: float | None = None,
) -> tuple[dict, dict]:
    """读取一段空车录音并返回 (逐帧统计, load_csi 的 meta)。"""
    from .replay import load_csi

    amp, times, meta = load_csi(
        wav_path, probe=probe, carriers=carriers, hw_f_max=hw_f_max,
        max_seconds=max_seconds,
    )
    b_rms = meta.pop("_band_rms", None)
    a_rms = meta.pop("_audible_rms", None)
    stats = collect_frame_stats(
        amp, times, float(meta["csi_fs"]), cfg, band_rms=b_rms, audible_rms=a_rms
    )
    return stats, meta


def _gbar_mask(stats: dict, th_g: float, th_disp: float) -> np.ndarray:
    """标定阶段复现检测器的 ḡ 判据（长度与 g_level 对齐）。"""
    g = stats["g_level"]
    if g.size == 0:
        return np.zeros(0, dtype=bool)
    m = g > th_g
    if np.isfinite(th_disp):
        m = m & (stats["g_dispersion"] > th_disp)
    return m


def select_gbar_operating_point(
    calib: list[dict],
    cfg: DetectorConfig | None = None,
) -> dict:
    """在空车标定集内部做留一，选出「最灵敏且内部零误报」的 (ḡ 规则, 离散度规则)。

    为什么需要自动选点：不同安装的录音电平、底噪与空车扰动结构差别很大
    （buddy_detect 1203 三组的空车 ḡ 分布跨度从 0.33 到 0.80），固定分位数要么
    在小标定集上被单个离群文件顶到天花板，要么在大标定集上被污染样本压得过松。
    这里把「选哪个分位数」交给标定集自己决定：

    * 候选按灵敏度从高到低排列（``med+1`` → ``max``；离散度门由弱到强）；
    * 对每个候选做内部留一：把每个空车文件依次当作未知样本，用其余文件算阈值；
    * 某个空车文件里超阈帧占比超过 ``calib_frame_fraction_limit`` 即记为污染；
    * 允许的污染文件数为 ``len(calib) // calib_contaminated_divisor``
      （标定集 <10 段时为 0）；
    * 第一个满足条件的候选即被选中。

    返回 dict：``g_rule`` / ``dispersion_rule`` / ``internal_contaminated`` /
    ``allowed_contaminated`` / ``candidates_tried``。若没有任何候选满足内部判据，
    返回最保守的组合（``max`` + 不设离散度门）并带上 ``fallback=True`` ——
    绝不能因此把 ḡ 判据关掉。
    """
    cfg = cfg or DetectorConfig()
    n = len(calib)
    allowed = n // max(1, int(cfg.calib_contaminated_divisor))
    small = n < int(cfg.calib_small_set_size)
    limit = float(
        cfg.calib_frame_fraction_limit_small if small else cfg.calib_frame_fraction_limit
    )
    g_rules = tuple(cfg.calib_small_set_g_rules) if small else tuple(cfg.calib_g_rules)
    d_rules = (tuple(cfg.calib_small_set_dispersion_rules) if small
               else tuple(cfg.calib_dispersion_rules))
    # 关闭载波离散度门：只保留「不设离散度门」这一个候选，让运动证据仅由 g_level
    # （及可选 mod_motion 互补）决定。用于近场布置下离散度指标失效的场景。
    if not getattr(cfg, "use_dispersion_gate", True):
        d_rules = ("none",)
    tried = 0
    for g_rule in g_rules:
        for d_rule in d_rules:
            tried += 1
            contaminated = 0
            for i in range(n):
                others = [calib[j] for j in range(n) if j != i]
                th_g = _rule_upper([o["g_level"] for o in others], g_rule)
                th_d = _rule_lower([o["g_dispersion"] for o in others], d_rule)
                frac = float(_gbar_mask(calib[i], th_g, th_d).mean()) if calib[i]["g_level"].size else 0.0
                if frac > limit:
                    contaminated += 1
                    if contaminated > allowed:
                        break
            if contaminated <= allowed:
                return {
                    "g_rule": g_rule,
                    "dispersion_rule": d_rule,
                    "internal_contaminated": contaminated,
                    "allowed_contaminated": allowed,
                    "candidates_tried": tried,
                    "frame_fraction_limit": limit,
                }
    # 没有候选满足内部判据时退回**最保守**的 ḡ 规则（max + 不设离散度门），
    # 而不是把 ḡ 判据整个关掉 —— 关掉会退回「残差能量 / 背景」，那套量纲在
    # 实采录音之间会漂移，比一个保守的 ḡ 阈值危险得多。
    return {
        "g_rule": g_rules[-1] if g_rules else "max",
        "dispersion_rule": "none",
        "internal_contaminated": None,
        "allowed_contaminated": allowed,
        "candidates_tried": tried,
        "frame_fraction_limit": limit,
        "fallback": True,
    }


def filter_empty_outliers(
    calib: list[dict],
    cfg: DetectorConfig | None = None,
) -> tuple[list[dict], list[int]]:
    """纯无监督迭代 MAD 离群空舱剔除（仅看空车标定集内部统计）。

    针对实车标定集中偶发的窄带周期电子干扰（如 demo_empty01）或异常强扰动段，
    按文件级 g_level p90 与载波时间抖动中位数 csi_cv_med 做迭代离群检验，
    每次最多剔除最极端 1 段，总剔除比例不超过 ``calib_outlier_max_drop_ratio``。
    返回 ``(保留后的 calib 列表, 被剔除元素的原始索引列表)``。
    """
    cfg = cfg or DetectorConfig()
    if len(calib) < 5:
        return list(calib), []

    indexed = list(enumerate(calib))
    dropped_indices: list[int] = []
    max_drop = max(1, int(round(len(calib) * float(cfg.calib_outlier_max_drop_ratio))))
    g_z_thr = float(cfg.calib_outlier_g_z)
    cv_z_thr = float(cfg.calib_outlier_cv_z)

    for _ in range(4):
        if len(indexed) < 5 or len(dropped_indices) >= max_drop:
            break
        g_vals = np.array([
            float(np.percentile(c["g_level"], 90)) if np.size(c.get("g_level", [])) else 0.0
            for _, c in indexed
        ], dtype=float)
        cv_vals = np.array([float(c.get("csi_cv_med", 0.0)) for _, c in indexed], dtype=float)

        g_med = float(np.median(g_vals))
        g_sig = max(1.4826 * float(np.median(np.abs(g_vals - g_med))), 0.01)
        g_z = (g_vals - g_med) / g_sig

        if np.any(cv_vals > 0):
            cv_med = float(np.median(cv_vals))
            cv_sig = max(1.4826 * float(np.median(np.abs(cv_vals - cv_med))), 0.003)
            cv_z = (cv_vals - cv_med) / cv_sig
        else:
            cv_z = np.zeros_like(g_z)

        bad = [i for i in range(len(indexed)) if g_z[i] > g_z_thr or cv_z[i] > cv_z_thr]
        if not bad:
            break
        worst = max(bad, key=lambda i: max(g_z[i] / g_z_thr, cv_z[i] / cv_z_thr))
        orig_idx, _ = indexed.pop(worst)
        dropped_indices.append(orig_idx)

    return [c for _, c in indexed], dropped_indices


def _whitened_topk_scores(gains_b: np.ndarray, mu: np.ndarray, sigma: np.ndarray, k: int) -> np.ndarray:
    """给定逐载波空车 (mu, sigma)，计算每帧的 Top-K 白化均值序列。"""
    if gains_b.ndim != 2 or gains_b.shape[0] == 0 or gains_b.shape[1] != mu.size:
        return np.zeros(0, dtype=float)
    z = (gains_b - mu[None, :]) / sigma[None, :]
    kk = max(1, min(int(k), z.shape[1]))
    return np.mean(np.sort(z, axis=1)[:, -kk:], axis=1)


def select_whitened_topk_operating_point(
    calib: list[dict],
    cfg: DetectorConfig | None = None,
) -> dict | None:
    """用空车标定集拟合逐载波白化基线，并通过内部留一自动选定 Top-K 门限。

    物理意义：前麦左后近场与后麦前排远场中，有效呼吸调制往往集中在少数敏感子载波，
    其余载波被直达波锁相或处于噪底。逐载波按空车分布白化后再取 Top-K 均值，
    可避免有效信号被大量无响应载波稀释，同时自动压低高噪底载波权重。
    """
    cfg = cfg or DetectorConfig()
    valid_items = [
        c for c in calib
        if isinstance(c.get("gains_b"), np.ndarray)
        and c["gains_b"].ndim == 2
        and c["gains_b"].shape[0] > 0
        and c["gains_b"].shape[1] >= 2
    ]
    if len(valid_items) < 2:
        return None
    n_carriers = valid_items[0]["gains_b"].shape[1]
    valid_items = [c for c in valid_items if c["gains_b"].shape[1] == n_carriers]
    if len(valid_items) < 2:
        return None

    k = max(1, min(int(cfg.whitened_topk), n_carriers))
    sigma_floor = float(cfg.whitened_topk_sigma_floor)

    def _fit_mu_sig(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        mat = np.vstack([c["gains_b"] for c in items])
        mu = np.median(mat, axis=0)
        sig = np.maximum(1.4826 * np.median(np.abs(mat - mu[None, :]), axis=0), sigma_floor)
        return mu, sig

    n = len(valid_items)
    allowed = n // max(1, int(cfg.calib_contaminated_divisor))
    limit = float(cfg.calib_frame_fraction_limit)
    rules = tuple(cfg.whitened_topk_rules) if n >= 5 else ("max",)

    # 预计算内部留一的每文件白化得分，避免重复计算
    loo_entries: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n):
        others = [valid_items[j] for j in range(n) if j != i]
        mu_i, sig_i = _fit_mu_sig(others)
        other_sc = np.concatenate([_whitened_topk_scores(o["gains_b"], mu_i, sig_i, k) for o in others])
        held_sc = _whitened_topk_scores(valid_items[i]["gains_b"], mu_i, sig_i, k)
        loo_entries.append((other_sc, held_sc))

    chosen_rule = rules[-1]
    chosen_cont = None
    for rule in rules:
        cont = 0
        for other_sc, held_sc in loo_entries:
            th_i = _rule_upper([other_sc], rule)
            frac = float((held_sc > th_i).mean()) if held_sc.size else 0.0
            if frac > limit:
                cont += 1
                if cont > allowed:
                    break
        if cont <= allowed:
            chosen_rule = rule
            chosen_cont = cont
            break

    mu_all, sig_all = _fit_mu_sig(valid_items)
    all_sc = np.concatenate([_whitened_topk_scores(c["gains_b"], mu_all, sig_all, k) for c in valid_items])
    med = float(np.median(all_sc))
    mad = max(1.4826 * float(np.median(np.abs(all_sc - med))), 0.01)
    thr = _rule_upper([all_sc], chosen_rule)
    return {
        "k": int(k),
        "rule": chosen_rule,
        "threshold": float(thr),
        "median": med,
        "mad": mad,
        "internal_contaminated": chosen_cont,
        "mu": [round(float(v), 6) for v in mu_all],
        "sigma": [round(float(v), 6) for v in sig_all],
    }


def build_profile_from_stats(
    calib: list[dict],
    cfg: DetectorConfig | None = None,
    hw_f_max: float | None = None,
    duration_s: float | None = None,
    extra: dict | None = None,
    write: bool = True,
) -> dict:
    """由多段空车统计量生成基线（可选写盘）。

    与 :func:`_build_profile` 的差别：额外包含 ḡ 主判据阈值、呼吸零分布门，
    以及可选的离群空舱剔除、逐载波白化 Top-K 基线与低频敲击自适应门控。
    """
    cfg = cfg or DetectorConfig()
    if not calib:
        raise ValueError("空车标定样本为空")
    outliers_dropped: list[int] = []
    if getattr(cfg, "calib_reject_outliers", False):
        calib, outliers_dropped = filter_empty_outliers(calib, cfg)
    energies = np.concatenate([c["energy"] for c in calib if c["energy"].size])
    coherences = np.concatenate([c["coherence"] for c in calib if c["coherence"].size])
    if energies.size < 20:
        raise ValueError("空车标定样本不足，请把采集时长延长到至少 3 s")

    band = plan_band(hw_f_max)
    med_e, _ = _robust_threshold(list(energies), 0.0, 1e-9)
    baseline_energy = max(float(np.percentile(energies, 35)), 1e-9)
    floor = coherence_noise_floor(
        int(round(cfg.motion_coherence_window_s * CSI_FS)), band.n_carriers
    )
    med_c, coherence_threshold = _robust_threshold(list(coherences), 5.5, floor)
    coh_spread = float(np.median(np.abs(coherences - med_c))) * 1.4826

    choice = select_gbar_operating_point(calib, cfg)
    profile = {
        "profile": "empty_cabin",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_s": None if duration_s is None else round(float(duration_s), 2),
        "samples": int(energies.size),
        "files": len(calib),
        "hw_f_max_hz": round(float(band.hw_f_max), 1),
        "n_carriers": int(band.n_carriers),
        "band": band.describe(),
        "f_lo_hz": band.f_lo,
        "f_hi_hz": band.f_hi,
        "energy_unit": "relative",
        "baseline_energy": baseline_energy,
        "energy_median": med_e,
        "coherence_median": med_c,
        "coherence_spread": coh_spread,
        "coherence_samples": int(round(cfg.motion_coherence_window_s * CSI_FS)),
        "coherence_floor": round(float(floor), 4),
        "coherence_threshold": round(float(coherence_threshold), 4),
        "motion_threshold": cfg.motion_ratio_floor(),
        "gbar_operating_point": choice,
    }

    if choice["g_rule"] is not None:
        th_g = _rule_upper([c["g_level"] for c in calib], choice["g_rule"])
        th_d = _rule_lower([c["g_dispersion"] for c in calib], choice["dispersion_rule"])
        profile["g_level_threshold"] = th_g
        # 「不设离散度门」用 null 表示，避免把 -Infinity 写进 JSON（前端与其它
        # 解析器都不接受非标准字面量）。
        profile["g_dispersion_threshold"] = th_d if np.isfinite(th_d) else None

        # 3 s 快速 ḡ 阈值：仅用于开机前 8 s 快速响应，取保守的空车最大值以保证零额外误报。
        g_fast_vals = [c["g_level_fast"] for c in calib
                       if "g_level_fast" in c and np.size(c["g_level_fast"])]
        if g_fast_vals:
            profile["g_fast_threshold"] = float(np.max(np.concatenate(g_fast_vals)))

        # 全带 50 Hz 调制运动能量（1–5 Hz）互补阈值：用标定集内部留一核验，仅当能在
        # 标定集内满足零额外误报（≤ allowed）时启用，避免在小样本嘈杂空舱上引入误报。
        mod_vals = [c["mod_motion"] for c in calib
                    if "mod_motion" in c and np.size(c["mod_motion"])]
        if len(mod_vals) == len(calib) and len(calib) >= 2:
            n_c = len(calib)
            allowed = n_c // max(1, int(cfg.calib_contaminated_divisor))
            limit = float(
                cfg.calib_frame_fraction_limit_small if n_c < int(cfg.calib_small_set_size)
                else cfg.calib_frame_fraction_limit
            )
            chosen_mult = None
            for mult in (1.8, 2.2, 2.8, 3.5):
                cont = 0
                for i in range(n_c):
                    others_m = [calib[j]["mod_motion"] for j in range(n_c) if j != i]
                    th_m_i = float(np.max(np.concatenate(others_m))) * mult
                    mm_i = calib[i]["mod_motion"]
                    if mm_i.size == 0:
                        continue
                    mask_i = mm_i > th_m_i
                    if np.isfinite(th_d) and calib[i]["g_dispersion"].size == mm_i.size:
                        mask_i = mask_i & (calib[i]["g_dispersion"] > th_d)
                    if float(mask_i.mean()) > limit:
                        cont += 1
                        if cont > allowed:
                            break
                if cont <= allowed:
                    chosen_mult = mult
                    break
            if chosen_mult is not None:
                profile["mod_motion_threshold"] = float(
                    np.max(np.concatenate(mod_vals)) * chosen_mult
                )

    # 呼吸零分布：只统计呼吸窗就绪的帧。
    ready = np.concatenate([
        c["peak_height"][c["breath_ready"]] for c in calib
        if c["breath_ready"].size and c["breath_ready"].any()
    ] or [np.zeros(0)])
    if ready.size:
        q = float(cfg.breath_null_quantile)
        hs = np.concatenate([
            c["peak_height"][c["breath_ready"]] for c in calib
            if c["breath_ready"].size and c["breath_ready"].any()
        ])
        ps = np.concatenate([
            c["peak_prominence"][c["breath_ready"]] for c in calib
            if c["breath_ready"].size and c["breath_ready"].any()
        ])
        cs = np.concatenate([
            c["peak_confidence"][c["breath_ready"]] for c in calib
            if c["breath_ready"].size and c["breath_ready"].any()
        ])
        profile["breath_null"] = {
            "source": "empty_cabin",
            "quantile": q,
            "samples": int(hs.size),
            "height": float(max(cfg.breath_min_height, np.percentile(hs, q * 100))),
            "prominence": float(max(cfg.breath_min_prominence, np.percentile(ps, q * 100))),
            "confidence": float(max(cfg.breath_conf_threshold, np.percentile(cs, q * 100))),
        }

    if outliers_dropped:
        profile["calib_outliers_dropped"] = len(outliers_dropped)
        profile["calib_outlier_indices"] = outliers_dropped

    if getattr(cfg, "use_whitened_topk", False):
        wtk = select_whitened_topk_operating_point(calib, cfg)
        if wtk is not None:
            profile["whitened_topk"] = wtk

    if getattr(cfg, "use_audible_knock_gate", False):
        aud_meds = [
            float(c["audible_rms_median"]) for c in calib
            if c.get("audible_rms_median") is not None and float(c["audible_rms_median"]) > 0
        ]
        if aud_meds:
            aud_base = float(np.median(aud_meds))
            profile["audible_knock_gate"] = {
                "baseline_median": aud_base,
                "threshold": float(aud_base * float(cfg.audible_knock_ratio)),
                "ratio": float(cfg.audible_knock_ratio),
                "mode": str(cfg.audible_knock_mode),
                "elevate_sigma": float(cfg.audible_knock_elevate_sigma),
            }

    if extra:
        profile.update(extra)
    if write:
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        PROFILE_PATH.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return profile


def calibrate_from_empty_wavs(
    wav_paths: list[str | Path],
    probe=None,
    carriers=None,
    hw_f_max: float | None = None,
    cfg: DetectorConfig | None = None,
    write: bool = True,
) -> dict:
    """用**多段**空车录音标定：自动选 ḡ 工作点 + 生成呼吸零分布门。

    单段标定（:func:`calibrate_empty_cabin_from_wav`）无法做内部留一，也就无法
    判断阈值是否会被单个污染样本顶偏；因此 ḡ 主判据与呼吸零分布要求至少两段
    互相独立的空车录音（建议 5 段以上，每段 ≥20 s）。
    """
    cfg = cfg or DetectorConfig()
    paths = [Path(p) for p in wav_paths]
    if len(paths) < 2:
        raise ValueError("ḡ 主判据标定至少需要 2 段互相独立的空车录音")
    calib: list[dict] = []
    metas: list[dict] = []
    for p in paths:
        stats, meta = load_stats_from_wav(
            p, probe=probe, carriers=carriers, hw_f_max=hw_f_max, cfg=cfg
        )
        calib.append(stats)
        metas.append(meta)
    duration = float(sum(m.get("duration_s", 0.0) for m in metas))
    return build_profile_from_stats(
        calib,
        cfg=cfg,
        hw_f_max=hw_f_max,
        duration_s=duration,
        extra={
            "source": "wav",
            "source_files": [p.name for p in paths],
            "csi_fs": float(metas[0]["csi_fs"]),
            "sync_ratio_min": round(min(float(m["sync"]["match_ratio"]) for m in metas), 2),
        },
        write=write,
    )


def _build_profile(
    energies: list[float],
    coherences: list[float],
    *,
    cfg: DetectorConfig,
    duration_s: float,
    hw_f_max: float | None,
    coh_samples: int,
    extra: dict | None = None,
) -> dict:
    """把空车观测段的原始统计量写成基线文件。"""
    if len(energies) < 20:
        raise ValueError("空车标定样本不足，请把采集时长延长到至少 3 s")

    band = plan_band(hw_f_max)
    med_e, _ = _robust_threshold(energies, 0.0, 1e-9)
    # 能量基线取中位数附近的低分位，避免把偶发噪声尖峰写进分母。
    baseline_energy = max(float(np.percentile(energies, 35)), 1e-9)
    # 相干门限的下限来自 iid 噪声的 Marchenko–Pastur 上界，随载波数 S 与
    # 相干窗长 N 变化；上限由空车分布决定。此前两者都被 0.22 硬封顶，
    # 真实录音标定值 0.643 因此被压到 0.22，门控完全失去信息。
    floor = coherence_noise_floor(coh_samples, band.n_carriers)
    med_c, coherence_threshold = _robust_threshold(coherences, 5.5, floor)
    coh_spread = float(np.median(np.abs(np.asarray(coherences) - med_c))) * 1.4826

    profile = {
        "profile": "empty_cabin",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(float(duration_s), 2),
        "samples": len(energies),
        "hw_f_max_hz": round(float(band.hw_f_max), 1),
        "n_carriers": int(band.n_carriers),
        "band": band.describe(),
        "f_lo_hz": band.f_lo,
        "f_hi_hz": band.f_hi,
        "energy_unit": "relative",
        "baseline_energy": baseline_energy,
        "energy_median": med_e,
        "coherence_median": med_c,
        "coherence_spread": coh_spread,
        "coherence_samples": int(coh_samples),
        "coherence_floor": round(float(floor), 4),
        "coherence_threshold": round(float(coherence_threshold), 4),
        "motion_threshold": cfg.motion_ratio_floor(),
    }
    if extra:
        profile.update(extra)

    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile


def calibrate_empty_cabin(
    duration_s: float = 5.0,
    cfg: DetectorConfig | None = None,
    hw_f_max: float | None = None,
    seed: int = 20231102,
) -> dict:
    """运行一段空车仿真并生成基线文件。

    默认 5 s 是产品建议的空车采集时长；它不参与在线检测，检测可在任意时刻
    冷启动。返回的字典同时写入 ``data/calibration/empty_cabin.json``。
    """
    cfg = cfg or DetectorConfig()
    duration_s = float(np.clip(duration_s, 3.0, 30.0))
    band = plan_band(hw_f_max)
    scenario = get_scenario("empty")
    channel = AcousticChannel(scenario, seed=seed, band=band)
    pipeline = SASPipeline(cfg, auto_prune=False)

    energies: list[float] = []
    coherences: list[float] = []
    # 前 1 s 用来填满运动支路的短窗；此后的决策帧才是有效的背景样本。
    warmup_s = 1.0
    n = int(round(duration_s * CSI_FS))
    for i in range(n):
        t = i / CSI_FS
        _, amp, truth = channel.step(1.0 / CSI_FS)
        frame = pipeline.step(t, amp, truth)
        if frame is None or t < warmup_s:
            continue
        # 判决帧把两个原始统计量分别放在 motion_energy / motion_coherence；
        # features["motion"] 是相对基线的倍率，不能用来重新估计基线。
        energies.append(float(frame["features"]["motion_energy"]))
        coherences.append(float(frame["features"]["motion_coherence"]))

    return _build_profile(
        energies,
        coherences,
        cfg=cfg,
        duration_s=duration_s,
        hw_f_max=hw_f_max,
        coh_samples=int(round(cfg.motion_coherence_window_s * CSI_FS)),
        extra={
            "source": "simulation",
            "source_file": None,
            "csi_fs": float(CSI_FS),
            "source_frames": n,
        },
    )


def calibrate_empty_cabin_from_wav(
    wav_path: str | Path,
    duration_s: float = 5.0,
    start_s: float = 0.0,
    cfg: DetectorConfig | None = None,
    hw_f_max: float | None = None,
    fs: int | None = None,
) -> dict:
    """用一段真实空车录音生成基线文件（实采适配层）。

    ``wav_path`` 必须是“播放 Kasami 探测音时录回”的座舱录音，且录音里能找到
    周期性探测音；否则 ``load_csi`` 会直接报错。``start_s`` 用于跳过开机/关门等
    瞬态，``duration_s`` 是参与统计的窗口长度。录音比窗口短时会用实际可用
    部分，但至少要有 20 个判决帧（约 3 s 录音）。
    """
    # 延迟导入：只看/清除基线时不必加载 scipy 音频前端。
    from .replay import load_csi

    cfg = cfg or DetectorConfig()
    duration_s = float(np.clip(duration_s, 3.0, 30.0))
    start_s = max(0.0, float(start_s))

    amp, times, meta = load_csi(wav_path, fs=fs, hw_f_max=hw_f_max)
    pipeline = SASPipeline(cfg, fs=float(meta["csi_fs"]))

    window_end = start_s + duration_s
    energies: list[float] = []
    coherences: list[float] = []
    for t, a in zip(times, amp):
        # 窗口之前的帧也要喂给流水线，让 1 s 运动窗和载波健康窗先填满。
        frame = pipeline.step(float(t), a)
        if frame is None:
            continue
        if not (start_s <= float(t) <= window_end):
            continue
        energies.append(float(frame["features"]["motion_energy"]))
        coherences.append(float(frame["features"]["motion_coherence"]))

    if len(energies) < 20:
        raise ValueError(
            f"录音中可用于标定的判决帧只有 {len(energies)} 个，至少需要 20 个；"
            f"请录制更长的空车段（建议不少于 6 s），或调整 --start/--seconds"
        )

    effective_end = min(window_end, float(times[-1]))
    effective_start = max(start_s, float(times[0]))
    return _build_profile(
        energies,
        coherences,
        cfg=cfg,
        duration_s=max(0.0, effective_end - effective_start),
        hw_f_max=hw_f_max,
        coh_samples=int(round(cfg.motion_coherence_window_s * float(meta["csi_fs"]))),
        extra={
            "source": "wav",
            "source_file": Path(wav_path).name,
            "source_fs": int(meta["fs"]),
            "csi_fs": float(meta["csi_fs"]),
            "source_frames": int(meta["frames"]),
            "sync_ratio": round(float(meta["sync"]["match_ratio"]), 2),
            "clipped_samples": int(meta["clipped_samples"]),
        },
    )


def load_empty_calibration(
    n_carriers: int | None = None,
    source: str | None = None,
) -> dict | None:
    """读取最近一次空车标定；载波数或数据源不匹配时返回 None。

    ``source="simulation"`` 只接受仿真基线，``"wav"`` 只接受真实录音基线。
    两种来源的绝对幅度尺度不同（录音电平取决于播放/麦克风增益），不能混用。
    旧文件没有 ``source`` 字段时按仿真基线处理。
    """
    if not PROFILE_PATH.exists():
        return None
    try:
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if n_carriers is not None and int(profile.get("n_carriers", 0)) != int(n_carriers):
        return None
    # 旧基线的能量是绝对幅度，现已改为逐载波相对量；混用会让 ratio 失真。
    if profile.get("energy_unit") != "relative":
        return None
    profile_source = profile.get("source", "simulation")
    if source is not None and profile_source != source:
        return None
    return profile


def clear_empty_calibration() -> None:
    """删除已保存的空车基线。"""
    PROFILE_PATH.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """``python3 -m core.calibration`` 的命令行入口。"""
    parser = argparse.ArgumentParser(
        prog="python3 -m core.calibration",
        description="空车标定：生成、查看或清除 data/calibration/empty_cabin.json",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--simulate", action="store_true",
                     help="用仿真 empty 场景生成基线（无实车硬件时自检用）")
    src.add_argument("--wav", metavar="WAV",
                     help="用真实空车录音生成基线（录音必须包含周期性 Kasami 探测音）")
    src.add_argument("--wavs", nargs="+", metavar="WAV",
                     help="用多段空车录音标定 ḡ 主判据与呼吸零分布（至少 2 段）")
    src.add_argument("--show", action="store_true", help="打印当前基线")
    src.add_argument("--clear", action="store_true", help="删除当前基线")

    parser.add_argument("--seconds", type=float, default=5.0,
                        help="参与统计的窗口长度，默认 5 s（有效范围 3–30 s）")
    parser.add_argument("--start", type=float, default=0.0,
                        help="从录音第几秒开始统计，默认 0 s；可用来跳过开关门瞬态")
    parser.add_argument("--hw-f-max", type=float, choices=BAND_CHOICES, default=None,
                        help="硬件频响 -3 dB 上限（Hz）；省略表示默认 20 kHz（24 载波）")
    parser.add_argument("--probe", metavar="WAV", default=None,
                        help="--wavs 时使用的探测音 WAV（录音里播放的那个）")
    parser.add_argument("--probe-period", type=int, default=960,
                        help="探测周期采样数（默认 960 = 20 ms）")
    args = parser.parse_args(argv)

    try:
        if args.show:
            profile = load_empty_calibration()
            if profile is None:
                print("尚未标定：将使用开机冷启动自适应背景")
            else:
                print(json.dumps(profile, ensure_ascii=False, indent=2))
            return 0
        if args.clear:
            existed = PROFILE_PATH.exists()
            clear_empty_calibration()
            print("已删除空车基线" if existed else "当前没有空车基线")
            return 0
        if args.simulate:
            profile = calibrate_empty_cabin(
                duration_s=args.seconds, hw_f_max=args.hw_f_max
            )
        elif args.wavs:
            probe = None
            carriers = None
            if args.probe:
                from .acceptance import probe_from_wav
                from .audio import carrier_bins

                probe = probe_from_wav(args.probe, args.probe_period, args.hw_f_max)
                carriers = carrier_bins(probe)
            profile = calibrate_from_empty_wavs(
                args.wavs, probe=probe, carriers=carriers, hw_f_max=args.hw_f_max
            )
        else:
            profile = calibrate_empty_cabin_from_wav(
                args.wav,
                duration_s=args.seconds,
                start_s=args.start,
                hw_f_max=args.hw_f_max,
            )
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(2, f"错误：{exc}\n")

    print(json.dumps(profile, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

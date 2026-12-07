"""实时全双工声卡监测引擎（面向实车 Demo 样机）。

与 ``engine.SimulationEngine`` 保持完全一致的会话记录与 Web API 接口，区别在于
CSI 不再来自软件仿真器，而是由单块全双工声卡以 48 kHz / 960 采样（20 ms）块
同步循环播放 Kasami 探测音并实时采集回波：

    probe.samples -> DAC (1ch / 2ch 同频并发) -> 座舱声学信道 -> ADC (1ch)
                  -> rfft(block) -> 频谱除法 |H(f)| + 全带 RMS -> SASPipeline.step()

依赖说明：
    ``sounddevice`` 仅在真正打开物理声卡时延迟导入；未安装时可正常导入本模块、
    查询状态或以 ``mock=True`` + ``process_block()`` 进行离线/回环回归测试。
"""
from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from core import calibration as calib
from core.audio import Probe, carrier_bins, make_probe
from core.config import AUDIO_FS, CSI_FS, DetectorConfig, plan_band
from core.pipeline import SASPipeline
from core.replay import summarise


def _import_sounddevice():
    try:
        import sounddevice as sd  # type: ignore
        return sd, None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


class LiveAudioEngine:
    """基于全双工声卡的实时 VeCare CPD 引擎。"""

    def __init__(self, sessions_dir: str | Path):
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self._stream = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)

        self.running = False
        self.paused = False
        self.done = True
        self.finished_reason: str | None = None
        self.speed = 1.0

        self.probe: Probe | None = None
        self.carriers: np.ndarray | None = None
        self._pick: np.ndarray | None = None
        self._rinv: np.ndarray | None = None
        self._sweep_mask: np.ndarray | None = None
        self._gain: float = 0.8
        self._out_channels: int = 2
        self._block_idx: int = 0

        self.pipeline: SASPipeline | None = None
        self.session_id: str | None = None
        self.session_dir: Path | None = None
        self.meta: dict = {}

        self.sim_t = 0.0
        self.frames: list[dict] = []
        self.events: list[dict] = []
        self._frames_file = None
        self._events_file = None
        self._events_written = 0
        self._finalized = True
        self.summary: dict | None = None
        self.calibration: dict | None = calib.load_empty_calibration(source="wav")

        # 实时采集健康诊断
        self.audio_peak = 0.0
        self.audio_rms = 0.0
        self.clipped_blocks = 0
        self.dropped_blocks = 0
        self.last_error: str | None = None

    # ------------------------------------------------------------------
    # 设备发现
    @staticmethod
    def list_devices() -> dict:
        sd, err = _import_sounddevice()
        if sd is None:
            return {
                "available": False,
                "error": f"未安装或无法加载 sounddevice（{err}）；可执行 pip install sounddevice",
                "inputs": [],
                "outputs": [],
                "default_input": None,
                "default_output": None,
            }
        try:
            devs = sd.query_devices()
            default_in, default_out = sd.default.device
        except Exception as exc:  # noqa: BLE001
            return {
                "available": False,
                "error": f"查询音频设备失败：{exc}",
                "inputs": [],
                "outputs": [],
                "default_input": None,
                "default_output": None,
            }
        inputs, outputs = [], []
        for idx, d in enumerate(devs):
            item = {
                "index": idx,
                "name": str(d.get("name", f"Device {idx}")),
                "max_input_channels": int(d.get("max_input_channels", 0)),
                "max_output_channels": int(d.get("max_output_channels", 0)),
                "default_samplerate": float(d.get("default_samplerate", AUDIO_FS)),
            }
            if item["max_input_channels"] > 0:
                inputs.append(item)
            if item["max_output_channels"] > 0:
                outputs.append(item)
        return {
            "available": True,
            "error": None,
            "inputs": inputs,
            "outputs": outputs,
            "default_input": int(default_in) if default_in is not None and default_in >= 0 else None,
            "default_output": int(default_out) if default_out is not None and default_out >= 0 else None,
        }

    # ------------------------------------------------------------------
    # 控制
    def start(
        self,
        sensitivity: float = 1.0,
        hw_f_max: float | None = 18000.0,
        input_device: int | str | None = None,
        output_device: int | str | None = None,
        output_channels: int = 2,
        gain: float = 0.8,
        probe_path: str | Path | None = None,
        probe_period: int = 960,
        mock: bool = False,
    ) -> dict:
        self.stop(wait=True)
        band = plan_band(hw_f_max)
        sensitivity = max(0.3, min(2.5, float(sensitivity)))
        gain = max(0.05, min(0.98, float(gain)))
        output_channels = max(1, min(2, int(output_channels)))

        if probe_path is not None:
            from core.acceptance import probe_from_wav
            probe = probe_from_wav(probe_path, probe_period, hw_f_max)
        else:
            probe = make_probe(fs=AUDIO_FS, hw_f_max=hw_f_max)

        carriers = carrier_bins(probe)
        L = probe.length
        rspec = np.fft.rfft(probe.samples)
        rpow = np.abs(rspec) ** 2
        rinv = np.conj(rspec) / (rpow + 1e-6 * float(rpow.max()))
        pick = np.round(carriers * L / probe.fs).astype(int) % L
        freqs = np.fft.rfftfreq(L, 1.0 / probe.fs)
        sweep_mask = (freqs >= band.sweep_lo) & (freqs <= band.sweep_hi)
        if not np.any(sweep_mask):
            sweep_mask = freqs > 0

        sd = None
        if not mock:
            sd, err = _import_sounddevice()
            if sd is None:
                raise RuntimeError(
                    f"无法启动实时声卡模式：{err}。请先安装依赖：pip install sounddevice"
                )

        with self.lock:
            self.probe = probe
            self.carriers = carriers
            self._pick = pick
            self._rinv = rinv
            self._sweep_mask = sweep_mask
            self._gain = gain
            self._out_channels = output_channels
            self._block_idx = 0
            self.audio_peak = 0.0
            self.audio_rms = 0.0
            self.clipped_blocks = 0
            self.dropped_blocks = 0
            self.last_error = None

            self.paused = False
            self.done = False
            self.finished_reason = None
            self.summary = None
            self.sim_t = 0.0
            self.frames = []
            self.events = []
            self._events_written = 0
            self.stop_event.clear()
            self._finalized = False
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            cfg = DetectorConfig(sensitivity=sensitivity)
            profile = calib.load_empty_calibration(band.n_carriers, source="wav")
            self.calibration = profile
            self.pipeline = SASPipeline(cfg, fs=float(probe.csi_fs), background=profile)

            session_id = self._new_session_id("live-audio")
            self.session_id = session_id
            self.session_dir = self.sessions_dir / session_id
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._frames_file = open(self.session_dir / "frames.jsonl", "w", encoding="utf-8")
            self._events_file = open(self.session_dir / "events.jsonl", "w", encoding="utf-8")

            self.meta = {
                "session_id": session_id,
                "app": "VeCare CPD 实时声卡样机",
                "mode": "audio",
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "scenario_key": "live-audio",
                "scenario_name": "实时声卡监测",
                "scenario": {"key": "live-audio", "name": "实时声卡监测", "target": None},
                "duration_s": None,
                "sensitivity": cfg.sensitivity,
                "detector_config": cfg.to_dict(),
                "speed": 1.0,
                "band": band.describe(),
                "hw_f_max_hz": round(float(band.hw_f_max), 1),
                "f_lo_hz": band.f_lo,
                "f_hi_hz": band.f_hi,
                "carriers_planned": band.n_carriers,
                "fs": int(probe.fs),
                "csi_fs": round(float(probe.csi_fs), 3),
                "output_channels": output_channels,
                "gain": gain,
                "input_device": input_device,
                "output_device": output_device,
                "status": "running",
                "frames": 0,
                "events": 0,
            }
            self._write_meta()
            self.running = True

        if not mock:
            tx_block = (probe.samples * gain).astype(np.float32)

            def _callback(indata, outdata, frames_n, _time_info, status_flags):
                if status_flags:
                    self.dropped_blocks += 1
                if frames_n == tx_block.size:
                    for ch in range(outdata.shape[1]):
                        outdata[:, ch] = tx_block
                else:
                    outdata.fill(0.0)
                if not self.paused and frames_n == L:
                    try:
                        self._queue.put_nowait(indata[:, 0].astype(np.float64, copy=True))
                    except queue.Full:
                        self.dropped_blocks += 1

            try:
                self._stream = sd.Stream(
                    samplerate=int(probe.fs),
                    blocksize=int(L),
                    dtype="float32",
                    channels=(1, output_channels),
                    device=(input_device, output_device),
                    callback=_callback,
                )
                self._stream.start()
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                self.stop(wait=True)
                raise RuntimeError(f"打开全双工音频流失败：{exc}") from exc

            self.thread = threading.Thread(target=self._run_worker, daemon=True)
            self.thread.start()

        return self.status()

    def process_block(self, block: np.ndarray) -> dict | None:
        """处理单个探测周期（默认 960 采样 = 20 ms）的麦克风波形块。

        可用于实时工作线程，也可用于无硬件回环/单元测试。
        """
        with self.lock:
            if not self.running or self.pipeline is None or self.probe is None:
                return None
            x = np.asarray(block, dtype=np.float64).reshape(-1)
            L = self.probe.length
            if x.size < L:
                return None
            x = x[:L]

            peak = float(np.max(np.abs(x)))
            rms = float(np.sqrt(np.mean(x ** 2)))
            self.audio_peak = peak
            self.audio_rms = rms
            if peak >= 0.999:
                self.clipped_blocks += 1

            rspec = np.fft.rfft(x)
            cfr = rspec[self._pick] * self._rinv[self._pick]
            amp = np.abs(cfr)
            b_rms = float(np.sqrt(np.mean(np.abs(rspec[self._sweep_mask]) ** 2)))

            t = self._block_idx / float(self.probe.csi_fs)
            self._block_idx += 1
            self.sim_t = t

            frame = self.pipeline.step(t, amp, band_rms=b_rms)
            if frame is not None:
                self.frames.append(frame)
                if self._frames_file is not None:
                    self._frames_file.write(
                        json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                    if len(self.frames) % 5 == 0:
                        self._frames_file.flush()
                self._collect_events()
            return frame

    def _run_worker(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    block = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if self.paused:
                    continue
                self.process_block(block)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        finally:
            self._finalize("stopped")

    def set_paused(self, paused: bool) -> dict:
        with self.lock:
            self.paused = bool(paused)
            return self.status()

    def set_speed(self, _speed: float) -> dict:
        # 实时声卡严格按 1× 真实时间运行
        return self.status()

    def acknowledge(self) -> dict:
        with self.lock:
            if self.pipeline is not None:
                self.pipeline.detector.acknowledge(self.sim_t)
                self._collect_events()
            return self.status()

    def stop(self, wait: bool = True) -> dict:
        self.stop_event.set()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        thread = self.thread
        if wait and thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._finalize("stopped")
        return self.status()

    def _finalize(self, reason: str) -> None:
        with self.lock:
            if self._finalized:
                return
            self._finalized = True
            self.running = False
            self.done = True
            self.finished_reason = reason
            self._collect_events()
            for fh in (self._frames_file, self._events_file):
                if fh is not None:
                    try:
                        fh.flush()
                        fh.close()
                    except OSError:
                        pass
            self._frames_file = None
            self._events_file = None
            if self.session_dir is not None:
                self.summary = summarise(self.frames)
                self.meta.update({
                    "ended_at": datetime.now().isoformat(timespec="seconds"),
                    "status": reason,
                    "sim_time_s": round(self.sim_t, 2),
                    "duration_s": round(self.sim_t, 2),
                    "frames": len(self.frames),
                    "events": len(self.events),
                    "summary": self.summary,
                })
                self._write_meta()

    def _new_session_id(self, key: str) -> str:
        base = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{key}"
        candidate = base
        n = 2
        while (self.sessions_dir / candidate).exists():
            candidate = f"{base}-{n}"
            n += 1
        return candidate

    def _write_meta(self) -> None:
        if self.session_dir is None:
            return
        with open(self.session_dir / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(self.meta, fh, ensure_ascii=False, indent=2)

    def _collect_events(self) -> None:
        if self.pipeline is None:
            return
        all_events = self.pipeline.detector.events
        while self._events_written < len(all_events):
            ev = dict(all_events[self._events_written])
            self._events_written += 1
            self.events.append(ev)
            if self._events_file is not None:
                self._events_file.write(
                    json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n"
                )

    # ------------------------------------------------------------------
    # 查询
    def status(self) -> dict:
        with self.lock:
            det = None
            if self.pipeline is not None:
                det = self.pipeline.detector.snapshot(self.sim_t)
            carriers_used = None
            if self.frames:
                carriers_used = self.frames[-1]["features"].get("carriers_used")
            elif self.pipeline is not None:
                carriers_used = self.pipeline.n_carriers
            return {
                "mode": "audio",
                "running": self.running,
                "paused": self.paused,
                "done": self.done,
                "finished_reason": self.finished_reason,
                "speed": 1.0,
                "t": round(self.sim_t, 2),
                "duration_s": None,
                "scenario": "live-audio",
                "scenario_name": "实时声卡监测",
                "session_id": self.session_id,
                "band": self.meta.get("band"),
                "band_range_hz": [self.meta.get("f_lo_hz"), self.meta.get("f_hi_hz")],
                "hw_f_max_hz": self.meta.get("hw_f_max_hz"),
                "carriers_planned": self.meta.get("carriers_planned"),
                "carriers_used": carriers_used,
                "detector": det,
                "calibration": self.calibration_status(),
                "audio_health": {
                    "peak": round(self.audio_peak, 4),
                    "rms": round(self.audio_rms, 5),
                    "clipped_blocks": self.clipped_blocks,
                    "dropped_blocks": self.dropped_blocks,
                    "last_error": self.last_error,
                },
                "summary": self.summary,
                "frame_count": self.frames[-1]["seq"] if self.frames else 0,
                "events_count": len(self.events),
                "target": None,
            }

    def calibration_status(self) -> dict:
        with self.lock:
            stored = calib.load_empty_calibration()
            usable = calib.load_empty_calibration(source="wav")
            return {
                "available": usable is not None,
                "profile": usable,
                "stored": stored,
                "stored_source": None if stored is None else stored.get("source", "simulation"),
            }

    def clear_calibration(self) -> dict:
        with self.lock:
            calib.clear_empty_calibration()
            self.calibration = None
            return {"available": False, "profile": None}

    def live_payload(self, after_seq: int = 0, session: str | None = None) -> dict:
        with self.lock:
            if session == self.session_id:
                frames = [f for f in self.frames if f["seq"] > after_seq]
            else:
                frames = list(self.frames)
            return {
                "status": self.status(),
                "scenario": {"key": "live-audio", "name": "实时声卡监测", "target": None},
                "frames": frames,
                "events": list(self.events),
            }

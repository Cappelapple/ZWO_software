"""CameraController: all camera I/O on one dedicated thread, disk writing on another.

Threads
-------
camera thread  owns the backend. It runs commands (connect, apply settings, start
               recording...) between frames, keeps the video stream running, pulls
               every frame straight into a pre-allocated buffer, publishes a preview
               copy at ~25 Hz, and polls temperature. Nothing else touches the
               camera, so no locks are needed around SDK calls.
writer thread  one per recording. Takes filled buffers from a queue, averages if
               requested, writes to disk, and returns the buffer to the pool.

The buffer pool is the RAM budget. If the disk keeps up, a run can be any length.
If it doesn't, the pool absorbs the difference; if the pool runs out, frames are
counted as "buffer overruns" (never silently lost).

Every public method is thread-safe and returns a concurrent.futures.Future, so a GUI
can fire-and-forget while scripts/tests can call .result().
"""
from __future__ import annotations

import csv
import json
import logging
import queue
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from .backends import IMG_RAW8, IMG_RAW16, CameraBackend, CameraError, ZwoBackend
from .settings import CameraSettings, RunSettings
from .simulator import SimBackend
from .writers import FitsWriter, TiffStackWriter, fits_header

log = logging.getLogger("zwo_widefield")

PREVIEW_HZ = 25.0
AUTO_GAIN_PERIOD_S = 0.3
WARMUP_TARGET_C = 15.0     # warm-up ramps the set point to here, then switches the cooler off


def available_ram_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 4 * 1024**3


@dataclass
class Estimate:
    raw_frames: int
    duration_s: float
    frame_bytes: int
    output_bytes: int
    data_rate_mb_s: float
    buffer_frames: int
    buffer_seconds: float
    fps: float


def estimate(cs: CameraSettings, rs: RunSettings, stream_fps: float | None) -> Estimate:
    """What a run will cost. stream_fps is the camera's measured free-running rate."""
    bpp = 1 if cs.bit_depth == 8 else 2
    frame_bytes = cs.width * cs.height * bpp
    fps_cam = stream_fps or (1e6 / max(cs.exposure_us, 1))
    raw = rs.raw_frames
    if rs.interval_s > 0:
        duration = rs.frames * rs.interval_s + (rs.average - 1) / fps_cam
        acq_fps = min(fps_cam, rs.average / rs.interval_s)
    else:
        duration = raw / fps_cam
        acq_fps = fps_cam
    out_bpp = bpp if rs.average == 1 else 4
    buf_frames = max(4, int(rs.ram_budget_gb * 1024**3 // frame_bytes)) if frame_bytes else 0
    return Estimate(raw, duration, frame_bytes, rs.frames * cs.width * cs.height * out_bpp,
                    acq_fps * frame_bytes / 1e6, buf_frames, buf_frames / acq_fps if acq_fps else 0, fps_cam)


@dataclass
class _Recording:
    run: RunSettings
    path: Path
    meta: dict
    pool: queue.SimpleQueue
    n_buffers: int
    raw_target: int
    queue: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    future: Future = field(default_factory=Future)
    t0: float | None = None
    t_start_wall: float = 0.0
    t_capture_end: float | None = None
    next_tick: float | None = None
    group_left: int = 0
    raw_kept: int = 0
    saved: int = 0
    overruns: int = 0
    late_ticks: int = 0
    capturing: bool = True
    status: str = "running"
    error: str | None = None
    dropped_start: int = 0
    restore_exposure: int | None = None
    temp_log: list = field(default_factory=list)
    times: list = field(default_factory=list)
    files: list = field(default_factory=list)


class CameraController:
    def __init__(self):
        self.backend: CameraBackend | None = None
        self.settings = CameraSettings()
        self.simulated = False
        self._listeners: list[Callable[[str, object], None]] = []
        self._cmds: queue.Queue = queue.Queue()
        self._quit = False
        self._thread: threading.Thread | None = None
        self._streaming = False
        self._roi = None
        self._scratch: list[np.ndarray] = []
        self._si = 0
        self._preview: np.ndarray | None = None
        self._preview_seq = 0
        self._last_preview_t = 0.0
        self._last_autogain_t = 0.0
        self._last_frame_t = 0.0
        self._next_poll = 0.0
        self._fps_count, self._fps_t0, self._fps = 0, time.perf_counter(), 0.0
        self._timeout_ms = 500
        self._watchdog_s = 3.0
        self._rec: _Recording | None = None         # capturing
        self._writing: _Recording | None = None     # capture done, writer still flushing
        self._abort = threading.Event()
        self.temperature_c: float | None = None
        self.cooler_power: int | None = None
        self.gain_now: int | None = None
        self.frames_seen = 0
        self._dropped_now = 0  # cached by the camera thread; never call the SDK from other threads
        self._warm: dict | None = None

    # ================================================================ public API
    def add_listener(self, fn: Callable[[str, object], None]):
        """fn(event_name, payload) — called from worker threads. Events: connected,
        disconnected, settings_applied, gain_changed, recording_started,
        recording_finished, error."""
        self._listeners.append(fn)

    def connect(self, index: int = 0, simulate: bool = False, sdk_path: str | None = None,
                settings: CameraSettings | None = None) -> Future:
        self._ensure_thread()
        return self._submit(self._do_connect, index, simulate, sdk_path, settings or self.settings)

    def disconnect(self, warm_up: bool = False) -> Future:
        """Close the camera. With warm_up=True the cooler set point is first ramped up at
        settings.warmup_rate_c_per_min, then the cooler is switched off and the camera closed.
        The returned Future resolves when the warm-up has been started (or skipped); listen for
        the 'disconnected' event for completion."""
        if warm_up:
            return self._submit(self._do_warm_up, True)
        return self._submit(self._do_disconnect)

    def warm_up(self) -> Future:
        """Ramp the sensor up gradually, then switch the cooler off (camera stays connected).
        .result() gives an inner Future that resolves to 'completed'/'skipped'/'cancelled'/'not needed'."""
        return self._submit(self._do_warm_up, False)

    def cancel_warm_up(self, cooler_off: bool = True) -> Future:
        """Stop a warm-up early. cooler_off=True switches the cooler off immediately."""
        return self._submit(self._do_cancel_warm_up, cooler_off)

    @property
    def warming(self) -> bool:
        return self._warm is not None

    def needs_warm_up(self) -> bool:
        """True if the cooler is on and the sensor is well below the warm-up end point."""
        b = self.backend
        return (b is not None and b.has("CoolerOn") and self.settings.cooler_on
                and self.temperature_c is not None and self.temperature_c < WARMUP_TARGET_C - 5)

    def grab_frame(self, average: int = 1) -> Future:
        """Capture fresh frame(s) with the current settings; resolves to a numpy array
        (float32 mean if average > 1). Not available while recording."""
        return self._submit(self._do_grab, int(average))

    def snapshot(self, output_dir: str, name: str = "snapshot", notes: str = "",
                 magnification: float = 1.0) -> Future:
        """Save one fresh frame as TIFF + JSON sidecar in <output_dir>/Snapshots. Resolves to the TIFF path."""
        return self._submit(self._do_snapshot, output_dir, name, notes, magnification)

    def apply_settings(self, cs: CameraSettings) -> Future:
        return self._submit(self._do_apply, cs)

    def set_target_temp(self, celsius: int) -> Future:
        """Change only the cooler set point; allowed during a recording."""
        return self._submit(self._do_set_target_temp, int(celsius))

    def start_live(self) -> Future:
        return self._submit(self._start_stream)

    def stop_live(self) -> Future:
        return self._submit(self._do_stop_live)

    def start_recording(self, rs: RunSettings) -> Future:
        """Future resolves to the run folder once capture has *started*. The returned
        recording future (event 'recording_finished') carries the final summary."""
        self._abort.clear()
        return self._submit(self._do_start_recording, rs)

    def abort_recording(self):
        self._abort.set()

    def latest_preview(self) -> tuple[np.ndarray | None, int]:
        return self._preview, self._preview_seq

    @property
    def connected(self) -> bool:
        return self.backend is not None

    @property
    def streaming(self) -> bool:
        return self._streaming

    @property
    def recording(self) -> bool:
        return self._rec is not None or self._writing is not None

    @property
    def stream_fps(self) -> float:
        return self._fps

    def status(self) -> dict:
        r = self._rec or self._writing
        d = {
            "connected": self.connected, "simulated": self.simulated, "streaming": self._streaming,
            "camera": self.backend.info.get("Name") if self.backend else "",
            "fps": self._fps, "temperature_c": self.temperature_c, "cooler_power": self.cooler_power,
            "gain": self.gain_now, "recording": r is not None, "capturing": self._rec is not None,
            "frames_seen": self.frames_seen, "warming": self._warm is not None,
            "warm_setpoint_c": self._warm["setpoint"] if self._warm else None,
        }
        if r is not None:
            now = time.perf_counter()
            elapsed = (r.t_capture_end or now) - (r.t0 or now)
            d.update(run_path=str(r.path), raw_target=r.raw_target, raw_kept=r.raw_kept,
                     saved=r.saved, saved_target=r.run.frames, overruns=r.overruns,
                     late_ticks=r.late_ticks, elapsed_s=elapsed,
                     buffer_used=r.n_buffers - r.pool.qsize(), buffer_total=r.n_buffers,
                     camera_dropped=self._dropped_now - r.dropped_start)
        return d

    def shutdown(self, timeout: float = 10.0):
        """Abort any run, close the camera and stop the thread."""
        self._abort.set()
        if self._thread and self._thread.is_alive():
            try:
                self._submit(self._do_disconnect).result(timeout)
            except Exception as e:
                log.warning("Shutdown: %s", e)
            self._quit = True
            self._cmds.put(None)
            self._thread.join(timeout)
        w = self._writing
        if w is not None:
            try:
                w.future.result(timeout)
            except Exception:
                pass

    # ================================================================ plumbing
    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._quit = False
            self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
            self._thread.start()

    def _submit(self, fn, *args) -> Future:
        fut: Future = Future()
        if self._thread is None or not self._thread.is_alive():
            fut.set_exception(CameraError("Camera thread not running (connect first)"))
            return fut
        self._cmds.put((fut, fn, args))
        return fut

    def _emit(self, name, payload=None):
        for fn in list(self._listeners):
            try:
                fn(name, payload)
            except Exception:
                log.exception("listener failed for %s", name)

    def _loop(self):
        while not self._quit:
            try:
                self._run_commands(block=not self._streaming)
                now = time.perf_counter()
                if self.backend is not None and now >= self._next_poll:
                    self._poll(now)
                if self._streaming:
                    self._stream_one()
            except CameraError as e:
                self._fail(str(e))
            except Exception as e:  # never let the camera thread die silently
                log.exception("Unexpected camera-thread error")
                self._fail(f"Unexpected error: {e}")

    def _run_commands(self, block: bool):
        while True:
            try:
                item = self._cmds.get(timeout=0.2) if block else self._cmds.get_nowait()
            except queue.Empty:
                return
            if item is None:
                return
            fut, fn, args = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args))
            except Exception as e:
                log.error("%s", e)
                self._emit("error", str(e))
                fut.set_exception(e)
            block = False

    def _fail(self, msg: str):
        log.error(msg)
        self._emit("error", msg)
        if self._streaming:
            self._streaming = False
            try:
                self.backend.stop_video()
            except Exception:
                pass
        if self._rec is not None:
            self._finish_capture(self._rec, status="error", error=msg)

    # ================================================================ commands (camera thread)
    def _do_connect(self, index, simulate, sdk_path, cs):
        if self.backend is not None:
            self._do_disconnect()
        self.backend = SimBackend() if simulate else ZwoBackend(index, sdk_path)
        self.simulated = simulate
        self._roi = None
        info = self.backend.info
        log.info("Connected: %s (%d x %d, %.2f µm pixels)%s", info.get("Name"), info["MaxWidth"],
                 info["MaxHeight"], info.get("PixelSize", 0), " [SIMULATED]" if simulate else "")
        if not info.get("IsCoolerCam", False):
            log.warning("This camera has no cooler; temperature control is disabled.")
        try:
            cs = self._do_apply(cs)
        except CameraError as e:
            log.warning("Saved settings not accepted (%s); using camera defaults.", e)
            cs = self._do_apply(CameraSettings())
        self._emit("connected", {"info": info, "controls": self.backend.controls, "simulated": simulate})
        self._start_stream()
        return info

    def _do_disconnect(self):
        if self._warm is not None:
            w, self._warm = self._warm, None
            if not w["future"].done():
                w["future"].set_result("skipped")
        if self._rec is not None:
            self._finish_capture(self._rec, status="aborted", error="camera disconnected")
        if self.backend is None:
            return
        self._streaming = False
        self.backend.stop_video()
        if self.backend.has("CoolerOn"):
            try:
                self.backend.set_control("CoolerOn", 0)
            except Exception:
                pass
        self.backend.close()
        self.backend = None
        self.temperature_c = self.cooler_power = self.gain_now = None
        self._preview = None
        log.info("Camera disconnected (cooler off).")
        self._emit("disconnected")

    def _require(self) -> CameraBackend:
        if self.backend is None:
            raise CameraError("No camera connected")
        return self.backend

    def _do_apply(self, cs: CameraSettings) -> CameraSettings:
        b = self._require()
        if self._rec is not None:
            raise CameraError("Camera settings are locked while recording (use set_target_temp for the cooler).")
        if self._warm is not None and cs.cooler_on:
            self._do_cancel_warm_up(cooler_off=False)
            log.info("Warm-up cancelled: cooler settings re-applied.")
        info = b.info
        bins = int(cs.binning)
        if bins not in info.get("SupportedBins", [1]):
            raise CameraError(f"Binning {bins}x{bins} not supported (camera supports {info.get('SupportedBins')})")
        maxw, maxh = info["MaxWidth"] // bins, info["MaxHeight"] // bins
        w = min(max(int(cs.width), 8), maxw)
        h = min(max(int(cs.height), 2), maxh)
        w -= w % 8
        h -= h % 2
        if not info.get("IsUSB3Camera", True):
            while (w * h) % 1024 and h > 2:  # USB2 models (e.g. ASI120) need w*h % 1024 == 0
                h -= 2
        if (w, h) != (cs.width, cs.height):
            log.warning("ROI adjusted to %d x %d (sensor limits / multiples of 8x2).", w, h)
        if cs.bit_depth not in (8, 16):
            raise CameraError("Bit depth must be 8 or 16")
        itype = IMG_RAW8 if cs.bit_depth == 8 else IMG_RAW16
        roi = ((maxw - w) // 2, (maxh - h) // 2, w, h, bins, itype)

        was_streaming = self._streaming
        if roi != self._roi:
            if was_streaming:
                b.stop_video()
                self._streaming = False
            b.set_roi(*roi)
            self._roi = roi
            dtype = np.uint8 if itype == IMG_RAW8 else np.uint16
            self._scratch = [np.empty((h, w), dtype) for _ in range(2)]

        def clamp(name, v):
            c = b.controls[name]
            return int(min(max(v, c["MinValue"]), c["MaxValue"]))

        exp = clamp("Exposure", cs.exposure_us)
        b.set_control("Exposure", exp)
        if not cs.auto_gain:
            b.set_control("Gain", clamp("Gain", cs.gain))
        if b.has("BandWidth"):
            b.set_control("BandWidth", clamp("BandWidth", cs.bandwidth))
        if b.has("HighSpeedMode"):
            b.set_control("HighSpeedMode", int(cs.high_speed_mode))
        if b.has("CoolerOn"):
            b.set_control("CoolerOn", int(cs.cooler_on))
            b.set_control("TargetTemp", clamp("TargetTemp", cs.target_temp_c))
        self.gain_now = b.get_control("Gain")
        cs = replace(cs, width=w, height=h, exposure_us=exp)
        self.settings = cs
        exp_ms = exp / 1000
        self._timeout_ms = int(min(max(2 * exp_ms + 100, 100), 1000))
        self._watchdog_s = max(3.0, 3 * exp_ms / 1000 + 2.0)
        if was_streaming and not self._streaming:
            self._start_stream()
        log.info("Applied: %dx%d bin%d %d-bit, exposure %.3f ms, gain %s%s", w, h, bins, cs.bit_depth,
                 exp_ms, "auto" if cs.auto_gain else self.gain_now,
                 f", cooler {cs.target_temp_c} °C" if b.has("CoolerOn") and cs.cooler_on else "")
        self._emit("settings_applied", cs)
        return cs

    def _do_set_target_temp(self, t: int):
        b = self._require()
        if self._warm is not None:
            self._do_cancel_warm_up(cooler_off=False)
        if not b.has("TargetTemp"):
            return
        c = b.controls["TargetTemp"]
        t = int(min(max(t, c["MinValue"]), c["MaxValue"]))
        b.set_control("TargetTemp", t)
        self.settings = replace(self.settings, target_temp_c=t)
        log.info("Cooler set point: %d °C", t)

    # ---------------------------------------------------------------- warm-up
    def _do_warm_up(self, then_disconnect: bool) -> Future:
        b = self._require()
        if self._rec is not None:
            raise CameraError("Recording in progress; abort it before warming up.")
        done: Future = Future()
        temp = b.get_control("Temperature") / 10.0 if b.has("Temperature") else None
        cooled = b.has("CoolerOn") and b.get_control("CoolerOn")
        if not cooled or temp is None or temp >= WARMUP_TARGET_C - 3:
            if b.has("CoolerOn"):
                b.set_control("CoolerOn", 0)
            done.set_result("not needed")
            if then_disconnect:
                self._do_disconnect()
            return done
        rate = max(0.5, float(self.settings.warmup_rate_c_per_min))
        expected = (WARMUP_TARGET_C - temp) / rate * 60
        self._warm = {"setpoint": temp, "rate": rate, "t": time.perf_counter(), "future": done,
                      "deadline": time.perf_counter() + 2 * expected + 120, "disconnect": then_disconnect}
        log.info("Warming sensor from %.1f °C at %.1f °C/min (≈ %.0f min), then cooler off%s.",
                 temp, rate, expected / 60, " and disconnect" if then_disconnect else "")
        self._emit("warm_up_started", {"from_c": temp, "rate": rate, "expected_s": expected})
        self._next_poll = 0.0
        return done

    def _step_warm_up(self, now):
        w = self._warm
        b = self.backend
        w["setpoint"] = min(WARMUP_TARGET_C, w["setpoint"] + w["rate"] * (now - w["t"]) / 60)
        w["t"] = now
        c = b.controls["TargetTemp"]
        b.set_control("TargetTemp", int(min(max(round(w["setpoint"]), c["MinValue"]), c["MaxValue"])))
        temp = self.temperature_c if self.temperature_c is not None else -99.0
        reached = w["setpoint"] >= WARMUP_TARGET_C and temp >= WARMUP_TARGET_C - 3
        if reached or now > w["deadline"]:
            if not reached:
                log.warning("Warm-up timed out at %.1f °C; switching cooler off anyway.", temp)
            self._finish_warm_up("completed")

    def _finish_warm_up(self, result):
        w, self._warm = self._warm, None
        b = self.backend
        if b is not None and b.has("CoolerOn"):
            b.set_control("CoolerOn", 0)
        self.settings = replace(self.settings, cooler_on=False)
        log.info("Warm-up %s; cooler off.", result)
        self._emit("warm_up_done", result)
        if w["disconnect"]:
            self._do_disconnect()
        if not w["future"].done():
            w["future"].set_result(result)

    def _do_cancel_warm_up(self, cooler_off: bool):
        if self._warm is None:
            return
        if cooler_off:
            self._finish_warm_up("skipped")
        else:
            w, self._warm = self._warm, None
            if not w["future"].done():
                w["future"].set_result("cancelled")
            self._emit("warm_up_done", "cancelled")

    # ---------------------------------------------------------------- single frames
    def _do_grab(self, average: int = 1) -> np.ndarray:
        b = self._require()
        if self._rec is not None:
            raise CameraError("Recording in progress.")
        if not self._streaming:
            self._start_stream()
        sx, sy, w, h, bins, itype = self._roi
        buf = np.empty((h, w), np.uint8 if itype == IMG_RAW8 else np.uint16)
        self._read_blocking(b, buf)  # discard: may have started before the latest settings change
        if average <= 1:
            self._read_blocking(b, buf)
            return buf.copy()
        acc = np.zeros((h, w), np.float32)
        for _ in range(average):
            self._read_blocking(b, buf)
            acc += buf
        return acc / average

    def _read_blocking(self, b, buf):
        t0 = time.perf_counter()
        while not b.read_frame(buf, self._timeout_ms):
            if time.perf_counter() - t0 > self._watchdog_s:
                raise CameraError("No frames from camera while grabbing a frame.")
        self._last_frame_t = time.perf_counter()

    def _do_snapshot(self, output_dir, name, notes, magnification) -> str:
        import tifffile
        frame = self._do_grab(1)
        folder = Path(output_dir) / "Snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) or "snapshot"
        stem = f"{safe}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
        rs = RunSettings(frames=1, output_dir=str(output_dir), name=safe, notes=notes, magnification=magnification)
        meta = self._start_metadata(self.settings, rs, 0, frame.nbytes)
        meta["status"] = "snapshot"
        meta["files"] = [f"{stem}.tif", f"{stem}.json"]
        px = meta["pixel_size_um"]["sample"]
        info = json.dumps({k: v for k, v in meta.items() if k != "control_ranges"}, default=_json_default)
        tifffile.imwrite(folder / f"{stem}.tif", frame, imagej=True,
                         resolution=(1 / px, 1 / px) if px else None, metadata={"unit": "um", "Info": info})
        _write_json(folder / f"{stem}.json", meta)
        log.info("Snapshot saved: %s", folder / f"{stem}.tif")
        return str(folder / f"{stem}.tif")

    def _start_stream(self):
        b = self._require()
        if self._streaming:
            return
        b.start_video()
        self._streaming = True
        self._last_frame_t = time.perf_counter()
        self._fps_count, self._fps_t0 = 0, self._last_frame_t

    def _do_stop_live(self):
        if self._rec is not None:
            raise CameraError("Recording in progress; abort it first.")
        if self._streaming:
            self.backend.stop_video()
            self._streaming = False
            self._fps = 0.0

    def _poll(self, now):
        b = self.backend
        self._next_poll = now + (2.0 if self._rec else 1.0)
        try:
            if b.has("Temperature"):
                self.temperature_c = b.get_control("Temperature") / 10.0
            if b.has("CoolerPowerPerc"):
                self.cooler_power = b.get_control("CoolerPowerPerc")
            self._dropped_now = b.dropped_frames()
            if self._warm is not None:
                self._step_warm_up(now)
            if self._rec is not None and self._rec.t0 is not None:
                self._rec.temp_log.append((round(now - self._rec.t0, 3), self.temperature_c, self.cooler_power))
        except CameraError:
            raise
        except Exception as e:
            log.debug("telemetry poll failed: %s", e)

    # ================================================================ streaming (camera thread)
    def _stream_one(self):
        b = self.backend
        rec = self._rec
        if rec is not None and self._abort.is_set():
            self._finish_capture(rec, status="aborted", error=rec.error)
            rec = None
        buf = None
        if rec is not None:
            try:
                buf = rec.pool.get_nowait()
            except queue.Empty:
                buf = None  # disk is behind and RAM budget is used up
        target = buf if buf is not None else self._scratch[self._si]
        if buf is None:
            self._si ^= 1
        ok = b.read_frame(target, self._timeout_ms)
        now = time.perf_counter()
        if not ok:
            if buf is not None:
                rec.pool.put(buf)
            if now - self._last_frame_t > self._watchdog_s:
                raise CameraError(f"No frames from camera for {now - self._last_frame_t:.1f} s "
                                  "(USB stalled or disconnected). Stream stopped.")
            return
        self._last_frame_t = now
        self.frames_seen += 1
        self._fps_count += 1
        if now - self._fps_t0 >= 1.0:
            self._fps = self._fps_count / (now - self._fps_t0)
            self._fps_count, self._fps_t0 = 0, now

        if now - self._last_preview_t >= 1.0 / PREVIEW_HZ:
            self._preview = target.copy()
            self._preview_seq += 1
            self._last_preview_t = now
            if rec is None and self.settings.auto_gain and now - self._last_autogain_t > AUTO_GAIN_PERIOD_S:
                self._last_autogain_t = now
                self._auto_gain(self._preview)

        if rec is not None:
            self._record_frame(rec, buf, now)

    def _auto_gain(self, img: np.ndarray):
        b = self.backend
        full = 255.0 if img.dtype == np.uint8 else 65535.0
        level = float(img[::8, ::8].mean()) / full
        g = b.get_control("Gain")
        c = b.controls["Gain"]
        if level < 0.25:
            ng = g + max(5, int(15 * (0.4 - level) / 0.4))
        elif level > 0.55:
            ng = g - max(5, int(15 * (level - 0.4) / 0.6))
        else:
            return
        ng = int(min(max(ng, c["MinValue"]), min(c["MaxValue"], 400)))
        if ng != g:
            b.set_control("Gain", ng)
            self.gain_now = ng
            self._emit("gain_changed", ng)

    def _record_frame(self, rec: _Recording, buf, now):
        if rec.t0 is None:
            rec.t0 = now
        interval = rec.run.interval_s
        if rec.group_left == 0:
            if interval > 0 and rec.next_tick is not None and now < rec.next_tick:
                if buf is not None:
                    rec.pool.put(buf)   # between time points: discard
                return
            if rec.next_tick is None:
                rec.next_tick = now
            rec.next_tick += interval
            if interval > 0 and rec.next_tick < now:
                rec.late_ticks += 1     # couldn't keep up with requested interval
                rec.next_tick = now + interval
            rec.group_left = rec.run.average
        if buf is None:
            rec.overruns += 1           # frame lost: no free buffer (disk too slow)
            return
        rec.queue.put((rec.raw_kept, now - rec.t0, buf))
        rec.raw_kept += 1
        rec.group_left -= 1
        if rec.raw_kept >= rec.raw_target:
            self._finish_capture(rec, status="completed")

    # ================================================================ recording
    def _do_start_recording(self, rs: RunSettings) -> str:
        b = self._require()
        if self._rec is not None or self._writing is not None:
            raise CameraError("A recording is already running.")
        if self._warm is not None:
            raise CameraError("Sensor is warming up; cancel the warm-up (or re-apply cooler settings) first.")
        if rs.frames < 1 or rs.average < 1:
            raise CameraError("Frames and averaging must be >= 1.")
        cs = self.settings
        restore = None
        if rs.kind == "BIAS":
            min_exp = b.controls["Exposure"]["MinValue"]
            restore = cs.exposure_us
            b.set_control("Exposure", min_exp)
            log.info("BIAS run: exposure forced to minimum (%d µs).", min_exp)
        sx, sy, w, h, bins, itype = self._roi
        dtype = np.uint8 if itype == IMG_RAW8 else np.uint16
        frame_bytes = w * h * np.dtype(dtype).itemsize

        budget = rs.ram_budget_gb * 1024**3
        avail = available_ram_bytes()
        if budget > 0.8 * avail:
            log.warning("RAM budget %.1f GB exceeds 80%% of free RAM (%.1f GB); reduced.",
                        rs.ram_budget_gb, avail / 1024**3)
            budget = 0.8 * avail
        n_buf = int(max(4, min(budget // frame_bytes, rs.raw_frames + 2)))
        pool: queue.SimpleQueue = queue.SimpleQueue()
        for _ in range(n_buf):
            pool.put(np.empty((h, w), dtype))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in rs.name) or "run"
        path = Path(rs.output_dir) / f"{rs.kind}_{safe}_{stamp}"
        path.mkdir(parents=True, exist_ok=False)

        meta = self._start_metadata(cs if restore is None else replace(cs, exposure_us=b.controls["Exposure"]["MinValue"]),
                                    rs, n_buf, frame_bytes)
        self._dropped_now = b.dropped_frames()
        rec = _Recording(run=rs, path=path, meta=meta, pool=pool, n_buffers=n_buf, raw_target=rs.raw_frames,
                         dropped_start=self._dropped_now, restore_exposure=restore)
        rec.t_start_wall = time.time()
        _write_json(path / "metadata.json", meta)
        threading.Thread(target=self._writer_main, args=(rec, (h, w), dtype), name="writer", daemon=True).start()
        if not self._streaming:
            self._start_stream()
        self._rec = rec
        self._writing = rec
        log.info("Recording %d frame(s)%s%s → %s  (RAM buffer %d frames = %.2f GB)", rs.frames,
                 f" × avg {rs.average}" if rs.average > 1 else "",
                 f", every {rs.interval_s:g} s" if rs.interval_s > 0 else ", max speed",
                 path, n_buf, n_buf * frame_bytes / 1024**3)
        self._emit("recording_started", str(path))
        return str(path)

    def _finish_capture(self, rec: _Recording, status: str, error: str | None = None):
        if not rec.capturing:
            return
        rec.capturing = False
        rec.t_capture_end = time.perf_counter()
        rec.status = status if rec.status == "running" else rec.status
        rec.error = rec.error or error
        b = self.backend
        end = {"time_utc": _utc(), "temperature_c": self.temperature_c, "cooler_power": self.cooler_power}
        if b is not None:
            end["camera_dropped_frames_total"] = b.dropped_frames()
            if rec.restore_exposure is not None:
                try:
                    b.set_control("Exposure", rec.restore_exposure)
                except Exception:
                    pass
        rec.meta["end"] = end
        self._rec = None
        rec.queue.put(None)  # tell writer no more frames
        if status != "completed":
            log.warning("Capture %s after %d/%d raw frames%s", status, rec.raw_kept, rec.raw_target,
                        f": {error}" if error else "")

    def _start_metadata(self, cs, rs, n_buf, frame_bytes) -> dict:
        b = self.backend
        sx, sy, w, h, bins, itype = self._roi
        px = b.info.get("PixelSize", 0) * bins
        notes = ["Timestamps are host arrival times (s) relative to the first saved frame."]
        if itype == IMG_RAW16 and b.info.get("BitDepth", 16) < 16:
            notes.append(f"16-bit data from a {b.info['BitDepth']}-bit ADC is left-aligned by the camera "
                         f"(values are multiples of {2 ** (16 - b.info['BitDepth'])}).")
        if rs.average > 1:
            notes.append(f"Each saved frame is the float32 mean of {rs.average} consecutive raw frames.")
        return {
            "software": {"name": "zwo_widefield", "version": __version__, "python": sys.version.split()[0]},
            "simulated": self.simulated,
            "status": "running",
            "camera": dict(b.info),
            "roi": {"start_x": sx, "start_y": sy, "width": w, "height": h, "bins": bins,
                    "image_type": "RAW8" if itype == IMG_RAW8 else "RAW16", "bit_depth": cs.bit_depth},
            "pixel_size_um": {"sensor_binned": px, "sample": px / rs.magnification if rs.magnification else None},
            "settings": {"camera": asdict(cs), "run": asdict(rs)},
            "start": {"time_utc": _utc(), "time_local": datetime.now().isoformat(timespec="milliseconds"),
                      "temperature_c": self.temperature_c, "cooler_power": self.cooler_power,
                      "gain": b.get_control("Gain"), "exposure_us": b.get_control("Exposure"),
                      "controls": b.all_control_values(), "camera_dropped_frames_total": b.dropped_frames()},
            "buffer": {"frames": n_buf, "bytes": n_buf * frame_bytes},
            "notes": notes,
            "control_ranges": b.controls,
        }

    # ================================================================ writer thread
    def _writer_main(self, rec: _Recording, shape, dtype):
        rs = rec.run
        out_dtype = dtype if rs.average == 1 else np.float32
        meta = rec.meta
        writer = None
        acc = None
        n_in = 0
        g_first = 0.0
        try:
            if rs.file_format == "fits":
                writer = FitsWriter(rec.path, rs.name, fits_header(meta))
            else:
                writer = TiffStackWriter(rec.path, rs.name, shape, out_dtype, total_frames=rs.frames,
                                         interval_s=rs.interval_s, pixel_um=meta["pixel_size_um"]["sample"],
                                         info={k: v for k, v in meta.items() if k != "control_ranges"})
        except Exception as e:
            rec.error = f"Could not create output files: {e}"
            rec.status = "error"
            self._abort.set()
        while True:
            item = rec.queue.get()
            if item is None:
                break
            idx, t, buf = item
            try:
                if writer is not None and rec.error is None:
                    if rs.average == 1:
                        self._write(writer, buf, rec, t, t, 1)
                    else:
                        if acc is None:
                            acc = np.zeros(shape, np.float32)
                            n_in, g_first = 0, t
                        acc += buf
                        n_in += 1
                        if n_in == rs.average:
                            acc /= rs.average
                            self._write(writer, acc, rec, g_first, t, n_in)
                            acc = None
            except Exception as e:
                rec.error = f"Disk write failed: {e}"
                rec.status = "error"
                log.error(rec.error)
                self._abort.set()  # camera thread stops capturing; we keep draining
            finally:
                rec.pool.put(buf)
        if acc is not None:
            log.warning("Discarded an incomplete averaging group (%d/%d frames).", n_in, rs.average)
        try:
            if writer is not None:
                writer.close()
                rec.files = writer.files
        except Exception as e:
            rec.error = rec.error or f"Closing files failed: {e}"
            rec.status = "error"
        summary = self._finalise(rec)
        self._writing = None
        if summary["status"] == "completed":
            log.info("Run complete: %d frames saved in %.2f s (%.1f raw fps) → %s", rec.saved,
                     summary["results"]["capture_duration_s"], summary["results"]["raw_fps"], rec.path)
        self._emit("recording_finished", summary)
        rec.future.set_result(summary)

    def _write(self, writer, frame, rec: _Recording, t_first, t_last, n):
        if isinstance(writer, FitsWriter):
            writer.write(frame, {"FRAMENUM": rec.saved, "TIMESTMP": round(t_first, 6)})
        else:
            writer.write(frame)
        rec.times.append((rec.saved, round(t_first, 6), round(t_last, 6), n))
        rec.saved += 1

    def _finalise(self, rec: _Recording) -> dict:
        meta = rec.meta
        dur = (rec.t_capture_end or time.perf_counter()) - (rec.t0 or time.perf_counter())
        cam_dropped = None
        if "end" in meta and "camera_dropped_frames_total" in meta["end"]:
            cam_dropped = meta["end"]["camera_dropped_frames_total"] - meta["start"]["camera_dropped_frames_total"]
        intervals = np.diff([t[1] for t in rec.times]) if len(rec.times) > 1 else np.array([])
        status = rec.status if rec.status != "running" else "completed"
        if rec.error and status == "completed":
            status = "error"
        meta["status"] = status
        meta["error"] = rec.error
        meta["results"] = {
            "saved_frames": rec.saved, "raw_frames_captured": rec.raw_kept, "raw_frames_target": rec.raw_target,
            "capture_duration_s": round(dur, 4),
            "raw_fps": round(rec.raw_kept / dur, 3) if dur > 0 else None,
            "saved_fps": round(rec.saved / dur, 3) if dur > 0 else None,
            "interval_mean_s": round(float(intervals.mean()), 6) if intervals.size else None,
            "interval_std_s": round(float(intervals.std()), 6) if intervals.size else None,
            "buffer_overruns": rec.overruns, "late_time_points": rec.late_ticks,
            "camera_dropped_frames": cam_dropped,
        }
        meta["temperature_log"] = [{"t_s": t, "temperature_c": c, "cooler_power": p} for t, c, p in rec.temp_log]
        meta["files"] = [Path(f).name for f in rec.files] + ["frames.csv", "metadata.json"]
        try:
            with open(rec.path / "frames.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["frame", "t_first_s", "t_last_s", "raw_frames_averaged"])
                wr.writerows(rec.times)
            _write_json(rec.path / "metadata.json", meta)
        except Exception as e:
            log.error("Could not write metadata: %s", e)
        problems = []
        if rec.overruns:
            problems.append(f"{rec.overruns} frame(s) lost because the disk fell behind and the RAM buffer filled")
        if cam_dropped:
            problems.append(f"camera/USB dropped {cam_dropped} frame(s)")
        if rec.late_ticks:
            problems.append(f"{rec.late_ticks} time point(s) late (interval shorter than the camera can deliver)")
        for p in problems:
            log.warning("Run %s: %s", rec.path.name, p)
        return {"status": status, "path": str(rec.path), "error": rec.error, "results": meta["results"],
                "problems": problems}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

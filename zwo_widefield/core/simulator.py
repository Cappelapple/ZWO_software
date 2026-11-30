"""A simulated ZWO camera, so the whole application can be developed and tested
without hardware.

What it models:
  * frame timing: frame period = max(exposure, sensor readout over USB), so ROI,
    binning, bit depth and bandwidth change the achievable FPS like a real camera;
  * an SDK-style ring buffer: if the reader falls behind, frames are dropped and
    counted by dropped_frames();
  * brightness scaling with exposure and gain (ZWO gain is 0.1 dB steps), shot and
    read noise, 12-bit ADC data left-shifted into 16-bit or truncated to 8-bit;
  * fluorescent "cells" that drift and flicker;
  * a thermoelectric cooler that approaches the set point with a time constant;
  * fault injection (inject_fault) to test disconnect / watchdog handling.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .backends import IMG_RAW8, IMG_RAW16, CameraBackend, CameraError

_USB3_BYTES_PER_S = 380e6     # rough real-world USB3 throughput at 100 % bandwidth
_SDK_RING_DEPTH = 3           # frames the "SDK" buffers before it starts dropping


def _ctrl(lo, hi, default, writable=True, auto=False):
    return {"MinValue": lo, "MaxValue": hi, "DefaultValue": default,
            "IsWritable": writable, "IsAutoSupported": auto}


class SimBackend(CameraBackend):
    def __init__(self, seed: int = 1, ambient_c: float = 22.0):
        self.info = {
            "Name": "ZWO ASI Simulator (mono, cooled)", "CameraID": 0,
            "MaxWidth": 4144, "MaxHeight": 2822, "IsColorCam": False, "BayerPattern": 0,
            "SupportedBins": [1, 2, 4], "SupportedVideoFormat": [IMG_RAW8, IMG_RAW16],
            "PixelSize": 4.63, "MechanicalShutter": False, "IsCoolerCam": True,
            "IsUSB3Host": True, "IsUSB3Camera": True, "ElecPerADU": 1.0, "BitDepth": 12,
            "IsTriggerCam": False, "TriggerModes": [], "SerialNumber": "SIMULATED",
        }
        self.controls = {
            "Gain": _ctrl(0, 570, 120, auto=True), "Exposure": _ctrl(32, 2_000_000_000, 10000, auto=True),
            "Offset": _ctrl(0, 80, 8), "BandWidth": _ctrl(40, 100, 50, auto=True),
            "HighSpeedMode": _ctrl(0, 1, 0), "Temperature": _ctrl(-500, 1000, 20, writable=False),
            "CoolerPowerPerc": _ctrl(0, 100, 0, writable=False), "TargetTemp": _ctrl(-40, 30, 0),
            "CoolerOn": _ctrl(0, 1, 0),
        }
        self._values = {k: v["DefaultValue"] for k, v in self.controls.items()}
        self._rng = np.random.default_rng(seed)
        self._roi = (0, 0, 2048, 2048, 1, IMG_RAW8)
        self._lock = threading.Lock()
        self._streaming = False
        self._bank: list[np.ndarray] = []
        self._bank_key = None
        self._cells = self._make_cells()
        self._dropped = 0
        self._fault: str | None = None
        self._closed = False
        # cooler model
        self._ambient = ambient_c
        self.cooler_tau_s = 20.0   # thermal time constant (tests shorten it)
        self._temp = ambient_c
        self._temp_t = time.perf_counter()

    # ---------------------------------------------------------------- controls
    def get_control(self, name):
        if name == "Temperature":
            return int(round(self._update_temp() * 10))
        if name == "CoolerPowerPerc":
            self._update_temp()
            if not self._values["CoolerOn"]:
                return 0
            return int(np.clip((self._ambient - self._temp) / 40 * 100 + 5, 0, 100))
        return int(self._values[name])

    def set_control(self, name, value):
        self._check()
        if name not in self.controls:
            raise CameraError(f"Camera has no '{name}' control")
        c = self.controls[name]
        if not c["IsWritable"]:
            raise CameraError(f"{name} is read-only")
        self._update_temp()
        self._values[name] = int(np.clip(value, c["MinValue"], c["MaxValue"]))

    def _update_temp(self) -> float:
        now = time.perf_counter()
        dt, self._temp_t = now - self._temp_t, now
        floor = self._ambient - 38.0  # max ΔT the TEC can pull
        goal = max(self._values["TargetTemp"], floor) if self._values["CoolerOn"] else self._ambient
        self._temp = goal + (self._temp - goal) * np.exp(-dt / self.cooler_tau_s)
        return self._temp

    # ---------------------------------------------------------------- ROI / video
    def set_roi(self, start_x, start_y, width, height, bins, image_type):
        self._check()
        if self._streaming:
            raise CameraError("Video mode active: stop video before changing ROI")
        if bins not in self.info["SupportedBins"]:
            raise CameraError(f"Binning {bins} not supported")
        if width % 8 or height % 2:
            raise CameraError("Width must be a multiple of 8 and height a multiple of 2")
        if start_x + width > self.info["MaxWidth"] // bins or start_y + height > self.info["MaxHeight"] // bins:
            raise CameraError("ROI outside sensor")
        self._roi = (start_x, start_y, width, height, bins, image_type)

    def frame_period_s(self) -> float:
        _, _, w, h, _, it = self._roi
        bpp = 2 if it == IMG_RAW16 else 1
        bw = self._values["BandWidth"] / 100.0
        hs = 1.0 if self._values["HighSpeedMode"] else 0.8
        readout = w * h * bpp / (_USB3_BYTES_PER_S * bw * hs) + 0.0008
        return max(self._values["Exposure"] / 1e6, readout)

    def start_video(self):
        self._check()
        with self._lock:
            self._ensure_bank()
            self._streaming = True
            self._t0 = time.perf_counter()
            self._period = self.frame_period_s()
            self._next = 0  # index of next frame to deliver

    def stop_video(self):
        self._streaming = False

    def read_frame(self, out, timeout_ms):
        self._check()
        if not self._streaming:
            raise CameraError("Video capture not started")
        if self._fault == "freeze":
            time.sleep(timeout_ms / 1000)
            return False
        # Parameters changed mid-stream (exposure/gain) -> rebuild like the real camera would.
        if self._bank_key != self._bank_key_now() or abs(self._period - self.frame_period_s()) > 1e-9:
            with self._lock:
                self._ensure_bank()
                self._period = self.frame_period_s()
                self._t0 = time.perf_counter() - self._next * self._period
        now = time.perf_counter()
        newest_ready = int((now - self._t0) / self._period) - 1
        if newest_ready - self._next >= _SDK_RING_DEPTH:
            skipped = newest_ready - self._next - _SDK_RING_DEPTH + 1
            self._dropped += skipped
            self._next += skipped
        ready_at = self._t0 + (self._next + 1) * self._period
        wait = ready_at - now
        if wait > timeout_ms / 1000:
            time.sleep(timeout_ms / 1000)
            return False
        if wait > 0:
            time.sleep(wait)
        src = self._bank[self._next % len(self._bank)]
        if out.shape != src.shape or out.dtype != src.dtype:
            raise CameraError(f"Buffer {out.shape}/{out.dtype} does not match ROI {src.shape}/{src.dtype}")
        np.copyto(out, src)
        self._next += 1
        return True

    def dropped_frames(self):
        return self._dropped

    def close(self):
        self._streaming = False
        self._closed = True

    # ---------------------------------------------------------------- test hooks
    def inject_fault(self, kind: str | None = "freeze"):
        """'freeze' = stops delivering frames (USB stall); 'disconnect' = every call raises."""
        self._fault = kind

    def _check(self):
        if self._closed:
            raise CameraError("Camera closed")
        if self._fault == "disconnect":
            raise CameraError("Frame read failed: camera removed (USB disconnected?)")

    # ---------------------------------------------------------------- image synthesis
    def _make_cells(self, n=70):
        r = self._rng
        W, H = self.info["MaxWidth"], self.info["MaxHeight"]
        return {
            "x": r.uniform(0, W, n), "y": r.uniform(0, H, n),
            "sigma": r.uniform(10, 35, n), "amp": r.uniform(0.3, 1.0, n),
            "vx": r.normal(0, 6, n), "vy": r.normal(0, 6, n),
            "phase": r.uniform(0, 2 * np.pi, n),
        }

    def _bank_key_now(self):
        return (self._roi, self._values["Exposure"], self._values["Gain"], self._values["Offset"])

    def _ensure_bank(self):
        key = self._bank_key_now()
        if key == self._bank_key:
            return
        sx, sy, w, h, b, it = self._roi
        bpp = 2 if it == IMG_RAW16 else 1
        n_bank = int(np.clip(256e6 // (w * h * bpp), 2, 12))
        exposure_ms = self._values["Exposure"] / 1000
        gain_lin = 10 ** (self._values["Gain"] / 200)          # 0.1 dB steps -> amplitude
        e_per_adu = 4.0 / gain_lin                               # electrons per 12-bit ADU
        cells = self._cells
        bank = []
        yy0 = (sy + np.arange(h)) * b
        xx0 = (sx + np.arange(w)) * b
        for k in range(n_bank):
            sig = np.full((h, w), 40.0, np.float32)              # background, e-/ms
            t = k / n_bank
            for i in range(len(cells["x"])):
                cx = (cells["x"][i] + cells["vx"][i] * np.sin(2 * np.pi * t))
                cy = (cells["y"][i] + cells["vy"][i] * np.cos(2 * np.pi * t))
                s = cells["sigma"][i]
                amp = 800.0 * cells["amp"][i] * (0.7 + 0.3 * np.sin(2 * np.pi * t + cells["phase"][i]))
                xs = np.nonzero(np.abs(xx0 - cx) < 4 * s)[0]
                ys = np.nonzero(np.abs(yy0 - cy) < 4 * s)[0]
                if xs.size == 0 or ys.size == 0:
                    continue
                gx = np.exp(-0.5 * ((xx0[xs] - cx) / s) ** 2)
                gy = np.exp(-0.5 * ((yy0[ys] - cy) / s) ** 2)
                sig[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] += amp * np.outer(gy, gx)
            electrons = sig * exposure_ms * (b * b)
            electrons = electrons + self._rng.standard_normal((h, w), np.float32) * np.sqrt(electrons + 3.0 ** 2)
            adu12 = np.clip(electrons / e_per_adu + self._values["Offset"] * 4, 0, 4095)
            if it == IMG_RAW16:
                frame = (adu12.astype(np.uint16) << 4)            # ZWO left-aligns 12-bit data
            else:
                frame = (adu12 / 16).astype(np.uint8)              # top 8 bits
            bank.append(frame)
        self._bank = bank
        self._bank_key = key

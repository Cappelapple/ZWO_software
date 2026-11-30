"""Camera backends: a thin, uniform interface over the real ZWO SDK and the simulator.

The controller only talks to this interface, so the same acquisition code runs
against real hardware or the simulator.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

IMG_RAW8 = 0
IMG_RAW16 = 2


TRIGGER_MODE_NAMES = {0: "normal (free-running)", 1: "software trigger (edge)", 2: "hardware trigger, rising edge",
                      3: "hardware trigger, falling edge", 4: "software trigger (level)",
                      5: "hardware trigger, high level", 6: "hardware trigger, low level"}


def trigger_summary(info: dict) -> str:
    """Human-readable answer to 'does this camera have a trigger input?'."""
    if not info.get("IsTriggerCam"):
        return "No trigger input (free-running only)"
    hw = [m for m in info.get("TriggerModes", []) if m.startswith("hardware")]
    if hw:
        return "Hardware trigger input: YES (" + ", ".join(m.replace("hardware trigger, ", "") for m in hw) + ")"
    return "Trigger camera (software trigger only)"


class CameraError(RuntimeError):
    """Unrecoverable camera problem (disconnect, SDK failure, bad configuration)."""


class CameraBackend:
    """Interface every backend implements.

    info:     camera properties (Name, MaxWidth, MaxHeight, PixelSize, SupportedBins,
              IsCoolerCam, IsUSB3Camera, BitDepth, ElecPerADU, ...)
    controls: {control name: {MinValue, MaxValue, DefaultValue, IsWritable, ...}}
    """
    info: dict
    controls: dict

    def has(self, name: str) -> bool:
        return name in self.controls

    def get_control(self, name: str) -> int: ...
    def set_control(self, name: str, value: int) -> None: ...
    def set_roi(self, start_x: int, start_y: int, width: int, height: int, bins: int, image_type: int) -> None: ...
    def start_video(self) -> None: ...
    def stop_video(self) -> None: ...

    def read_frame(self, out: np.ndarray, timeout_ms: int) -> bool:
        """Fill `out` with the next frame. Return False on timeout; raise CameraError otherwise."""
        ...

    def dropped_frames(self) -> int: ...
    def close(self) -> None: ...

    def all_control_values(self) -> dict:
        vals = {}
        for name in self.controls:
            try:
                vals[name] = self.get_control(name)
            except Exception:  # some read-only controls error on some models
                pass
        return vals


# --------------------------------------------------------------------------- ZWO

_sdk_initialised = False


def default_sdk_path() -> str | None:
    """Locate ASICamera2.dll: $ZWO_ASI_LIB, next to the frozen exe, package dir, then CWD."""
    candidates = []
    if os.environ.get("ZWO_ASI_LIB"):
        candidates.append(Path(os.environ["ZWO_ASI_LIB"]))
    if getattr(sys, "frozen", False):
        candidates.append(Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "ASICamera2.dll")
        candidates.append(Path(sys.executable).parent / "ASICamera2.dll")
    here = Path(__file__).resolve()
    candidates += [here.parents[1] / "ASICamera2.dll", here.parents[2] / "ASICamera2.dll",
                   Path.cwd() / "ASICamera2.dll"]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def init_sdk(path: str | None = None):
    """Load the ZWO SDK once. Returns the zwoasi module."""
    global _sdk_initialised
    import zwoasi as asi
    if _sdk_initialised:
        return asi
    path = path or default_sdk_path()
    if not path:
        raise CameraError("ZWO SDK library (ASICamera2.dll) not found. Set ZWO_ASI_LIB or place it "
                          "next to the program. Use simulation mode to run without a camera.")
    try:
        asi.init(path)
    except Exception as e:
        # zwoasi raises if init() was already called successfully
        if "already" not in str(e).lower():
            raise CameraError(f"Could not load ZWO SDK from {path}: {e}") from e
    _sdk_initialised = True
    log.info("ZWO SDK loaded from %s", path)
    return asi


def list_zwo_cameras(sdk_path: str | None = None) -> list[str]:
    asi = init_sdk(sdk_path)
    return list(asi.list_cameras())


class ZwoBackend(CameraBackend):
    def __init__(self, index: int = 0, sdk_path: str | None = None):
        self.asi = init_sdk(sdk_path)
        n = self.asi.get_num_cameras()
        if n == 0:
            raise CameraError("No ZWO cameras detected on USB.")
        if index >= n:
            raise CameraError(f"Camera index {index} requested but only {n} camera(s) found.")
        try:
            self.cam = self.asi.Camera(index)
        except Exception as e:
            raise CameraError(f"Could not open camera {index}: {e}") from e
        self.info = self.cam.get_camera_property()
        self.controls = self.cam.get_controls()
        self._ids = {name: c["ControlType"] for name, c in self.controls.items()}
        self._lib = self.asi.zwolib
        self._id = self.cam.id
        self._get_video = self._lib.ASIGetVideoData
        self._char_p = ctypes.POINTER(ctypes.c_char)
        self.info["TriggerModes"] = []
        if self.info.get("IsTriggerCam"):
            try:
                modes = self.cam.get_camera_support_mode()["SupportedCameraMode"]
                for m in modes:
                    if m < 0:  # ASI_MODE_END
                        break
                    self.info["TriggerModes"].append(TRIGGER_MODE_NAMES.get(m, f"mode {m}"))
            except Exception as e:
                log.debug("trigger mode query failed: %s", e)
        try:
            # Serial number is in newer SDKs only.
            sn = ctypes.c_ubyte * 8
            buf = sn()
            if hasattr(self._lib, "ASIGetSerialNumber") and self._lib.ASIGetSerialNumber(self._id, buf) == 0:
                self.info["SerialNumber"] = bytes(buf).hex().upper()
        except Exception:
            pass

    def get_control(self, name):
        return int(self.cam.get_control_value(self._ids[name])[0])

    def set_control(self, name, value):
        if name not in self._ids:
            raise CameraError(f"Camera has no '{name}' control")
        try:
            self.cam.set_control_value(self._ids[name], int(value))
        except Exception as e:
            raise CameraError(f"Setting {name}={value} rejected: {e}") from e

    def set_roi(self, start_x, start_y, width, height, bins, image_type):
        try:
            self.cam.set_roi_format(width, height, bins, image_type)
            self.cam.set_roi_start_position(start_x, start_y)
        except Exception as e:
            raise CameraError(f"ROI {width}x{height} bin{bins} rejected: {e}") from e

    def start_video(self):
        self.cam.start_video_capture()

    def stop_video(self):
        try:
            self.cam.stop_video_capture()
        except Exception:
            pass

    def read_frame(self, out, timeout_ms):
        # Call the SDK directly so it writes straight into our numpy buffer (zwoasi
        # only accepts a bytearray, which would cost an extra copy per frame).
        r = self._get_video(self._id, out.ctypes.data_as(self._char_p), out.nbytes, int(timeout_ms))
        if r == 0:
            return True
        if r == 11:  # ASI_ERROR_TIMEOUT
            return False
        names = {4: "camera closed", 5: "camera removed (USB disconnected?)", 13: "buffer too small",
                 12: "invalid sequence", 16: "general SDK error"}
        raise CameraError(f"Frame read failed: {names.get(r, f'SDK error {r}')}")

    def dropped_frames(self):
        try:
            return int(self.cam.get_dropped_frames())
        except Exception:
            return 0

    def close(self):
        try:
            self.cam.close()
        except Exception:
            pass

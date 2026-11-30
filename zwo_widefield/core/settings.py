"""Plain dataclasses describing camera configuration and a recording run.

These are deliberately Qt-free and JSON-serialisable so they can be saved as
presets, written into every run's metadata, and reused by a host application.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

RUN_KINDS = ("KINETICS", "DARK", "BIAS", "FLAT")
FILE_FORMATS = ("tiff", "fits")


@dataclass
class CameraSettings:
    width: int = 2048            # ROI width in (binned) pixels
    height: int = 2048           # ROI height in (binned) pixels
    binning: int = 1
    bit_depth: int = 8           # 8 or 16
    exposure_us: int = 500
    gain: int = 120
    auto_gain: bool = False      # only active during live preview, never while recording
    cooler_on: bool = True
    target_temp_c: int = -10
    high_speed_mode: bool = True  # ZWO "HighSpeedMode" (faster ADC, where supported)
    bandwidth: int = 100          # USB bandwidth % (clamped to the camera's maximum)
    warmup_rate_c_per_min: float = 5.0  # gradual cooler warm-up before power-off


@dataclass
class RunSettings:
    frames: int = 600             # number of frames SAVED (after averaging)
    interval_s: float = 0.0       # 0 = as fast as the camera can go
    average: int = 1              # raw frames averaged into each saved frame
    output_dir: str = str(Path.home() / "Documents" / "Widefield_Data")
    name: str = "Cell_Trial"
    kind: str = "KINETICS"        # KINETICS, DARK, BIAS, FLAT
    file_format: str = "tiff"     # tiff (ImageJ stack, split <4 GB) or fits (one file per frame)
    ram_budget_gb: float = 2.0    # RAM used to buffer frames the disk hasn't written yet
    magnification: float = 1.0    # total optical magnification, for pixel size at the sample
    notes: str = ""

    @property
    def raw_frames(self) -> int:
        return self.frames * self.average


@dataclass
class AppSettings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    run: RunSettings = field(default_factory=RunSettings)

    def to_dict(self) -> dict:
        return {"camera": asdict(self.camera), "run": asdict(self.run)}

    @classmethod
    def from_dict(cls, d: dict) -> "AppSettings":
        return cls(camera=_load(CameraSettings, d.get("camera", {})),
                   run=_load(RunSettings, d.get("run", {})))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "AppSettings":
        d = json.loads(Path(path).read_text())
        # Also accept a run's metadata.json, which nests settings under "settings".
        return cls.from_dict(d.get("settings", d))


def _load(cls, d: dict):
    """Build a dataclass from a dict, ignoring unknown keys (forward/backward compatible)."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})

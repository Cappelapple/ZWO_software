"""Load recorded runs into Python for analysis.

    from zwo_widefield.io import load_run
    run = load_run(r"D:/data/KINETICS_Cell_Trial_20261130_114226")
    run.data            # (T, Y, X) array; memory-mapped, so huge runs open instantly
    run.times           # (T,) seconds, time of each saved frame (first raw frame of its group)
    run.meta            # everything from metadata.json
    run.exposure_s, run.gain, run.pixel_size_um, run.adu_scale
    adu = run.to_adu(run.data[10])   # undo 16-bit left-alignment -> true ADC counts (float32)

Only numpy + tifffile are needed (astropy for FITS runs). No ImageJ involved.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class StackedParts:
    """Read-only (T, Y, X) view over several memory-mapped TIFF parts, indexed like an array."""

    def __init__(self, parts: list[np.ndarray]):
        self.parts = parts
        self._starts = np.cumsum([0] + [len(p) for p in parts])
        self.shape = (int(self._starts[-1]), *parts[0].shape[1:])
        self.dtype = parts[0].dtype
        self.ndim = 3

    def __len__(self):
        return self.shape[0]

    def _frame(self, i: int) -> np.ndarray:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self._starts, i, side="right") - 1)
        return self.parts[k][i - self._starts[k]]

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, (int, np.integer)):
            out = self._frame(int(key))
            return out[rest] if rest else out
        idx = np.arange(len(self))[key]
        out = np.stack([self._frame(int(i)) for i in idx])
        return out[(slice(None), *rest)] if rest else out

    def __array__(self, dtype=None, copy=None):
        a = np.concatenate([np.asarray(p) for p in self.parts])
        return a.astype(dtype) if dtype is not None else a


@dataclass
class Run:
    path: Path
    meta: dict
    data: np.ndarray | StackedParts
    times: np.ndarray
    raw_frames_per_frame: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def exposure_s(self) -> float:
        return self.meta["start"]["exposure_us"] / 1e6

    @property
    def gain(self) -> int:
        return self.meta["start"]["gain"]

    @property
    def pixel_size_um(self) -> float | None:
        return self.meta["pixel_size_um"]["sample"]

    @property
    def adu_scale(self) -> int:
        """ZWO left-aligns 12/14-bit data in 16-bit frames; divide by this for true ADC counts."""
        roi, cam = self.meta["roi"], self.meta["camera"]
        if roi["image_type"] == "RAW16":
            return 2 ** max(0, 16 - int(cam.get("BitDepth", 16)))
        return 1

    def to_adu(self, frames) -> np.ndarray:
        return np.asarray(frames, dtype=np.float32) / self.adu_scale

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return (f"Run({self.path.name}: {self.data.shape} {self.data.dtype}, status={self.meta.get('status')}, "
                f"exposure={self.exposure_s * 1e3:g} ms, gain={self.gain})")


def load_run(path: str | Path, memmap: bool = True) -> Run:
    """Load a run folder written by zwo_widefield (TIFF or FITS)."""
    import tifffile

    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    times, nraw = np.array([]), np.array([])
    csv_path = path / "frames.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        times = np.array([float(r["t_first_s"]) for r in rows])
        nraw = np.array([int(r["raw_frames_averaged"]) for r in rows])

    tifs = sorted(p for p in path.glob("*.tif") if p.is_file())
    fits_files = sorted(path.glob("*.fits"))
    if tifs:
        def read(p):
            if memmap:
                try:
                    a = tifffile.memmap(p, mode="r")
                except ValueError:  # not memory-mappable (shouldn't happen for our files)
                    a = tifffile.imread(p)
            else:
                a = tifffile.imread(p)
            return a if a.ndim == 3 else a[None]
        parts = [read(p) for p in tifs]
        data = parts[0] if len(parts) == 1 else StackedParts(parts)
    elif fits_files:
        from astropy.io import fits
        data = np.stack([fits.getdata(p) for p in fits_files])
    else:
        raise FileNotFoundError(f"No .tif or .fits data in {path}")
    return Run(path=path, meta=meta, data=data, times=times, raw_frames_per_frame=nraw)


def list_runs(folder: str | Path) -> list[Path]:
    """All run folders (containing metadata.json) under `folder`, oldest first."""
    return sorted((p.parent for p in Path(folder).rglob("metadata.json")), key=lambda p: p.stat().st_mtime)

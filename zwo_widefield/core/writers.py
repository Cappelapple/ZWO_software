"""Streaming frame writers. Frames are written one at a time as they arrive, so a
run's length is limited by disk space, not RAM.

TIFF: ImageJ/Fiji hyperstacks (T axis, frame interval and µm pixel size set),
      split into parts below ImageJ's 4 GB limit. Run metadata is embedded as the
      ImageJ "Info" property (Image > Show Info in Fiji).
FITS: one file per frame with standard astronomy-style header keywords.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

MAX_TIFF_BYTES = 3_800_000_000  # stay under ImageJ's 4 GiB classic-TIFF limit


class TiffStackWriter:
    def __init__(self, folder: Path, stem: str, frame_shape, dtype, *, total_frames: int,
                 interval_s: float, pixel_um: float | None, info: dict):
        self.folder, self.stem = Path(folder), stem
        self.dtype = np.dtype(dtype)
        frame_bytes = int(np.prod(frame_shape)) * self.dtype.itemsize
        self.frames_per_file = max(1, MAX_TIFF_BYTES // frame_bytes)
        self.single_file = total_frames <= self.frames_per_file
        self.interval_s = interval_s
        self.pixel_um = pixel_um
        self.info_text = json.dumps(info, indent=1, default=str)
        self.files: list[str] = []
        self._tw = None
        self._n_in_file = 0
        self._shape = tuple(frame_shape)

    def _open_next(self):
        self._close_current()
        part = len(self.files) + 1
        name = f"{self.stem}.tif" if self.single_file else f"{self.stem}_part{part:03d}.tif"
        path = self.folder / name
        self.files.append(str(path))
        self._tw = tifffile.TiffWriter(path, imagej=True)
        self._n_in_file = 0

    def write(self, frame: np.ndarray):
        if self._tw is None or self._n_in_file >= self.frames_per_file:
            self._open_next()
        kw = {}
        if self._n_in_file == 0:
            kw["metadata"] = {"Info": self.info_text}
            if self.pixel_um:
                kw["resolution"] = (1.0 / self.pixel_um, 1.0 / self.pixel_um)
        self._tw.write(frame, contiguous=True, **kw)
        self._n_in_file += 1

    def _close_current(self):
        if self._tw is None:
            return
        self._tw.close()
        self._tw = None
        # tifffile labels an appended N-frame stack as channels; relabel it as time points.
        md = {"axes": "TYX"}
        if self.interval_s > 0:
            md["finterval"] = self.interval_s
        if self.pixel_um:
            md["unit"] = "um"
        n = self._n_in_file
        desc = tifffile.imagej_description((n, *self._shape), **md)
        tifffile.tiffcomment(self.files[-1], desc)

    def close(self):
        self._close_current()

    def update_info(self, info: dict):
        """Embedded Info is written with the first frame of each part; keep it current for later parts."""
        self.info_text = json.dumps(info, indent=1, default=str)


class FitsWriter:
    def __init__(self, folder: Path, stem: str, header: dict):
        from astropy.io import fits  # imported lazily: astropy is slow to import
        self._fits = fits
        self.folder, self.stem = Path(folder), stem
        self.header = header
        self.files: list[str] = []
        self._i = 0

    def write(self, frame: np.ndarray, extra: dict | None = None):
        self._i += 1
        hdu = self._fits.PrimaryHDU(frame)
        for k, v in {**self.header, **(extra or {})}.items():
            if v is None:
                continue
            hdu.header[k] = v
        path = self.folder / f"{self.stem}_{self._i:06d}.fits"
        hdu.writeto(path, overwrite=True)
        self.files.append(str(path))

    def close(self):
        pass


def fits_header(meta: dict) -> dict:
    """Standard FITS keywords (as used by most astronomy/microscopy FITS readers)."""
    cam, roi, s = meta["camera"], meta["roi"], meta["settings"]["camera"]
    return {
        "INSTRUME": cam.get("Name"),
        "CAMSN": cam.get("SerialNumber"),
        "EXPTIME": s["exposure_us"] / 1e6,
        "GAIN": meta["start"]["gain"],
        "OFFSET": meta["start"]["controls"].get("Offset"),
        "CCD-TEMP": meta["start"]["temperature_c"],
        "SET-TEMP": s["target_temp_c"] if s["cooler_on"] else None,
        "XBINNING": roi["bins"], "YBINNING": roi["bins"],
        "XORGSUBF": roi["start_x"], "YORGSUBF": roi["start_y"],
        "XPIXSZ": cam.get("PixelSize", 0) * roi["bins"],
        "YPIXSZ": cam.get("PixelSize", 0) * roi["bins"],
        "IMAGETYP": meta["settings"]["run"]["kind"],
        "AVERAGED": meta["settings"]["run"]["average"],
        "DATE-OBS": meta["start"]["time_utc"],
        "SWCREATE": f"zwo_widefield {meta['software']['version']}",
    }

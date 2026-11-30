"""Measure the camera's real frame rate for several image formats, so you can see
what limits speed on *your* camera and USB port.

    python -m zwo_widefield.core.speedtest            # real camera 0
    python -m zwo_widefield.core.speedtest --sim      # simulator
(or Tools ▸ Speed test in the GUI)

Exposure is set to the camera minimum during the test so the numbers show the
readout/USB limit; your real FPS can't exceed 1 / exposure on top of that.
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace

from .controller import CameraController
from .settings import CameraSettings

log = logging.getLogger("zwo_widefield")


def _configs(ctl: CameraController):
    s = ctl.settings
    info = ctl.backend.info
    full_w, full_h = info["MaxWidth"] - info["MaxWidth"] % 8, info["MaxHeight"] - info["MaxHeight"] % 2
    w, h = s.width, s.height
    out = []
    for bits in (8, 16):
        out += [
            (f"current {w}×{h}", replace(s, bit_depth=bits)),
            (f"half height {w}×{h // 2}", replace(s, bit_depth=bits, height=h // 2)),
            (f"half width {w // 2}×{h}", replace(s, bit_depth=bits, width=w // 2)),
        ]
    out.append(("full sensor", replace(s, bit_depth=8, width=full_w, height=full_h)))
    if 2 in info.get("SupportedBins", []):
        out.append(("2×2 binning", replace(s, bit_depth=8, binning=2, width=w // 2, height=h // 2)))
    if ctl.backend.has("HighSpeedMode"):
        out.append((f"current, high-speed {'OFF' if s.high_speed_mode else 'ON'}",
                    replace(s, bit_depth=8, high_speed_mode=not s.high_speed_mode)))
    return out


def _settle(ctl: CameraController, window: float = 0.5, timeout: float = 6.0):
    """Wait until the frame rate is stable (after a format change the stream needs a moment)."""
    t_end = time.perf_counter() + timeout
    time.sleep(0.3)
    prev = None
    while time.perf_counter() < t_end:
        f0 = ctl.frames_seen
        time.sleep(window)
        n = ctl.frames_seen - f0
        if prev is not None and n > 0 and abs(n - prev) <= max(1, 0.05 * prev):
            return
        prev = n


def run_speed_test(ctl: CameraController, seconds: float = 2.0) -> list[dict]:
    """Requires a connected, idle controller. Restores the original settings afterwards."""
    if not ctl.connected or ctl.recording:
        raise RuntimeError("Connect the camera and stop any recording first.")
    original = ctl.settings
    min_exp = int(ctl.backend.controls["Exposure"]["MinValue"])
    rows = []
    try:
        ctl.start_live().result(10)
        for label, cs in _configs(ctl):
            cs = replace(cs, exposure_us=min_exp, auto_gain=False)
            applied = ctl.apply_settings(cs).result(15)
            _settle(ctl)
            f0, d0, t0 = ctl.frames_seen, ctl._dropped_now, time.perf_counter()
            time.sleep(seconds)
            f1, d1, t1 = ctl.frames_seen, ctl._dropped_now, time.perf_counter()
            fps = (f1 - f0) / (t1 - t0)
            bpp = 1 if applied.bit_depth == 8 else 2
            mb_s = fps * applied.width * applied.height * bpp / 1e6
            row = {"test": label, "size": f"{applied.width}×{applied.height}", "bits": applied.bit_depth,
                   "bin": applied.binning, "fps": round(fps, 1), "MB/s": round(mb_s), "dropped": d1 - d0}
            rows.append(row)
            log.info("Speed test  %-28s %10s %2d-bit bin%d  →  %6.1f fps  (%4.0f MB/s, dropped %d)",
                     label, row["size"], row["bits"], row["bin"], fps, mb_s, d1 - d0)
    finally:
        ctl.apply_settings(original).result(15)
    _interpret(rows)
    return rows


def _interpret(rows: list[dict]):
    """Log a plain-language reading of the results."""
    def get(prefix, bits=8):
        return next((r for r in rows if r["test"].startswith(prefix) and r["bits"] == bits), None)
    cur, hh, hw = get("current"), get("half height"), get("half width")
    cur16 = get("current", 16)
    if not cur:
        return
    if hh and hw:
        if hh["fps"] > 1.5 * cur["fps"] and hw["fps"] < 1.25 * cur["fps"]:
            log.info("→ FPS depends on the number of ROWS (sensor readout limit): reduce HEIGHT, not width.")
        elif hh["fps"] > 1.5 * cur["fps"] and hw["fps"] > 1.5 * cur["fps"]:
            log.info("→ FPS scales with total pixels (USB data limit): smaller ROI or 8-bit help equally.")
    if cur16 and cur["fps"] > 1.6 * cur16["fps"]:
        log.info("→ 8-bit is much faster than 16-bit here: USB bandwidth is a bottleneck.")
    if cur["MB/s"] < 150:
        log.info("→ Data rate is low (<150 MB/s): check the camera is on a USB3 port directly on the PC (no hub/extension).")
    if any(r["dropped"] for r in rows):
        log.info("→ Frames were dropped: try USB bandwidth 80–90 % or a different USB3 port/controller.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="use the simulated camera")
    p.add_argument("--index", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--height", type=int, default=2048)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ctl = CameraController()
    try:
        ctl.connect(index=a.index, simulate=a.sim,
                    settings=CameraSettings(width=a.width, height=a.height, cooler_on=False)).result(30)
        run_speed_test(ctl)
    finally:
        ctl.shutdown()


if __name__ == "__main__":
    main()

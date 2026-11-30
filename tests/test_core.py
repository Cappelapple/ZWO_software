"""Core acquisition tests against the simulated camera (no hardware needed)."""
import json
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile

from zwo_widefield.core import AppSettings, CameraController, CameraError, CameraSettings, RunSettings

SMALL = CameraSettings(width=512, height=256, bit_depth=8, exposure_us=1000, gain=100)


@pytest.fixture
def ctl():
    c = CameraController()
    c.connect(simulate=True, settings=SMALL).result(10)
    yield c
    c.shutdown()


def record(ctl, tmp_path, timeout=30, **kw):
    done = []
    ctl.add_listener(lambda name, p: done.append(p) if name == "recording_finished" else None)
    rs = RunSettings(output_dir=str(tmp_path), name="t", **kw)
    path = Path(ctl.start_recording(rs).result(10))
    t0 = time.time()
    while not done and time.time() - t0 < timeout:
        time.sleep(0.02)
    assert done, "recording did not finish"
    return path, done[0]


def test_roi_is_clamped_and_aligned(ctl):
    cs = ctl.apply_settings(CameraSettings(width=99999, height=1001, binning=2)).result(10)
    assert cs.width == (4144 // 2) - (4144 // 2) % 8
    assert cs.height == 1000


def test_live_preview_and_fps(ctl):
    time.sleep(1.3)
    img, seq = ctl.latest_preview()
    assert img is not None and img.shape == (256, 512) and img.dtype == np.uint8
    assert seq > 5
    assert ctl.stream_fps > 100  # 1 ms exposure on a small ROI


def test_tiff_run_with_metadata(ctl, tmp_path):
    path, summary = record(ctl, tmp_path, frames=40)
    assert summary["status"] == "completed", summary
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["results"]["saved_frames"] == 40
    for key in ("camera", "roi", "settings", "start", "end", "temperature_log", "pixel_size_um"):
        assert key in meta
    assert meta["start"]["gain"] == 100 and meta["settings"]["camera"]["exposure_us"] == 1000
    with tifffile.TiffFile(path / "t.tif") as t:
        assert t.series[0].shape == (40, 256, 512)
        assert t.series[0].axes == "TYX"
        assert json.loads(t.imagej_metadata["Info"])["roi"]["width"] == 512
    lines = (path / "frames.csv").read_text().strip().splitlines()
    assert len(lines) == 41
    # settings can be re-loaded from a run
    assert AppSettings.load(path / "metadata.json").camera.width == 512


def test_16bit_and_averaging(ctl, tmp_path):
    ctl.apply_settings(CameraSettings(width=256, height=256, bit_depth=16, exposure_us=1000)).result(10)
    path, summary = record(ctl, tmp_path, frames=10, average=4)
    assert summary["status"] == "completed"
    assert summary["results"]["raw_frames_captured"] == 40
    data = tifffile.imread(path / "t.tif")
    assert data.shape == (10, 256, 256) and data.dtype == np.float32
    # averaged data keeps fractional precision (not truncated back to integers)
    assert np.any(data % 16 != 0)


def test_interval_pacing(ctl, tmp_path):
    path, summary = record(ctl, tmp_path, frames=10, interval_s=0.05)
    r = summary["results"]
    assert summary["status"] == "completed"
    assert abs(r["interval_mean_s"] - 0.05) < 0.005, r


def test_fits_output(ctl, tmp_path):
    from astropy.io import fits
    path, summary = record(ctl, tmp_path, frames=3, file_format="fits")
    files = sorted(path.glob("*.fits"))
    assert len(files) == 3
    h = fits.getheader(files[0])
    assert h["EXPTIME"] == pytest.approx(0.001) and h["GAIN"] == 100 and h["XBINNING"] == 1


def test_abort(ctl, tmp_path):
    done = []
    ctl.add_listener(lambda n, p: done.append(p) if n == "recording_finished" else None)
    ctl.start_recording(RunSettings(output_dir=str(tmp_path), name="a", frames=100000)).result(10)
    time.sleep(0.3)
    ctl.abort_recording()
    t0 = time.time()
    while not done and time.time() - t0 < 10:
        time.sleep(0.02)
    assert done and done[0]["status"] == "aborted"
    assert 0 < done[0]["results"]["saved_frames"] < 100000
    # stream keeps running for preview after an abort
    assert ctl.streaming


def test_watchdog_on_frozen_camera(ctl, tmp_path):
    errors = []
    ctl.add_listener(lambda n, p: errors.append(p) if n == "error" else None)
    ctl._watchdog_s = 0.5
    ctl.backend.inject_fault("freeze")
    path, summary = record(ctl, tmp_path, frames=100000)
    assert summary["status"] == "error"
    assert any("No frames" in e for e in errors)
    assert not ctl.streaming


def test_small_ram_budget_reports_overruns_not_silence(ctl, tmp_path, monkeypatch):
    # Make the "disk" artificially slow so the 4-frame RAM pool overflows.
    from zwo_widefield.core import writers
    orig = writers.TiffStackWriter.write
    monkeypatch.setattr(writers.TiffStackWriter, "write", lambda self, f: (time.sleep(0.02), orig(self, f)))
    path, summary = record(ctl, tmp_path, frames=60, ram_budget_gb=1e-9)
    assert summary["status"] == "completed"
    assert summary["results"]["buffer_overruns"] > 0
    assert any("RAM buffer" in p for p in summary["problems"])


def test_settings_locked_while_recording(ctl, tmp_path):
    ctl.start_recording(RunSettings(output_dir=str(tmp_path), name="l", frames=100000)).result(10)
    with pytest.raises(CameraError):
        ctl.apply_settings(CameraSettings(width=128, height=128)).result(10)
    ctl.abort_recording()


def test_cooler_sim_cools(ctl):
    ctl.apply_settings(CameraSettings(width=512, height=256, cooler_on=True, target_temp_c=-5)).result(10)
    t = ctl.backend.get_control("Temperature") / 10
    time.sleep(1.2)
    assert ctl.backend.get_control("Temperature") / 10 < t


def test_target_temp_adjustable_while_recording(ctl, tmp_path):
    errors = []
    ctl.add_listener(lambda n, p: errors.append(p) if n == "error" else None)
    ctl.start_recording(RunSettings(output_dir=str(tmp_path), name="c", frames=100000)).result(10)
    ctl.set_target_temp(-15).result(10)
    assert ctl.backend.get_control("TargetTemp") == -15 and not errors
    ctl.abort_recording()


def _cold_sim(ctl, monkeypatch, end_c=0.0):
    from zwo_widefield.core import controller as cmod
    monkeypatch.setattr(cmod, "WARMUP_TARGET_C", end_c)
    ctl.apply_settings(CameraSettings(width=512, height=256, cooler_on=True, target_temp_c=-10,
                                      warmup_rate_c_per_min=60)).result(10)
    ctl.backend._temp = -10.0
    ctl.backend.cooler_tau_s = 0.5
    time.sleep(1.2)  # let telemetry see the cold sensor


def test_warm_up_ramps_then_cooler_off(ctl, monkeypatch):
    _cold_sim(ctl, monkeypatch)
    inner = ctl.warm_up().result(10)
    assert ctl.warming
    assert inner.result(30) == "completed"
    assert not ctl.warming and ctl.backend.get_control("CoolerOn") == 0
    assert ctl.connected


def test_disconnect_with_warm_up(ctl, monkeypatch):
    _cold_sim(ctl, monkeypatch)
    events = []
    ctl.add_listener(lambda n, p: events.append(n))
    ctl.disconnect(warm_up=True).result(10)
    t0 = time.time()
    while "disconnected" not in events and time.time() - t0 < 30:
        time.sleep(0.05)
    assert events.index("warm_up_started") < events.index("warm_up_done") < events.index("disconnected")


def test_grab_and_snapshot(ctl, tmp_path):
    import tifffile
    a = ctl.grab_frame().result(10)
    assert a.shape == (256, 512) and a.dtype == np.uint8
    m = ctl.grab_frame(average=4).result(10)
    assert m.dtype == np.float32
    p = Path(ctl.snapshot(str(tmp_path), "snap").result(10))
    assert p.parent.name == "Snapshots" and p.exists() and p.with_suffix(".json").exists()
    assert tifffile.imread(p).shape == (256, 512)


def test_load_run_for_analysis(ctl, tmp_path):
    from zwo_widefield.io import load_run
    path, _ = record(ctl, tmp_path, frames=25)
    run = load_run(path)
    assert run.data.shape == (25, 256, 512) and isinstance(run.data, np.memmap)
    assert run.times.shape == (25,) and np.all(np.diff(run.times) > 0)
    assert run.gain == 100 and run.exposure_s == pytest.approx(0.001) and run.adu_scale == 1


def test_load_run_multi_part_and_adu(ctl, tmp_path, monkeypatch):
    from zwo_widefield.core import writers
    from zwo_widefield.io import StackedParts, load_run
    monkeypatch.setattr(writers, "MAX_TIFF_BYTES", 256 * 256 * 2 * 7)  # force 7 frames per part
    ctl.apply_settings(CameraSettings(width=256, height=256, bit_depth=16, exposure_us=1000)).result(10)
    path, _ = record(ctl, tmp_path, frames=20)
    assert len(list(path.glob("*_part*.tif"))) == 3
    run = load_run(path)
    assert isinstance(run.data, StackedParts) and run.data.shape == (20, 256, 256)
    assert run.data[7].shape == (256, 256) and run.data[5:9].shape == (4, 256, 256)
    assert np.asarray(run.data).shape == (20, 256, 256)
    assert run.adu_scale == 16 and run.to_adu(run.data[0]).max() <= 4095


def test_trigger_summary():
    from zwo_widefield.core import trigger_summary
    assert "No trigger" in trigger_summary({"IsTriggerCam": False})
    assert "YES" in trigger_summary({"IsTriggerCam": True,
                                     "TriggerModes": ["normal (free-running)", "hardware trigger, rising edge"]})

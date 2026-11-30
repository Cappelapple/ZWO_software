# zwo_widefield

High-speed ZWO ASI camera acquisition for widefield microscopy.

- **Qt-free core** (`zwo_widefield.core`): camera control, threaded acquisition and disk streaming. You can script it or embed it in another program.
- **Optional GUI** (`zwo_widefield.gui`): `AcquisitionWidget` is a single `QWidget` you can drop into a host app (e.g. pyrpoc), or run on its own.
- **Simulator**: the whole program runs without a camera. It models realistic frame timing, USB limits, dropped frames, the cooler and noise.

## Quick start

```powershell
py -3.14 -m venv .venv
.venv\Scripts\pip install -e ".[all,dev]"

.venv\Scripts\python -m zwo_widefield --sim     # GUI, simulator preselected
.venv\Scripts\python -m zwo_widefield           # GUI, real camera
.venv\Scripts\python -m pytest                  # tests (no hardware needed)
```

The ZWO SDK library `ASICamera2.dll` is looked up in this order: `$ZWO_ASI_LIB`, next to the exe, the package folder, the repo root, then the current directory.

Build a Windows exe in a separate environment without pytest. PyInstaller's astropy hook breaks when pytest is installed alongside it.

```powershell
py -3.14 -m venv .venv-build
.venv-build\Scripts\pip install ".[all]" pyinstaller
.venv-build\Scripts\pyinstaller --noconfirm zwo_widefield.spec   # -> dist\ZWO_Widefield\ZWO_Widefield.exe
```

## How acquisition works

```
camera thread ── read_frame() into a preallocated buffer ──► queue ──► writer thread ──► disk
      │   (the SDK writes into the buffer directly, no copy)             (averaging, TIFF/FITS)
      └─ every 40 ms: copy of the latest frame ──► GUI preview (never blocks capture)
```

- **One thread owns the camera.** GUI actions are queued and run between frames, so the GUI never waits on USB and nothing else calls the SDK at the same time.
- **The video stream keeps running** between preview and recording. Starting a recording just begins keeping frames, so there's no stream restart delay.
- **The RAM buffer is a fixed pool.** Frames go to disk as they arrive, so run length is limited by disk space, not RAM. The pool only absorbs disk hiccups. If it fills up, the lost frames are counted as *buffer overruns*.
- **Interval mode** keeps the camera free-running and saves the first frame after each scheduled time point. The schedule doesn't drift, and there's no per-frame trigger delay.
- **A watchdog** stops the stream with an error if no frame arrives for `max(3 s, 3×exposure + 2 s)`, instead of hanging.

### Getting the most speed

| What limits FPS | What to do |
|---|---|
| Data per frame (USB3 carries roughly 350–400 MB/s) | Smaller ROI, 8-bit, or 2×2 binning. FPS scales roughly with 1/(pixels × bytes). |
| Exposure | The frame rate can't exceed 1/exposure. |
| USB port or hub | Use a USB3 port directly on the PC. The app warns if the camera is on USB2. |
| Disk | Watch "RAM buffer %" while recording. If it climbs, the disk is too slow: use a local NVMe drive (not OneDrive or a network drive), or raise the RAM buffer for short bursts. |

## Output

Each run creates `<Data folder>/<TYPE>_<name>_<YYYYmmdd_HHMMSS>/` containing:

| File | Contents |
|---|---|
| `<name>.tif` (or `_part001.tif`, `_part002.tif`, … above about 3.8 GB) | Multi-frame TIFF (T, Y, X), uncompressed, so it can be memory-mapped. Run metadata is embedded in the file as well as in `metadata.json`. |
| `<name>_000001.fits`, … | (FITS mode) one file per frame, with `EXPTIME`, `GAIN`, `CCD-TEMP`, `XBINNING`, `DATE-OBS`, `FRAMENUM`, `TIMESTMP`, … |
| `metadata.json` | Everything about the run: camera model, serial and sensor info; ROI and binning; every control value at the start; all settings; temperature at start and end plus a temperature log; achieved FPS, interval mean and standard deviation; dropped frames and overruns; status (completed, aborted or error). It's written when the run starts and updated at the end. **Load preset…** accepts this file to repeat a run. |
| `frames.csv` | One row per saved frame: time of its first and last raw frame (host arrival time, seconds) and how many raw frames were averaged. |

With **averaging** on, each saved frame is the float32 mean of N consecutive raw frames. Saving the mean as an integer would throw away the extra precision that averaging gains.

### Calibration run types

- **DARK**: same exposure and gain as your data, light path blocked.
- **BIAS**: shortest exposure (set automatically for the run), light path blocked.
- **FLAT**: an evenly lit field at roughly 30–50% of full scale.

## Loading data in Python

```python
from zwo_widefield.io import load_run, list_runs
run = load_run(r"D:/data/KINETICS_Cell_Trial_20261130_114226")
run.data          # (T, Y, X) numpy memmap: opens instantly and reads frames on demand
run.times         # (T,) seconds, time of each saved frame
run.meta          # full metadata.json as a dict
run.exposure_s, run.gain, run.pixel_size_um
adu = run.to_adu(run.data[0])   # true ADC counts (undoes the camera's 16-bit left-alignment)
```

Split runs (`_part001…`) load as a single (T, Y, X) array. FITS runs load the same way (needs astropy).

## Snapshots, cooler warm-up, trigger input

- **Snapshot** saves one fresh full-resolution frame (TIFF + JSON metadata) to `<Data folder>/Snapshots/`. From code: `controller.snapshot(folder)`, or `controller.grab_frame()` to get the array directly.
- **Warm-up**: when you disconnect or quit with a cold sensor, the app offers to raise the set point gradually (default 5 °C/min, up to 15 °C) and then switch the cooler off. It can be skipped at any time. From code: `controller.disconnect(warm_up=True)` or `controller.warm_up()`.
- **Trigger input**: on connect, the camera panel shows whether the camera reports a hardware trigger input and which modes it supports (`IsTriggerCam` and `TriggerModes` in the metadata).

## Embedding in another app

```python
from zwo_widefield.gui import AcquisitionWidget
w = AcquisitionWidget(prefer_simulator=False)
w.run_finished.connect(lambda summary: print(summary["path"]))
some_layout.addWidget(w)
# on exit: w.shutdown()
```

Or without Qt:

```python
from zwo_widefield.core import CameraController, CameraSettings, RunSettings
c = CameraController()
c.connect(simulate=True, settings=CameraSettings(width=1024, height=1024, exposure_us=2000)).result()
c.add_listener(lambda event, payload: print(event, payload if event != "connected" else ""))
c.start_recording(RunSettings(frames=500, output_dir="D:/data")).result()
...
c.shutdown()
```

## Simulator test hooks

The **Tools** menu (or `controller.backend.inject_fault("freeze" | "disconnect" | None)`) simulates a USB stall or an unplugged camera, so you can test error handling without hardware.

## Layout

```
zwo_widefield/core/   settings.py  backends.py (ZWO SDK)  simulator.py  controller.py  writers.py
zwo_widefield/gui/    widget.py (embeddable)  viewer.py  log_panel.py  app.py (standalone window)
tests/                core + headless GUI tests against the simulator
legacy/               the previous single-file scripts, kept for reference
```

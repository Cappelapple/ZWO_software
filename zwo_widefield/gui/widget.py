"""AcquisitionWidget: the complete acquisition UI as a single QWidget.

It can be embedded in another application (e.g. pyrpoc) or wrapped by app.py
as a standalone window. It owns a CameraController and never touches the camera
directly; all hardware work happens on the controller's threads.
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
                             QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ..core import (AppSettings, CameraController, CameraSettings, RunSettings, estimate, list_zwo_cameras,
                    trigger_summary)
from ..core.controller import available_ram_bytes
from .log_panel import LogPanel
from .viewer import ImageViewer

log = logging.getLogger("zwo_widefield")
SIM_LABEL = "Simulated camera (no hardware)"

KIND_HELP = {
    "KINETICS": "Normal experiment data.",
    "DARK": "Same exposure/gain as your data, with the light path blocked. Measures thermal signal + offset.",
    "BIAS": "Shortest possible exposure, light blocked. Measures the camera's fixed offset/read pattern. "
            "Exposure is set to the minimum automatically for this run.",
    "FLAT": "Evenly illuminated field (no sample structure), ~30–50% of full scale. Corrects uneven illumination.",
}


class _WheelGuard(QObject):
    """Stops number boxes / drop-downs from grabbing the mouse wheel while you scroll the
    panel. They only react to the wheel after you click into them."""
    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel and not obj.hasFocus():
            area = obj.parent()
            while area is not None and not isinstance(area, QScrollArea):
                area = area.parent()
            if area is not None:  # scroll the panel instead
                QApplication.sendEvent(area.verticalScrollBar(), ev)
            return True
        return False


class _Bridge(QObject):
    """Carries controller events (raised on worker threads) to the GUI thread."""
    event = pyqtSignal(str, object)


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def _fmt_s(s: float) -> str:
    if s < 60:
        return f"{s:.1f} s"
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


class AcquisitionWidget(QWidget):
    run_finished = pyqtSignal(dict)  # summary dict, for host applications

    def __init__(self, settings: AppSettings | None = None, controller: CameraController | None = None,
                 prefer_simulator: bool = False, parent=None):
        super().__init__(parent)
        self.ctl = controller or CameraController()
        self._bridge = _Bridge()
        self._bridge.event.connect(self._on_event)
        self.ctl.add_listener(lambda n, p: self._bridge.event.emit(n, p))
        self._prefer_sim = prefer_simulator
        self._last_seq = -1
        self._last_run_path: str | None = None
        self._pending_applies = 0
        self._build()
        self._wheel_guard = _WheelGuard(self)
        for w in self.findChildren(QAbstractSpinBox) + self.findChildren(QComboBox):
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # wheel alone doesn't give focus
            w.installEventFilter(self._wheel_guard)
        self.load_settings(settings or AppSettings())
        self.refresh_cameras()
        self._set_connected_ui(False)

        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._pull_preview)
        self._preview_timer.start(33)
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(200)

    # ================================================================ layout
    def _build(self):
        def spin(lo, hi, val, step=1, suffix="", tip=""):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setSingleStep(step)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)  # only commit on Enter / focus-out / arrows
            s.setToolTip(tip)
            return s

        def dspin(lo, hi, val, dec, step, suffix="", tip=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSingleStep(step)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            # arrows step in proportion to the value (0.1 → 0.11 …, 10 → 11 …)
            s.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            s.setToolTip(tip)
            return s

        # ---------- camera
        g_cam = QGroupBox("Camera")
        self.cmb_camera = QComboBox()
        self.btn_refresh = QPushButton("↻")
        self.btn_refresh.setFixedWidth(32)
        self.btn_refresh.setToolTip("Re-scan USB for cameras")
        self.btn_refresh.clicked.connect(self.refresh_cameras)
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setObjectName("primary")
        self.btn_connect.clicked.connect(self._toggle_connect)
        row = QHBoxLayout()
        row.addWidget(self.cmb_camera, 1)
        row.addWidget(self.btn_refresh)
        self.lbl_cam = QLabel("Not connected")
        self.lbl_cam.setWordWrap(True)
        v = QVBoxLayout(g_cam)
        v.addLayout(row)
        v.addWidget(self.btn_connect)
        v.addWidget(self.lbl_cam)

        # ---------- image format (needs stream restart)
        self.g_fmt = QGroupBox("Image format")
        self.sp_w = spin(8, 20000, 2048, 8, " px", "ROI width (binned pixels). Rounded to a multiple of 8; centred on the sensor.")
        self.sp_h = spin(2, 20000, 2048, 2, " px", "ROI height (binned pixels). Rounded to a multiple of 2; centred on the sensor.")
        self.btn_full = QPushButton("Full sensor")
        self.btn_full.clicked.connect(self._full_sensor)
        self.cmb_bin = QComboBox()
        self.cmb_bin.addItems(["1×1", "2×2", "4×4"])
        self.cmb_bin.setToolTip("Hardware binning: combines pixels — faster and more sensitive, lower resolution.")
        self.cmb_bits = QComboBox()
        self.cmb_bits.addItems(["8-bit (fastest)", "16-bit (full dynamic range)"])
        self.cmb_bits.setToolTip("8-bit halves the data per frame (≈2× faster at large ROIs) but keeps only the top 8 bits.")
        self.btn_apply_fmt = QPushButton("Apply image format")
        self.btn_apply_fmt.clicked.connect(self._apply_format)
        for w in (self.sp_w, self.sp_h):
            w.valueChanged.connect(self._format_dirty)
        for w in (self.cmb_bin, self.cmb_bits):
            w.currentIndexChanged.connect(self._format_dirty)
        f = QFormLayout(self.g_fmt)
        wh = QHBoxLayout()
        wh.addWidget(self.sp_w)
        wh.addWidget(QLabel("×"))
        wh.addWidget(self.sp_h)
        f.addRow("Size", wh)
        f.addRow("", self.btn_full)
        f.addRow("Binning", self.cmb_bin)
        f.addRow("Bit depth", self.cmb_bits)
        f.addRow(self.btn_apply_fmt)

        # ---------- exposure & gain (applied live)
        self.g_exp = QGroupBox("Exposure && gain  (applied immediately)")
        self.sp_exp = dspin(0.032, 2_000_000, 0.5, 3, 0.1, " ms",
                            "Exposure time per frame. Applied when you press Enter, click away, or use the arrows.")
        self.sp_gain = spin(0, 600, 120, 10, "", "Sensor gain (0.1 dB steps). Higher = brighter but noisier per electron.")
        self.chk_autogain = QCheckBox("Auto gain (live view only)")
        self.chk_autogain.setToolTip("Adjusts gain to keep the image at 25–55% of full scale. Frozen during recordings.")
        self.chk_hs = QCheckBox("High-speed mode")
        self.chk_hs.setToolTip("ZWO HighSpeedMode: faster ADC readout where supported (slightly more read noise).")
        self.sp_bw = spin(40, 100, 100, 5, " %", "USB bandwidth share. Lower only if frames drop on a shared/unstable USB bus.")
        self.sp_exp.valueChanged.connect(self._apply_live)
        self.sp_gain.valueChanged.connect(self._apply_live)
        self.chk_autogain.toggled.connect(self._apply_live)
        self.chk_autogain.toggled.connect(lambda on: self.sp_gain.setEnabled(not on))
        self.chk_hs.toggled.connect(self._apply_live)
        self.sp_bw.valueChanged.connect(self._apply_live)
        f = QFormLayout(self.g_exp)
        f.addRow("Exposure", self.sp_exp)
        f.addRow("Gain", self.sp_gain)
        f.addRow(self.chk_autogain)
        f.addRow(self.chk_hs)
        f.addRow("USB bandwidth", self.sp_bw)

        # ---------- cooling
        self.g_cool = QGroupBox("Cooling")
        self.chk_cooler = QCheckBox("Cooler on")
        self.sp_temp = spin(-40, 30, -10, 1, " °C", "Sensor set point. Can be changed during a recording.")
        self.lbl_temp = QLabel("— °C  ·  —% power")
        self.sp_warm = dspin(0.5, 30, 5.0, 1, 0.5, " °C/min",
                             "How fast the set point is raised before the cooler is switched off "
                             "(on disconnect / close). Slower is gentler on the sensor.")
        self.btn_warm = QPushButton("Warm up && switch cooler off")
        self.btn_warm.setToolTip("Gradually raise the sensor temperature, then turn the cooler off. Camera stays connected.")
        self.btn_warm.clicked.connect(self._warm_or_skip)
        self.chk_cooler.toggled.connect(self._apply_live)
        self.sp_temp.valueChanged.connect(self._apply_live)
        f = QFormLayout(self.g_cool)
        f.addRow(self.chk_cooler)
        f.addRow("Target", self.sp_temp)
        f.addRow("Sensor", self.lbl_temp)
        f.addRow("Warm-up rate", self.sp_warm)
        f.addRow(self.btn_warm)

        # ---------- recording
        self.g_run = QGroupBox("Recording")
        self.cmb_kind = QComboBox()
        self.cmb_kind.addItems(list(KIND_HELP))
        self.cmb_kind.currentTextChanged.connect(lambda k: self.cmb_kind.setToolTip(KIND_HELP[k]))
        self.ed_name = QLineEdit("Cell_Trial")
        self.ed_dir = QLineEdit()
        b_browse = QPushButton("…")
        b_browse.setFixedWidth(32)
        b_browse.clicked.connect(self._browse)
        drow = QHBoxLayout()
        drow.addWidget(self.ed_dir, 1)
        drow.addWidget(b_browse)
        self.cmb_format = QComboBox()
        self.cmb_format.addItems(["TIFF stack (multi-frame)", "FITS (one file per frame)"])
        self.sp_frames = spin(1, 10_000_000, 600, 100, "", "Number of frames SAVED (after averaging).")
        self.chk_interval = QCheckBox("Fixed interval")
        self.chk_interval.setToolTip("Off: save frames as fast as the camera delivers them.\n"
                                     "On: save one frame (or one averaged group) every N seconds.")
        self.sp_interval = dspin(0.001, 86_400, 0.1, 3, 0.01, " s", "Time between saved frames.")
        self.sp_interval.setEnabled(False)
        self.chk_interval.toggled.connect(self.sp_interval.setEnabled)
        self.chk_interval.toggled.connect(self._update_estimate)
        irow = QHBoxLayout()
        irow.addWidget(self.chk_interval)
        irow.addWidget(self.sp_interval, 1)
        self.sp_avg = spin(1, 256, 1, 1, "",
                           "Each saved frame = the average of this many camera frames.\n"
                           "1 = no averaging. 4 = noise drops 2× but 4× fewer saved frames per second.\n"
                           "Averaged frames are saved as 32-bit float.")
        self.sp_ram = dspin(0.25, 512, 2.0, 2, 0.5, " GB",
                            "Memory used as a safety buffer between camera and disk.\n"
                            "Frames normally go straight to disk; this only fills up if the disk is slower than the camera.\n"
                            "Bigger = longer fast bursts survive a slow disk. Doesn't change speed or file size.")
        self.sp_mag = dspin(0.01, 1000, 1.0, 2, 1, " ×",
                            "Total optical magnification (objective × tube lens). Only used to record the true pixel size\n"
                            "at the sample (µm) in the metadata. Doesn't affect the image.")
        self.ed_notes = QLineEdit()
        self.ed_notes.setPlaceholderText("sample, objective, filters, …")
        for w in (self.sp_frames, self.sp_interval, self.sp_avg, self.sp_ram):  # noqa: B007
            w.valueChanged.connect(self._update_estimate)
        f = QFormLayout(self.g_run)
        f.addRow("Type", self.cmb_kind)
        f.addRow("Name", self.ed_name)
        f.addRow("Folder", drow)
        f.addRow("Format", self.cmb_format)
        f.addRow("Frames", self.sp_frames)
        f.addRow("Timing", irow)
        f.addRow("Frames averaged", self.sp_avg)
        f.addRow("RAM safety buffer", self.sp_ram)
        f.addRow("Total magnification", self.sp_mag)
        f.addRow("Notes", self.ed_notes)
        self.lbl_est = QLabel("")
        self.lbl_est.setWordWrap(True)
        self.lbl_est.setObjectName("hint")
        f.addRow(self.lbl_est)
        prow = QHBoxLayout()
        b_save = QPushButton("Save preset…")
        b_save.clicked.connect(self._save_preset)
        b_load = QPushButton("Load preset…")
        b_load.setToolTip("Load a preset, or the metadata.json of a previous run to repeat it.")
        b_load.clicked.connect(self._load_preset)
        prow.addWidget(b_save)
        prow.addWidget(b_load)
        f.addRow(prow)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(4, 4, 8, 4)
        for g in (g_cam, self.g_fmt, self.g_exp, self.g_cool, self.g_run):
            lv.addWidget(g)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(460)

        # ---------- right: status + messages + viewer
        status = QFrame()
        status.setObjectName("card")
        sv = QVBoxLayout(status)
        top = QHBoxLayout()
        self.btn_live = QPushButton("■ Stop live")
        self.btn_live.clicked.connect(self._toggle_live)
        self.btn_record = QPushButton("● Record")
        self.btn_record.setObjectName("record")
        self.btn_record.clicked.connect(self._record_or_abort)
        self.btn_snap = QPushButton("Snapshot")
        self.btn_snap.setToolTip("Save one fresh full-resolution frame (TIFF + JSON metadata) to <folder>/Snapshots")
        self.btn_snap.clicked.connect(self._snapshot)
        self.btn_open = QPushButton("Open folder")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._open_last_folder)
        self.lbl_state = QLabel("Idle")
        self.lbl_state.setObjectName("state")
        top.addWidget(self.btn_record)
        top.addWidget(self.btn_snap)
        top.addWidget(self.btn_live)
        top.addWidget(self.lbl_state, 1)
        top.addWidget(self.btn_open)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        self.lbl_detail = QLabel("")
        self.lbl_detail.setObjectName("hint")
        self.log_panel = LogPanel()
        sv.addLayout(top)
        sv.addWidget(self.progress)
        sv.addWidget(self.lbl_detail)
        sv.addWidget(self.log_panel)

        self.viewer = ImageViewer()
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(status)
        rv.addWidget(self.viewer, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.addWidget(split)

    # ================================================================ settings <-> widgets
    def camera_settings_from_ui(self) -> CameraSettings:
        return CameraSettings(width=self.sp_w.value(), height=self.sp_h.value(),
                              binning=[1, 2, 4][self.cmb_bin.currentIndex()],
                              bit_depth=8 if self.cmb_bits.currentIndex() == 0 else 16,
                              exposure_us=int(round(self.sp_exp.value() * 1000)), gain=self.sp_gain.value(),
                              auto_gain=self.chk_autogain.isChecked(), cooler_on=self.chk_cooler.isChecked(),
                              target_temp_c=self.sp_temp.value(), high_speed_mode=self.chk_hs.isChecked(),
                              bandwidth=self.sp_bw.value(), warmup_rate_c_per_min=self.sp_warm.value())

    def run_settings_from_ui(self) -> RunSettings:
        return RunSettings(frames=self.sp_frames.value(), interval_s=self._interval_s(),
                           average=self.sp_avg.value(), output_dir=self.ed_dir.text().strip(),
                           name=self.ed_name.text().strip() or "run", kind=self.cmb_kind.currentText(),
                           file_format="tiff" if self.cmb_format.currentIndex() == 0 else "fits",
                           ram_budget_gb=self.sp_ram.value(), magnification=self.sp_mag.value(),
                           notes=self.ed_notes.text())

    def settings(self) -> AppSettings:
        return AppSettings(camera=self.camera_settings_from_ui(), run=self.run_settings_from_ui())

    def load_settings(self, s: AppSettings):
        widgets = [self.sp_w, self.sp_h, self.cmb_bin, self.cmb_bits, self.sp_exp, self.sp_gain, self.chk_autogain,
                   self.chk_cooler, self.sp_temp, self.chk_hs, self.sp_bw, self.sp_warm]
        for w in widgets:
            w.blockSignals(True)
        c = s.camera
        self.sp_w.setValue(c.width)
        self.sp_h.setValue(c.height)
        self.cmb_bin.setCurrentIndex({1: 0, 2: 1, 4: 2}.get(c.binning, 0))
        self.cmb_bits.setCurrentIndex(0 if c.bit_depth == 8 else 1)
        self.sp_exp.setValue(c.exposure_us / 1000)
        self.sp_gain.setValue(c.gain)
        self.chk_autogain.setChecked(c.auto_gain)
        self.sp_gain.setEnabled(not c.auto_gain)
        self.chk_cooler.setChecked(c.cooler_on)
        self.sp_temp.setValue(c.target_temp_c)
        self.chk_hs.setChecked(c.high_speed_mode)
        self.sp_bw.setValue(c.bandwidth)
        self.sp_warm.setValue(c.warmup_rate_c_per_min)
        for w in widgets:
            w.blockSignals(False)
        r = s.run
        self.sp_frames.setValue(r.frames)
        self.chk_interval.setChecked(r.interval_s > 0)
        if r.interval_s > 0:
            self.sp_interval.setValue(r.interval_s)
        self.sp_avg.setValue(r.average)
        self.ed_dir.setText(r.output_dir)
        self.ed_name.setText(r.name)
        self.cmb_kind.setCurrentText(r.kind if r.kind in KIND_HELP else "KINETICS")
        self.cmb_format.setCurrentIndex(0 if r.file_format == "tiff" else 1)
        self.sp_ram.setValue(r.ram_budget_gb)
        self.sp_mag.setValue(r.magnification)
        self.ed_notes.setText(r.notes)
        if self.ctl.connected and not self.ctl.recording:
            self._request_apply(c, "all")
        self._update_estimate()

    def _save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", "preset.json", "JSON (*.json)")
        if path:
            self.settings().save(path)
            log.info("Preset saved: %s", path)

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset or run metadata", "", "JSON (*.json)")
        if path:
            try:
                self.load_settings(AppSettings.load(path))
                log.info("Settings loaded from %s", path)
            except Exception as e:
                log.error("Could not load %s: %s", path, e)

    # ================================================================ camera connect
    def refresh_cameras(self):
        cur = self.cmb_camera.currentText()
        self.cmb_camera.clear()
        try:
            cams = list_zwo_cameras()
        except Exception as e:
            cams = []
            log.info("ZWO SDK unavailable (%s) — simulator only.", e)
        for i, name in enumerate(cams):
            self.cmb_camera.addItem(f"{i}: {name}", i)
        self.cmb_camera.addItem(SIM_LABEL, "sim")
        if not cams:
            log.info("No ZWO camera found on USB. Select the simulator to test without hardware.")
        if self._prefer_sim or not cams:
            self.cmb_camera.setCurrentText(SIM_LABEL)
        elif cur:
            i = self.cmb_camera.findText(cur)
            if i >= 0:
                self.cmb_camera.setCurrentIndex(i)

    def _toggle_connect(self):
        if self.ctl.connected:
            if self.ctl.recording:
                QMessageBox.warning(self, "Recording", "Abort the recording before disconnecting.")
                return
            if self.ctl.warming:  # button reads "Skip warm-up"
                self.ctl.cancel_warm_up(cooler_off=True)
                self.ctl.disconnect()
                return
            warm = False
            if self.ctl.needs_warm_up():
                choice = self._ask_warm_up("Disconnect")
                if choice is None:
                    return
                warm = choice
            if warm:
                self._push_warm_rate()
                self.ctl.disconnect(warm_up=True)
            else:
                self.btn_connect.setEnabled(False)
                self.ctl.disconnect()
            return
        data = self.cmb_camera.currentData()
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("Connecting…")
        self.ctl.connect(index=0 if data == "sim" else int(data), simulate=data == "sim",
                         settings=self.camera_settings_from_ui())

    def _set_connected_ui(self, on: bool):
        self.btn_connect.setEnabled(True)
        self.btn_connect.setText("Disconnect" if on else "Connect")
        self.cmb_camera.setEnabled(not on)
        self.btn_refresh.setEnabled(not on)
        for g in (self.g_fmt, self.g_exp, self.g_cool):
            g.setEnabled(on)
        self.btn_record.setEnabled(on)
        self.btn_snap.setEnabled(on)
        self.btn_live.setEnabled(on)
        if not on:
            self.lbl_cam.setText("Not connected")
            self.lbl_temp.setText("— °C  ·  —% power")
            self.viewer.clear()

    # ================================================================ apply settings
    def _format_dirty(self):
        if self.ctl.connected:
            s = self.ctl.settings
            cs = self.camera_settings_from_ui()
            dirty = (cs.width, cs.height, cs.binning, cs.bit_depth) != (s.width, s.height, s.binning, s.bit_depth)
            self.btn_apply_fmt.setText("Apply image format  •" if dirty else "Apply image format")
            self.btn_apply_fmt.setProperty("dirty", dirty)
            self.btn_apply_fmt.style().polish(self.btn_apply_fmt)
        self._update_estimate()

    def _apply_format(self):
        cs = self.camera_settings_from_ui()
        self._request_apply(replace(self.ctl.settings, width=cs.width, height=cs.height,
                                    binning=cs.binning, bit_depth=cs.bit_depth), "format")

    def _apply_live(self, *_):
        """Exposure, gain, cooler: cheap to change, applied without touching the image format."""
        if not self.ctl.connected:
            return
        if self.ctl.recording:  # only the set point is adjustable mid-run
            self.ctl.set_target_temp(self.sp_temp.value())
            return
        cs = self.camera_settings_from_ui()
        new = replace(self.ctl.settings, exposure_us=cs.exposure_us, gain=cs.gain, auto_gain=cs.auto_gain,
                      cooler_on=cs.cooler_on, target_temp_c=cs.target_temp_c,
                      high_speed_mode=cs.high_speed_mode, bandwidth=cs.bandwidth)
        self._request_apply(new, "live")

    def _interval_s(self) -> float:
        return self.sp_interval.value() if self.chk_interval.isChecked() else 0.0

    def _request_apply(self, cs: CameraSettings, kind: str):
        """Send settings to the camera. The boxes are only refreshed from the camera's answer
        once no newer request is pending, so fast arrow clicks are never undone, and only the
        fields this request changed are refreshed (unapplied width/height edits are kept)."""
        self._pending_applies += 1
        fut = self.ctl.apply_settings(cs)
        fut.add_done_callback(lambda f: self._bridge.event.emit("_apply_done", (kind, f)))

    def _full_sensor(self):
        if self.ctl.connected:
            b = [1, 2, 4][self.cmb_bin.currentIndex()]
            info = self.ctl.backend.info
            self.sp_w.setValue(info["MaxWidth"] // b)
            self.sp_h.setValue(info["MaxHeight"] // b)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Data folder", self.ed_dir.text())
        if d:
            self.ed_dir.setText(d)

    # ================================================================ controller events (GUI thread)
    def _on_event(self, name: str, p):
        if name == "connected":
            info = p["info"]
            self._set_connected_ui(True)
            ctrls = p["controls"]
            if "Exposure" in ctrls:
                self.sp_exp.setRange(ctrls["Exposure"]["MinValue"] / 1000, ctrls["Exposure"]["MaxValue"] / 1000)
            if "Gain" in ctrls:
                self.sp_gain.setRange(ctrls["Gain"]["MinValue"], ctrls["Gain"]["MaxValue"])
            self.g_cool.setEnabled("CoolerOn" in ctrls)
            self.chk_hs.setEnabled("HighSpeedMode" in ctrls)
            self.sp_bw.setEnabled("BandWidth" in ctrls)
            self.cmb_bits.setEnabled(True)
            self._show_applied(self.ctl.settings, "all")
            sim = " — SIMULATED" if p["simulated"] else ""
            self.lbl_cam.setText(f"<b>{info.get('Name')}</b>{sim}<br>{info['MaxWidth']}×{info['MaxHeight']} px, "
                                 f"{info.get('PixelSize', 0):.2f} µm, {info.get('BitDepth', '?')}-bit ADC"
                                 f"<br>{trigger_summary(info)}"
                                 f"{'' if info.get('IsUSB3Host', True) else '<br><span style=color:#e0a030>Not on a USB3 port — expect low FPS</span>'}")
        elif name == "disconnected":
            self._set_connected_ui(False)
        elif name == "warm_up_started":
            self.btn_connect.setText("Skip warm-up (cooler off now)")
            self.btn_warm.setText("Skip warm-up")
            self.btn_record.setEnabled(False)
        elif name == "warm_up_done":
            self.btn_warm.setText("Warm up && switch cooler off")
            if self.ctl.connected:
                self.btn_connect.setText("Disconnect")
                self.btn_record.setEnabled(True)
                if p != "cancelled":
                    self.chk_cooler.blockSignals(True)
                    self.chk_cooler.setChecked(False)
                    self.chk_cooler.blockSignals(False)
        elif name == "_apply_done":
            kind, fut = p
            self._pending_applies = max(0, self._pending_applies - 1)
            if self._pending_applies == 0 and fut.exception() is None:
                self._show_applied(fut.result(), kind)
        elif name == "settings_applied":
            self._format_dirty()
        elif name == "snapshot_saved":
            self._last_run_path = str(Path(p).parent)
            self.btn_open.setEnabled(True)
        elif name == "gain_changed":
            self.sp_gain.blockSignals(True)
            self.sp_gain.setValue(int(p))
            self.sp_gain.blockSignals(False)
        elif name == "recording_started":
            self._last_run_path = p
            self._set_recording_ui(True)
        elif name == "recording_finished":
            self._set_recording_ui(False)
            self._show_summary(p)
            self.run_finished.emit(p)
        elif name == "error":
            if not self.ctl.connected:
                self._set_connected_ui(False)
            if not self.ctl.recording:
                self._set_recording_ui(False)

    def _show_applied(self, cs: CameraSettings, kind: str = "all"):
        """Reflect values the camera adjusted (ROI rounding, exposure limits)."""
        ws = []
        if kind in ("format", "all"):
            ws += [(self.sp_w, cs.width), (self.sp_h, cs.height)]
        if kind in ("live", "all") and abs(self.sp_exp.value() * 1000 - cs.exposure_us) > 0.5:
            ws.append((self.sp_exp, cs.exposure_us / 1000))
        for w, v in ws:
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._format_dirty()

    def _set_recording_ui(self, on: bool):
        self.btn_record.setText("■ Abort" if on else "● Record")
        self.btn_record.setProperty("recording", on)
        self.btn_record.style().polish(self.btn_record)
        self.g_run.setEnabled(not on)
        self.btn_snap.setEnabled(not on and self.ctl.connected)
        self.btn_connect.setEnabled(not on)
        for w in (self.g_fmt, self.btn_live):
            w.setEnabled(not on and self.ctl.connected)
        # exposure/gain locked during a run; cooler set point stays adjustable
        for w in (self.sp_exp, self.sp_gain, self.chk_autogain, self.chk_hs, self.sp_bw, self.chk_cooler):
            w.setEnabled(not on and self.ctl.connected)
        if not on:
            self.sp_gain.setEnabled(self.ctl.connected and not self.chk_autogain.isChecked())
            self.btn_open.setEnabled(self._last_run_path is not None)

    def _show_summary(self, s: dict):
        r = s["results"]
        self.progress.setValue(1000 if s["status"] == "completed" else self.progress.value())
        self.progress.setFormat({"completed": "Done", "aborted": "Aborted", "error": "Failed"}.get(s["status"], s["status"]))
        fps = r.get("raw_fps") or 0
        txt = (f"{s['status'].upper()}: {r['saved_frames']} frames saved in {r['capture_duration_s']:.2f} s "
               f"({fps:.1f} raw fps)")
        if r.get("interval_mean_s"):
            txt += f", mean interval {r['interval_mean_s'] * 1000:.2f} ms ± {r['interval_std_s'] * 1000:.2f}"
        txt += f"  ·  dropped: camera {r.get('camera_dropped_frames') or 0}, buffer {r['buffer_overruns']}"
        self.lbl_detail.setText(txt)

    # ================================================================ actions
    def _ask_warm_up(self, action: str) -> bool | None:
        """Returns True = warm up first, False = do it now, None = cancel."""
        t = self.ctl.temperature_c
        box = QMessageBox(self)
        box.setWindowTitle("Sensor is cold")
        box.setText(f"The sensor is at {t:.1f} °C. Warm it up gradually "
                    f"({self.sp_warm.value():g} °C/min) before switching the cooler off?")
        b_warm = box.addButton("Warm up first", QMessageBox.ButtonRole.AcceptRole)
        b_now = box.addButton(f"{action} now", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(b_warm)
        box.exec()
        if box.clickedButton() is b_warm:
            return True
        if box.clickedButton() is b_now:
            return False
        return None

    def _push_warm_rate(self):
        self.ctl.settings = replace(self.ctl.settings, warmup_rate_c_per_min=self.sp_warm.value())

    def _warm_or_skip(self):
        if self.ctl.warming:
            self.ctl.cancel_warm_up(cooler_off=True)
            return
        self._push_warm_rate()
        self.ctl.warm_up()

    def _snapshot(self):
        rs = self.run_settings_from_ui()
        if not rs.output_dir:
            QMessageBox.warning(self, "No folder", "Choose a data folder first.")
            return
        fut = self.ctl.snapshot(rs.output_dir, rs.name, rs.notes, rs.magnification)
        fut.add_done_callback(lambda f: f.exception() is None and self._bridge.event.emit("snapshot_saved", f.result()))

    def _toggle_live(self):
        if self.ctl.streaming:
            self.ctl.stop_live()
        else:
            self.ctl.start_live()

    def _record_or_abort(self):
        if self.ctl.recording:
            self.ctl.abort_recording()
            log.info("Abort requested…")
            return
        rs = self.run_settings_from_ui()
        if not self._preflight(rs):
            return
        self.progress.setValue(0)
        self.progress.setFormat("Starting…")
        self.ctl.start_recording(rs)

    def _preflight(self, rs: RunSettings) -> bool:
        """Checks that would otherwise fail halfway through a run."""
        if not rs.output_dir:
            QMessageBox.warning(self, "No folder", "Choose a data folder first.")
            return False
        out = Path(rs.output_dir)
        try:
            out.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "Folder", f"Cannot create {out}:\n{e}")
            return False
        est = estimate(self.ctl.settings, rs, self.ctl.stream_fps or None)
        free = shutil.disk_usage(out).free
        if est.output_bytes > free:
            QMessageBox.critical(self, "Not enough disk space",
                                 f"This run needs ~{_fmt_bytes(est.output_bytes)} but only {_fmt_bytes(free)} is free on that drive.")
            return False
        avail = available_ram_bytes()
        if rs.ram_budget_gb * 1024**3 > 0.8 * avail:
            if not self._ask("RAM", f"RAM buffer ({rs.ram_budget_gb:g} GB) is more than 80% of free RAM "
                                    f"({_fmt_bytes(avail)}). It will be reduced automatically. Continue?"):
                return False
        s = self.ctl.status()
        target = self.ctl.settings.target_temp_c
        if (self.ctl.settings.cooler_on and s["temperature_c"] is not None and "CoolerOn" in self.ctl.backend.controls
                and s["temperature_c"] > target + 2):
            if not self._ask("Sensor not cooled",
                             f"Sensor is at {s['temperature_c']:.1f} °C (target {target} °C). Record anyway?"):
                return False
        if rs.kind in ("DARK", "BIAS"):
            if not self._ask(f"{rs.kind} frames", f"{KIND_HELP[rs.kind]}\n\nIs the light path blocked?"):
                return False
        fps = self.ctl.stream_fps
        if rs.interval_s > 0 and fps and rs.average / rs.interval_s > fps * 1.02:
            if not self._ask("Interval too short",
                             f"Camera is running at {fps:.1f} fps, so {rs.average} frame(s) every "
                             f"{rs.interval_s:g} s isn't possible. Time points will be late. Continue?"):
                return False
        return True

    def _ask(self, title, text) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def _open_last_folder(self):
        if self._last_run_path:
            from PyQt6.QtCore import QUrl
            from PyQt6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_run_path))

    # ================================================================ timers
    def _pull_preview(self):
        img, seq = self.ctl.latest_preview()
        if img is not None and seq != self._last_seq:
            self._last_seq = seq
            self.viewer.show_frame(img)

    def _update_status(self):
        s = self.ctl.status()
        if s["temperature_c"] is not None:
            p = s["cooler_power"]
            self.lbl_temp.setText(f"<b>{s['temperature_c']:.1f} °C</b>  ·  {p if p is not None else '—'}% power")
        self.btn_live.setText("■ Stop live" if s["streaming"] else "▶ Live")
        if s["recording"]:
            raw_t, raw_k = s["raw_target"], s["raw_kept"]
            saved, saved_t = s["saved"], s["saved_target"]
            self.progress.setValue(int(1000 * saved / max(saved_t, 1)))
            self.progress.setFormat(f"Saved {saved}/{saved_t}")
            el = s["elapsed_s"]
            if s["capturing"]:
                rate = raw_k / el if el > 0 else 0
                remaining = (raw_t - raw_k) / rate if rate else 0
                ri = self._interval_s()
                if ri > 0:  # paced run: remaining time points × interval
                    remaining = (saved_t - raw_k // max(1, raw_t // saved_t)) * ri
                state = f"Recording  {_fmt_s(el)}  ·  ETA {_fmt_s(max(remaining, 0))}"
            else:
                state = "Writing remaining frames to disk…"
            self.lbl_state.setText(state)
            buf = s["buffer_used"] / max(s["buffer_total"], 1) * 100
            warn = ' <span style="color:#ff5c5c">disk falling behind</span>' if buf > 75 else ""
            self.lbl_detail.setText(f"Captured {raw_k}/{raw_t} raw · {s['fps']:.1f} fps · RAM buffer {buf:.0f}%{warn} · "
                                    f"dropped: camera {s['camera_dropped']}, buffer {s['overruns']}")
        elif s["warming"]:
            self.lbl_state.setText(f"Warming sensor · set point {s['warm_setpoint_c']:.1f} °C → 15 °C, then cooler off")
        elif s["connected"]:
            self.lbl_state.setText(f"Live  ·  {s['fps']:.1f} fps" if s["streaming"] else "Connected (live view stopped)")
        else:
            self.lbl_state.setText("Not connected")
        self._update_estimate()

    def _update_estimate(self):
        try:
            cs = self.ctl.settings if self.ctl.connected else self.camera_settings_from_ui()
            rs = self.run_settings_from_ui()
            fps = self.ctl.stream_fps if self.ctl.streaming else None
            e = estimate(cs, rs, fps)
            src = f"measured {fps:.1f} fps" if fps else "fps estimated from exposure"
            txt = (f"≈ {_fmt_s(e.duration_s)}  ({src})<br>"
                   f"{_fmt_bytes(e.output_bytes)} on disk · {e.data_rate_mb_s:.0f} MB/s while recording<br>"
                   f"RAM buffer: {e.buffer_frames} frames ≈ {_fmt_s(e.buffer_seconds)} of slack if the disk stalls")
            if self.lbl_est.text() != txt:
                self.lbl_est.setText(txt)
        except Exception:
            pass

    # ================================================================ lifetime
    def shutdown(self):
        self._preview_timer.stop()
        self._status_timer.stop()
        self.ctl.shutdown()
        self.log_panel.detach()

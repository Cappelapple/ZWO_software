"""Live image viewer: histogram/levels, manual rotate/flip (display only),
optional display downsampling, pixel readout and saturation warning."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class ImageViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rot_k = 0          # number of 90° counter-clockwise turns
        self.flip_h = False
        self.flip_v = False
        self.step = 1           # display downsampling
        self._raw: np.ndarray | None = None
        self._shown_shape = None
        self._frame_i = 0

        self.canvas = pg.GraphicsLayoutWidget()
        self.plot = self.canvas.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setMenuEnabled(False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.hist = pg.HistogramLUTItem()
        self.hist.setImageItem(self.image)
        self.canvas.addItem(self.hist)
        self.canvas.scene().sigMouseMoved.connect(self._mouse_moved)

        def btn(text, tip, fn):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            return b

        self.chk_auto = QCheckBox("Auto contrast")
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip("Stretch display between the 0.1 and 99.9 percentiles. Uncheck to drag levels in the histogram.")
        self.cmb_step = QComboBox()
        self.cmb_step.addItems(["Full res", "½ res", "¼ res"])
        self.cmb_step.setToolTip("Display only — saved data is always full resolution. Lower values make the preview lighter on the PC.")
        self.cmb_step.currentIndexChanged.connect(lambda i: self._set_step([1, 2, 4][i]))
        self.lbl_orient = QLabel("")
        bar = QHBoxLayout()
        bar.addWidget(btn("⟲ 90°", "Rotate view counter-clockwise (display only)", lambda: self._rotate(1)))
        bar.addWidget(btn("⟳ 90°", "Rotate view clockwise (display only)", lambda: self._rotate(-1)))
        bar.addWidget(btn("⇋ Flip H", "Mirror left-right (display only)", self._toggle_h))
        bar.addWidget(btn("⇵ Flip V", "Mirror top-bottom (display only)", self._toggle_v))
        bar.addWidget(btn("Reset", "Original orientation", self.reset_orientation))
        bar.addWidget(self.lbl_orient)
        bar.addStretch(1)
        bar.addWidget(self.cmb_step)
        bar.addWidget(self.chk_auto)
        bar.addWidget(btn("Fit", "Zoom to fit", lambda: self.plot.autoRange()))

        self.lbl_readout = QLabel("—")
        self.lbl_stats = QLabel("")
        self.lbl_stats.setAlignment(Qt.AlignmentFlag.AlignRight)
        info = QHBoxLayout()
        info.addWidget(self.lbl_readout, 1)
        info.addWidget(self.lbl_stats)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(info)
        self._update_orient_label()

    # ------------------------------------------------------------- orientation
    def _rotate(self, k):
        self.rot_k = (self.rot_k + k) % 4
        self._orientation_changed()

    def _toggle_h(self):
        self.flip_h = not self.flip_h
        self._orientation_changed()

    def _toggle_v(self):
        self.flip_v = not self.flip_v
        self._orientation_changed()

    def reset_orientation(self):
        self.rot_k, self.flip_h, self.flip_v = 0, False, False
        self._orientation_changed()

    def set_orientation(self, rot_k: int, flip_h: bool, flip_v: bool):
        self.rot_k, self.flip_h, self.flip_v = rot_k % 4, flip_h, flip_v
        self._orientation_changed()

    def _set_step(self, s):
        self.step = s
        self._orientation_changed()

    def _orientation_changed(self):
        self._update_orient_label()
        self._shown_shape = None  # force re-fit
        if self._raw is not None:
            self.show_frame(self._raw)

    def _update_orient_label(self):
        parts = []
        if self.rot_k:
            parts.append(f"rot {self.rot_k * 90}° CCW")
        if self.flip_h:
            parts.append("flip H")
        if self.flip_v:
            parts.append("flip V")
        self.lbl_orient.setText(("View: " + ", ".join(parts)) if parts else "")

    def _transform(self, a: np.ndarray) -> np.ndarray:
        if self.step > 1:
            a = a[::self.step, ::self.step]
        if self.rot_k:
            a = np.rot90(a, self.rot_k)
        if self.flip_h:
            a = a[:, ::-1]
        if self.flip_v:
            a = a[::-1, :]
        return a

    def _to_sensor(self, r: int, c: int):
        """Map a displayed pixel back to (row, col) in the original frame."""
        if self._raw is None:
            return None
        H, W = self._raw[::self.step, ::self.step].shape
        dh, dw = (W, H) if self.rot_k % 2 else (H, W)
        if self.flip_v:
            r = dh - 1 - r
        if self.flip_h:
            c = dw - 1 - c
        h, w = dh, dw
        for _ in range(self.rot_k):  # undo one CCW turn: (r, c) in (h, w) -> (c, h-1-r) in (w, h)
            r, c = c, h - 1 - r
            h, w = w, h
        return r * self.step, c * self.step

    # ------------------------------------------------------------- display
    def show_frame(self, frame: np.ndarray):
        self._raw = frame
        disp = np.ascontiguousarray(self._transform(frame))
        if self.chk_auto.isChecked():
            sub = disp[::4, ::4]
            lo, hi = np.percentile(sub, (0.1, 99.9))
            if hi <= lo:
                hi = lo + 1
            self.image.setImage(disp, autoLevels=False, levels=(float(lo), float(hi)))
        else:
            self.image.setImage(disp, autoLevels=False)
        if self._shown_shape != disp.shape:
            self._shown_shape = disp.shape
            self.plot.autoRange()
            full = 255 if frame.dtype == np.uint8 else 65535
            self.hist.setHistogramRange(0, full)
            if not self.chk_auto.isChecked():
                self.hist.setLevels(0, full)
        self._frame_i += 1
        if self._frame_i % 5 == 0:
            sub = frame[::4, ::4]
            full = 255 if frame.dtype == np.uint8 else 65535
            sat_thresh = full if frame.dtype == np.uint8 else 65520
            sat = float((sub >= sat_thresh).mean()) * 100
            txt = f"{frame.shape[1]}×{frame.shape[0]}  min {sub.min()}  mean {sub.mean():.1f}  max {sub.max()}"
            if sat > 0.01:
                txt += f'  <span style="color:#ff5c5c"><b>SATURATED {sat:.2f}%</b></span>'
            self.lbl_stats.setText(txt)

    def _mouse_moved(self, pos):
        if self._raw is None:
            return
        p = self.image.mapFromScene(pos)
        r, c = int(np.floor(p.y())), int(np.floor(p.x()))
        sh = self._shown_shape
        if sh is None or not (0 <= r < sh[0] and 0 <= c < sh[1]):
            self.lbl_readout.setText("—")
            return
        m = self._to_sensor(r, c)
        if m is None:
            return
        rr, cc = m
        if 0 <= rr < self._raw.shape[0] and 0 <= cc < self._raw.shape[1]:
            self.lbl_readout.setText(f"x {cc}, y {rr}  (ROI pixels)   value {self._raw[rr, cc]}")

    def clear(self):
        self._raw = None
        self.image.clear()
        self.lbl_stats.setText("")
        self.lbl_readout.setText("—")

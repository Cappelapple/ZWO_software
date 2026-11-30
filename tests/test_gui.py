"""Headless GUI smoke test with the simulated camera."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from zwo_widefield.core import AppSettings, CameraSettings, RunSettings  # noqa: E402
from zwo_widefield.gui import AcquisitionWidget  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, seconds, until=None):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        if until and until():
            return True
        time.sleep(0.01)
    return until() if until else True


def test_widget_end_to_end(app, tmp_path):
    s = AppSettings(camera=CameraSettings(width=1024, height=768, exposure_us=2000, cooler_on=False),
                    run=RunSettings(output_dir=str(tmp_path), frames=30, name="gui"))
    w = AcquisitionWidget(s, prefer_simulator=True)
    w.resize(1400, 900)
    w.show()
    try:
        assert w.cmb_camera.currentData() == "sim"
        w.btn_connect.click()
        assert pump(app, 10, lambda: w.ctl.connected and w.viewer._raw is not None)
        assert w.viewer._raw.shape == (768, 1024)

        # mouse wheel over an unfocused number box scrolls the panel, not the value
        from PyQt6.QtCore import QPoint, QPointF
        from PyQt6.QtGui import QWheelEvent
        before = w.sp_exp.value()
        ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                         Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(w.sp_exp, ev)
        assert w.sp_exp.value() == before

        # rapid arrow clicks are not undone by the camera's replies
        for _ in range(5):
            w.sp_exp.stepUp()
        target = w.sp_exp.value()
        pump(app, 2, lambda: w._pending_applies == 0)
        assert w.sp_exp.value() == pytest.approx(target)
        assert w.ctl.settings.exposure_us == round(target * 1000)

        # unapplied width edit survives a live gain change
        w.sp_w.setValue(640)
        w.sp_gain.setValue(130)
        pump(app, 2, lambda: w._pending_applies == 0)
        assert w.sp_w.value() == 640 and w.ctl.settings.width == 1024
        w.sp_w.setValue(1024)

        # fixed-interval checkbox controls the interval
        assert w.run_settings_from_ui().interval_s == 0
        w.chk_interval.setChecked(True)
        w.sp_interval.setValue(0.25)
        assert w.run_settings_from_ui().interval_s == 0.25
        w.chk_interval.setChecked(False)

        # live exposure change goes to the camera without touching the image format
        w.sp_exp.setValue(3.0)
        assert pump(app, 5, lambda: w.ctl.settings.exposure_us == 3000)

        # image format change is applied only via the Apply button
        w.sp_w.setValue(512)
        pump(app, 0.3)
        assert w.ctl.settings.width == 1024
        w.btn_apply_fmt.click()
        assert pump(app, 5, lambda: w.viewer._raw is not None and w.viewer._raw.shape == (768, 512))

        # display rotation maps readout back to sensor pixels
        raw = w.viewer._raw
        for k, fh, fv in [(1, False, False), (2, True, False), (3, False, True), (1, True, True)]:
            w.viewer.set_orientation(k, fh, fv)
            disp = w.viewer._transform(raw)
            for (r, c) in [(0, 0), (5, 17), (disp.shape[0] - 1, disp.shape[1] - 3)]:
                rr, cc = w.viewer._to_sensor(r, c)
                assert raw[rr, cc] == disp[r, c]
        w.viewer.reset_orientation()

        # record with the UI's preflight checks (no dialogs expected for KINETICS)
        done = []
        w.run_finished.connect(done.append)
        w.btn_record.click()
        assert pump(app, 20, lambda: bool(done))
        assert done[0]["status"] == "completed"
        assert "Done" in w.progress.format()

        # snapshot button writes one TIFF + JSON into <folder>/Snapshots
        w.btn_snap.click()
        assert pump(app, 10, lambda: len(list((tmp_path / "Snapshots").glob("*.tif"))) == 1)
        assert "trigger" in w.lbl_cam.text().lower()

        grab = w.grab()
        grab.save(str(tmp_path / "screenshot.png"))
        shot = os.environ.get("ZWO_SCREENSHOT")
        if shot:
            grab.save(shot)
    finally:
        w.shutdown()
        w.close()

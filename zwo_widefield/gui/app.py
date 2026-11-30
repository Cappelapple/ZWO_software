"""Standalone application window around AcquisitionWidget."""
from __future__ import annotations

import logging
import logging.handlers
import sys
import traceback
from pathlib import Path

from PyQt6.QtCore import QSettings
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QApplication, QMainWindow, QMessageBox

from .. import __version__
from ..core import AppSettings
from .widget import AcquisitionWidget

APP_DIR = Path.home() / ".zwo_widefield"
LAST_SETTINGS = APP_DIR / "last_settings.json"
log = logging.getLogger("zwo_widefield")

DARK = """
QWidget { background:#151719; color:#dcdfe3; font-size:12px; }
QGroupBox { border:1px solid #2c3136; border-radius:6px; margin-top:14px; padding:8px 6px 6px 6px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; color:#7fc8c2; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit { background:#1e2226; border:1px solid #343a40; border-radius:4px; padding:3px; }
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled { color:#6b7178; }
QPushButton { background:#262b30; border:1px solid #3a4148; border-radius:4px; padding:5px 10px; }
QPushButton:hover { background:#2f363c; }
QPushButton:disabled { color:#5d636a; }
QPushButton#primary { background:#2b7a78; border:none; color:white; font-weight:600; }
QPushButton#record { background:#a3262c; border:none; color:white; font-weight:700; padding:7px 18px; }
QPushButton#record[recording="true"] { background:#d08a1c; }
QPushButton[dirty="true"] { border:1px solid #d08a1c; color:#f0b04a; }
QFrame#card { background:#1b1e21; border:1px solid #2c3136; border-radius:6px; }
QLabel#hint { color:#9aa1a8; }
QLabel#state { font-weight:600; padding-left:8px; }
QProgressBar { border:1px solid #343a40; border-radius:4px; background:#111315; text-align:center; height:18px; }
QProgressBar::chunk { background:#3aafa9; border-radius:3px; }
QScrollArea { border:none; }
"""


class MainWindow(QMainWindow):
    def __init__(self, prefer_simulator=False):
        super().__init__()
        self.setWindowTitle(f"ZWO Widefield Acquisition {__version__}")
        self.resize(1450, 900)
        self.qs = QSettings("zwo_widefield", "app")
        settings = AppSettings()
        if LAST_SETTINGS.exists():
            try:
                settings = AppSettings.load(LAST_SETTINGS)
            except Exception as e:
                log.warning("Ignoring unreadable saved settings: %s", e)
        self.acq = AcquisitionWidget(settings, prefer_simulator=prefer_simulator)
        self._close_after_warm = False
        self.acq._bridge.event.connect(self._on_ctl_event)
        self.setCentralWidget(self.acq)
        self.acq.viewer.set_orientation(int(self.qs.value("rot_k", 0)), self.qs.value("flip_h", "false") == "true",
                                        self.qs.value("flip_v", "false") == "true")
        self._dark = self.qs.value("dark", "true") == "true"
        self._apply_theme()
        self._menus()
        log.info("Log file: %s", APP_DIR / "logs" / "zwo_widefield.log")

    def _menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&View")
        a = QAction("Dark theme", self, checkable=True, checked=self._dark)
        a.toggled.connect(self._set_dark)
        m.addAction(a)
        t = mb.addMenu("&Tools")
        for label, kind in (("Simulator: freeze stream (test watchdog)", "freeze"),
                            ("Simulator: unplug camera", "disconnect"), ("Simulator: clear fault", None)):
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, k=kind: self._inject(k))
            t.addAction(act)
        t.addSeparator()
        sp = QAction("Speed test (find what limits FPS)…", self)
        sp.triggered.connect(self._speed_test)
        t.addAction(sp)
        t.addSeparator()
        logs = QAction("Open log folder", self)
        logs.triggered.connect(lambda: self._open(APP_DIR / "logs"))
        t.addAction(logs)

    def _speed_test(self):
        ctl = self.acq.ctl
        if not ctl.connected or ctl.recording:
            QMessageBox.information(self, "Speed test", "Connect the camera (and stop any recording) first.")
            return
        if QMessageBox.question(self, "Speed test",
                                "Measures real FPS for several image formats (~30 s). Exposure is set to the "
                                "minimum during the test, and your settings are restored afterwards.\n\n"
                                "Results appear in the Messages box. Start?") != QMessageBox.StandardButton.Yes:
            return
        import threading
        from ..core.speedtest import run_speed_test

        def work():
            try:
                run_speed_test(ctl)
                log.info("Speed test finished; settings restored.")
            except Exception as e:
                log.error("Speed test failed: %s", e)
        threading.Thread(target=work, name="speedtest", daemon=True).start()

    def _inject(self, kind):
        b = self.acq.ctl.backend
        if b is None or not hasattr(b, "inject_fault"):
            QMessageBox.information(self, "Simulator", "Connect the simulated camera first.")
            return
        b.inject_fault(kind)
        log.warning("Simulator fault injected: %s", kind or "cleared")

    def _open(self, p: Path):
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _set_dark(self, on):
        self._dark = on
        self._apply_theme()

    def _apply_theme(self):
        self.setStyleSheet(DARK if self._dark else "")
        self.acq.viewer.canvas.setBackground("#101214" if self._dark else "w")

    def _on_ctl_event(self, name, _payload):
        if name == "disconnected" and self._close_after_warm:
            self._close_after_warm = False
            self.close()

    def closeEvent(self, ev):
        ctl = self.acq.ctl
        if ctl.recording:
            if QMessageBox.question(self, "Recording in progress",
                                    "A recording is running. Abort it and quit?") != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
        elif ctl.warming:
            if QMessageBox.question(self, "Warming up", "The sensor is still warming up. Skip the rest and quit now "
                                    "(cooler off)?") != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
        elif ctl.needs_warm_up():
            choice = self.acq._ask_warm_up("Quit")
            if choice is None:
                ev.ignore()
                return
            if choice:
                self.acq._push_warm_rate()
                self._close_after_warm = True
                ctl.disconnect(warm_up=True)
                ev.ignore()  # window closes itself when the camera reports 'disconnected'
                return
        try:
            self.acq.settings().save(LAST_SETTINGS)
        except Exception as e:
            log.warning("Could not save settings: %s", e)
        v = self.acq.viewer
        self.qs.setValue("rot_k", v.rot_k)
        self.qs.setValue("flip_h", "true" if v.flip_h else "false")
        self.qs.setValue("flip_v", "true" if v.flip_v else "false")
        self.qs.setValue("dark", "true" if self._dark else "false")
        self.acq.shutdown()
        ev.accept()


def setup_logging():
    (APP_DIR / "logs").mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("zwo_widefield")
    root.setLevel(logging.INFO)
    root.propagate = False  # zwoasi configures the root logger; avoid duplicate lines
    fh = logging.handlers.RotatingFileHandler(APP_DIR / "logs" / "zwo_widefield.log", maxBytes=5_000_000,
                                              backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(message)s"))
    root.addHandler(fh)
    if sys.stderr is not None:  # None in a windowed PyInstaller exe
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        root.addHandler(sh)

    def excepthook(t, v, tb):
        root.error("Unhandled error: %s\n%s", v, "".join(traceback.format_exception(t, v, tb)))
    sys.excepthook = excepthook


def main(argv=None):
    argv = sys.argv if argv is None else argv
    setup_logging()
    app = QApplication(argv)
    app.setApplicationName("ZWO Widefield")
    w = MainWindow(prefer_simulator="--sim" in argv)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

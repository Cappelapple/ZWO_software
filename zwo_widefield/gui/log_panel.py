"""A compact message box that shows everything logged by zwo_widefield, colour-coded."""
from __future__ import annotations

import logging
from datetime import datetime

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

COLORS = {logging.DEBUG: "#8a8a8a", logging.INFO: None, logging.WARNING: "#e0a030", logging.ERROR: "#ff5c5c",
          logging.CRITICAL: "#ff5c5c"}


class _Emitter(QObject):
    record = pyqtSignal(int, str)


class QtLogHandler(logging.Handler):
    """Thread-safe: records from worker threads are queued to the GUI thread by Qt."""
    def __init__(self):
        super().__init__(logging.INFO)
        self.emitter = _Emitter()

    def emit(self, record):
        try:
            msg = record.getMessage()
            if record.exc_info and record.levelno >= logging.ERROR:
                msg += f" ({record.exc_info[1]})"
            self.emitter.record.emit(record.levelno, msg)
        except Exception:
            pass


class LogPanel(QWidget):
    def __init__(self, logger_name="zwo_widefield", parent=None):
        super().__init__(parent)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setMaximumBlockCount(2000)
        self.text.setMinimumHeight(70)
        self.text.setMaximumHeight(130)
        self.counts = QLabel("")
        clear = QPushButton("Clear")
        clear.setFixedWidth(60)
        clear.clicked.connect(self.clear)
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Messages</b>"))
        top.addWidget(self.counts, 1)
        top.addWidget(clear)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.text)
        self._n_warn = self._n_err = 0
        self.handler = QtLogHandler()
        self.handler.emitter.record.connect(self.append)
        self._logger = logging.getLogger(logger_name)
        self._logger.addHandler(self.handler)
        if self._logger.level == logging.NOTSET or self._logger.level > logging.INFO:
            self._logger.setLevel(logging.INFO)

    def append(self, level: int, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        tag = {logging.WARNING: "WARN ", logging.ERROR: "ERROR", logging.CRITICAL: "ERROR"}.get(level, "")
        color = COLORS.get(level)
        line = f"{ts}  {tag + '  ' if tag else ''}{msg}"
        html = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if color:
            html = f'<span style="color:{color}">{html}</span>'
        self.text.appendHtml(html)
        self.text.moveCursor(QTextCursor.MoveOperation.End)
        if level >= logging.ERROR:
            self._n_err += 1
        elif level >= logging.WARNING:
            self._n_warn += 1
        self._update_counts()

    def _update_counts(self):
        parts = []
        if self._n_err:
            parts.append(f'<span style="color:#ff5c5c">{self._n_err} error(s)</span>')
        if self._n_warn:
            parts.append(f'<span style="color:#e0a030">{self._n_warn} warning(s)</span>')
        self.counts.setText("  ".join(parts))

    def clear(self):
        self.text.clear()
        self._n_warn = self._n_err = 0
        self._update_counts()

    def detach(self):
        self._logger.removeHandler(self.handler)

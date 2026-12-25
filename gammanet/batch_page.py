"""Batch: the analysis of many files in one table."""
import os
from collections import deque

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from gammanet import batch
from gammanet.activity_page import amount, duration
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.quality_page import date_text
from gammanet.spectra import EXTENSIONS, read_spectra
from gammanet.widgets import EmptyPage, dim_label, make_table, set_row


def answer(verdict):
    """The result in a few words."""
    if verdict.state == "found":
        return " + ".join(f"{label_name(f.label)} {f.probability:.0f}%" for f in verdict.findings)
    return {"few": tr("Not enough counts yet"), "unknown": tr("Unknown gamma source"), "beta": tr("Possible pure β emitter"),
            "background": tr("Only natural background")}.get(verdict.state) or tr("No source identified")


class BatchPage(QWidget):
    open_requested = Signal(object)   # Spectrum to show in the rest of the app

    def __init__(self, options):
        """`options()` gives (network, minimum signal to noise, geometry of the activities or None)."""
        super().__init__()
        self.texts = Texts()
        self.options = options
        self.results, self.problems = [], []
        self._queue, self._total = deque(), 0
        self._timer = QTimer(self, interval=0)   # one file each time: the window goes on working
        self._timer.timeout.connect(self._next)

        self.btn_first = self.texts.label(QPushButton(), "Choose files…")
        self.btn_first.setObjectName("btnPrimary")
        self.btn_first.setCursor(Qt.CursorShape.PointingHandCursor)
        self.empty = EmptyPage(self.btn_first)
        full = QWidget()
        layout = QVBoxLayout(full)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        header = QHBoxLayout()
        title = self.texts.label(QLabel(), "Batch analysis")
        title.setObjectName("regionsTitle")
        self.lbl_progress = QLabel()
        self.lbl_progress.setObjectName("dim")
        header.addWidget(title)
        header.addSpacing(12)
        header.addWidget(self.lbl_progress)
        header.addStretch()
        layout.addLayout(header)
        self.table = make_table((("Spectrum", 160), ("Measured", 146), ("Time", 66), ("Cps", 70), ("Over background", 124), ("Result", 0),
                                 ("Activity", 190), ("Peaks (keV)", 0)), self.texts)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setSelectionMode(self.table.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda row, _: self._open(row))
        layout.addWidget(self.table, stretch=1)
        buttons = QHBoxLayout()
        self.btn_open = self.texts.label(QPushButton(), "Open")
        self.btn_open.setObjectName("btnPrimary")
        self.btn_open.clicked.connect(lambda: self._open(self._rows()[0]))
        self.btn_sum = self.texts.label(QPushButton(), "Add up the chosen ones")
        self.texts.bind(self.btn_sum.setToolTip, "One spectrum with the counts and the time of all: weak lines are seen better")
        self.btn_sum.clicked.connect(self.add_up)
        self.btn_remove = self.texts.label(QPushButton(), "Remove")
        self.btn_remove.clicked.connect(self.remove_selected)
        for btn in (self.btn_open, self.btn_sum, self.btn_remove):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            buttons.addWidget(btn)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addWidget(self.texts.label(
            dim_label(), "The background of each spectrum is the one saved in its file or, if there is none, the stored one of its detector. The "
                         "activity needs a geometry of that detector, chosen in Activity. Double-click opens a spectrum."))
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)
        self._show()

    # --- Files ---
    def add_files(self, paths):
        """Analyse files, and the spectra inside the folders."""
        files, unreadable = [], []
        for path in paths:
            if os.path.isdir(path):
                try:
                    names = sorted(os.listdir(path))
                except OSError as e:   # a folder without permission
                    unreadable.append(f"{path}: {e}")
                    continue
                files += [os.path.join(path, name) for name in names if os.path.splitext(name)[1].lower() in EXTENSIONS]
            else:
                files.append(path)
        have = {r.path for r in self.results} | set(self._queue)
        files = [path for path in dict.fromkeys(files) if path not in have]
        if not self._queue:
            self._total, self.problems = 0, []
        self.problems += unreadable
        self._queue.extend(files)
        self._total += len(files)
        if self._queue:
            self._timer.start()
        self._show()

    def _next(self):
        path = self._queue.popleft()
        try:
            network, min_snr, geometry = self.options()
            for spectrum in read_spectra(path):
                self.results.append(batch.analyse(spectrum, path, network, min_snr, geometry))
                self._add_row(self.results[-1])
        except Exception as e:   # whatever it is, the rest of the files have to be analysed
            self.problems.append(f"{os.path.basename(path)}: {e}")
        if not self._queue:
            self._timer.stop()
        self._show()

    def clear(self):
        self._queue.clear()
        self._timer.stop()
        self.results, self.problems = [], []
        self.table.setRowCount(0)
        self._show()

    # --- Table ---
    def _show(self):
        self.stack.setCurrentIndex(1 if self.results or self._queue or self.problems else 0)
        self.empty.show_text(tr("Batch analysis of spectra"), tr(
            "Choose several files, or a folder, and GammaNet identifies the sources of each one, with its peaks and its activity, in a single table."))
        if self._queue:
            text = tr("Analysing {n} of {total}…", n=self._total - len(self._queue) + 1, total=self._total)
        else:
            text = tr("{n} spectra", n=len(self.results))
            if self.problems:
                text += " · " + tr("{n} files could not be read", n=len(self.problems))
        self.lbl_progress.setText(text)
        self.lbl_progress.setToolTip("\n".join(self.problems))
        self._update_buttons()

    def _add_row(self, r):
        s = r.spectrum
        activities = [f"{label_name(k)}: " + (amount(a.value, a.error) if a.value is not None else f"< {amount(a.limit)}")
                      for k, a in r.activities.items() if a]
        row = self.table.rowCount()
        self.table.insertRow(row)
        set_row(self.table, row, (
            s.name, date_text(s.measured_at) if s.measured_at else "–", duration(s.live_time_s) if s.live_time_s else "–",
            number(r.counts / s.live_time_s, 2) if s.live_time_s else "–",
            f"{round(100 * r.excess) + 0:+d}%" if r.excess is not None else "–", answer(r.verdict), " · ".join(activities) or "–",
            ", ".join(number(energy) for energy, _ in r.peaks) or "–"))

    def _rows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def _update_buttons(self):
        n = len(self._rows())
        self.btn_open.setEnabled(n == 1)
        self.btn_sum.setEnabled(n > 1)
        self.btn_remove.setEnabled(n > 0 and not self._queue)

    def _open(self, row):
        self.open_requested.emit(self.results[row].spectrum)

    def add_up(self):
        spectra = [self.results[row].spectrum for row in self._rows()]
        try:
            total = batch.add_up(spectra, tr("Sum of {n} spectra", n=len(spectra)))
        except ValueError as e:
            QMessageBox.information(self, tr("Add up spectra"), {
                "detectors": tr("They are from different detectors, so they cannot be added up."),
                "times": tr("One of them does not say how long it was measured, so they cannot be added up."),
            }[str(e)])
            return
        self.open_requested.emit(total)

    def remove_selected(self):
        for row in reversed(self._rows()):
            del self.results[row]
            self.table.removeRow(row)
        self._show()

    def save_csv(self, path):
        batch.write_csv(path, self.results, answer, label_name, date_text)

    def retranslate(self):
        self.texts.refresh()
        self.table.setRowCount(0)
        for r in self.results:
            self._add_row(r)
        self._show()

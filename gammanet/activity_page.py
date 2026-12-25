"""Activity: how many becquerels of each source the sample has, with the efficiency measured with a known one."""
import csv
import math
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QMenu, QMessageBox, QPushButton, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gammanet import activity as act
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.plots import faded, graph_plot
from gammanet.theme import C_ACCENT, C_TEXT, C_TEXT_DIM

LIVE_S = 2.0              # at least, between two calculations of a measurement
LONG_LIFE_DAYS = 3e5      # no need of the date of the certificate
CHLORIDE, POTASSIUM = "chloride", "potassium"


def amount(value, error=None, digits=2):
    """An activity, or one per kg, with its unit and `digits` significant ones of its error, or of itself without error."""
    size, last = max(abs(value), error or 0.0), error or abs(value)
    factor, unit = (1e6, "MBq") if size >= 1e6 else (1e3, "kBq") if size >= 1e4 or (error and size >= 1e3 and last >= 100) else (1.0, "Bq")
    places = digits - 1 - math.floor(math.log10(last / factor)) if last > 0 else 0
    shown = [number(round(v / factor, places), max(0, places)) for v in (value, error) if v is not None]
    return f"{' ± '.join(shown)} {unit}"


def _table(columns, texts=None):
    """`columns`: (title, width or 0 to take the space left). With `texts` the titles follow the language."""
    table = QTableWidget(0, len(columns))
    table.setObjectName("regionsTable")
    table.setHorizontalHeaderLabels([tr(title) for title, _ in columns])
    head = table.horizontalHeader()
    head.setHighlightSections(False)
    for col, (title, width) in enumerate(columns):
        item = table.horizontalHeaderItem(col)
        item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if texts:
            texts.bind(item.setText, title)
        head.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed if width else QHeaderView.ResizeMode.Stretch)
        if width:
            table.setColumnWidth(col, width)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(31)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    return table


def _dim(text=""):
    label = QLabel(text)
    label.setObjectName("dim")
    label.setWordWrap(True)
    return label


def _spectrum(sample):
    return sample.energies, sample.counts, sample.live_time_s, sample.background, sample.bg_scale


class GeometryDialog(QDialog):
    """Measure the efficiency with the known source on screen. After it is accepted, `geometry` is the one to store."""

    def __init__(self, sample, geometries, current=None, parent=None):
        super().__init__(parent)
        self.sample, self.geometries, self.geometry, self._points, self._measured = sample, geometries, None, [], {}
        self.setWindowTitle(tr("Calibrate a geometry"))
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(_dim(tr(
            "The spectrum on screen has to be that of a source of known activity. Then measure your samples in the same place, "
            "in the same container and filled to the same height.")))
        form = QFormLayout()
        form.setSpacing(10)
        self.cmb_name = QComboBox()
        self.cmb_name.setEditable(True)
        self.cmb_name.addItems([g.name for g in geometries])
        self.cmb_name.setCurrentText(current.name if current else "")
        self.cmb_name.lineEdit().setPlaceholderText(tr("For example: 100 ml jar, touching the detector"))
        form.addRow(tr("Geometry"), self.cmb_name)
        self.cmb_source = QComboBox()
        for source in sorted(act.SOURCES, key=label_name):
            self.cmb_source.addItem(label_name(source), source)
        known = [source for source in sample.labels if source in act.SOURCES]
        self.cmb_source.setCurrentIndex(self.cmb_source.findData(known[0] if known else "K-40"))
        form.addRow(tr("Known source"), self.cmb_source)
        self.spin_amount = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=1e9, value=100.0)
        self.spin_amount.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        self.cmb_unit = QComboBox()
        row = QHBoxLayout()
        row.addWidget(self.spin_amount, stretch=1)
        row.addWidget(self.cmb_unit)
        form.addRow(tr("Amount"), row)
        self.spin_error = QDoubleSpinBox(decimals=1, minimum=0.1, maximum=50.0, value=5.0, suffix=" %")
        form.addRow(tr("Its uncertainty"), self.spin_error)
        self.chk_date = QCheckBox(tr("It is the activity on this date:"))
        self.date = QDateEdit(QDate.currentDate(), calendarPopup=True, displayFormat="yyyy-MM-dd")
        self.date.setMaximumDate(QDate.currentDate())
        self.date.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self.chk_date)
        row.addWidget(self.date, stretch=1)
        form.addRow(tr("Certificate"), row)
        layout.addLayout(form)
        self.table = _table((("Line (keV)", 110), ("Net cps", 0), ("Efficiency", 170)))
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setMinimumHeight(150)
        layout.addWidget(self.table, stretch=1)
        self.lbl_result, self.lbl_note = QLabel(wordWrap=True), _dim()
        layout.addWidget(self.lbl_result)
        layout.addWidget(self.lbl_note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.btn_save = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.btn_save.setText(tr("Save the geometry"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.cmb_source.currentIndexChanged.connect(self._source_changed)
        self.cmb_name.currentTextChanged.connect(self._calculate)
        self.cmb_unit.currentIndexChanged.connect(self._calculate)
        self.spin_amount.valueChanged.connect(self._calculate)
        self.spin_error.valueChanged.connect(self._calculate)
        self.date.dateChanged.connect(self._calculate)
        self.chk_date.toggled.connect(self.date.setEnabled)
        self.chk_date.toggled.connect(self._calculate)
        self._source_changed()

    def _source_changed(self):
        source = self.cmb_source.currentData()
        self.cmb_unit.blockSignals(True)
        self.cmb_unit.clear()
        if source == "K-40":
            self.cmb_unit.addItem(tr("g of potassium chloride (KCl)"), CHLORIDE)
            self.cmb_unit.addItem(tr("g of potassium"), POTASSIUM)
        for unit in act.UNITS:
            self.cmb_unit.addItem(unit, unit)
        self.cmb_unit.blockSignals(False)
        ages = act.SOURCES[source].half_life_days < LONG_LIFE_DAYS
        self.chk_date.setEnabled(ages)
        if not ages:
            self.chk_date.setChecked(False)
        self._calculate()

    def activity(self):
        """Bq when it was measured."""
        source, unit, value = self.cmb_source.currentData(), self.cmb_unit.currentData(), self.spin_amount.value()
        value *= {CHLORIDE: act.KCL_BQ_PER_G, POTASSIUM: act.POTASSIUM_BQ_PER_G}.get(unit) or act.UNITS[unit]
        if self.chk_date.isChecked():
            when = time.time() if self.sample.live or self.sample.measured_at is None else self.sample.measured_at
            value = act.decayed(value, source, self.date.date().daysTo(QDate(*datetime.fromtimestamp(when).timetuple()[:3])))
        return value

    def _calculate(self):
        source, known = self.cmb_source.currentData(), self.activity()
        if source not in self._measured:
            self._measured[source] = act.measure(source, act.SOURCES[source].lines, *_spectrum(self.sample))
        lines = self._measured[source]
        self._points = act.calibrate(source, known, self.spin_error.value() / 100, lines) if known > 0 else []
        self.table.setRowCount(len(lines))
        found = {p.energy: p for p in self._points}
        for row, line in enumerate(lines):
            point = found.get(line.energy)
            texts = (number(line.energy, 1), f"{number(line.rate, 3)} ± {number(line.rate_error, 3)}",
                     f"{number(100 * point.efficiency, 3)}%" if point else tr("not found") if not line.detected else "–")
            for col, text in enumerate(texts):
                self.table.setItem(row, col, QTableWidgetItem(text))
        impossible = any(p.efficiency > act.MAX_EFFICIENCY for p in self._points)
        name = self.cmb_name.currentText().strip()
        if not any(line.detected for line in lines):
            text = tr("None of its lines is clear enough. Measure for longer or nearer.")
        elif known <= 0:
            text = tr("Write how much there is.")
        elif impossible:
            text = tr("So many counts are not possible with that activity. Check the source, the amount and the unit.")
        else:
            text = tr("{activity} when it was measured.", activity=f"{label_name(source)}: {amount(known, digits=4)}")
        self.lbl_result.setText(text)
        notes = []
        existing = next((g for g in self.geometries if g.name == name), None)
        if existing:
            notes.append(tr("That geometry already exists: this source is added to it, or takes the place of the one that it had."))
            if existing.serial != self.sample.serial:
                notes.append(tr("It is of another detector: give this one another name."))
        if source.startswith("Serie"):
            notes.append(tr("The activity is that of the first isotope of the series, with all the others in equilibrium with it."))
        self.lbl_note.setText("\n".join(notes))
        self.btn_save.setEnabled(bool(name and self._points and not impossible
                                      and (existing is None or existing.serial == self.sample.serial)))

    def accept(self):
        name = self.cmb_name.currentText().strip()
        existing = next((g for g in self.geometries if g.name == name), None)
        self.geometry = act.Geometry(name, self.sample.serial, list(existing.points) if existing else [])
        self.geometry.add(self._points)
        super().accept()


class ActivityPage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.sample = None
        self.geometries = None   # loaded the first time
        self.geometry = None
        self.labels = []         # sources of the table
        self.automatic = True    # they are those of the result until the user changes one
        self.results = {}        # source -> Activity, None if it has no line to measure
        self._last = -1e9
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.refresh)

        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        self.lbl_empty_title, self.lbl_empty = QLabel(), QLabel()
        self.lbl_empty_title.setObjectName("emptyTitle")
        self.lbl_empty.setObjectName("dim")
        self.btn_first = self.texts.label(QPushButton(), "Calibrate a geometry…")
        self.btn_first.setObjectName("btnPrimary")
        empty_layout.addStretch()
        for lbl in (self.lbl_empty_title, self.lbl_empty):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
            empty_layout.addWidget(lbl)
        empty_layout.addSpacing(10)
        empty_layout.addWidget(self.btn_first, alignment=Qt.AlignmentFlag.AlignCenter)
        empty_layout.addStretch()

        # On the left: the efficiency and the lines that give each activity
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        title = self.texts.label(QLabel(), "Activity")
        title.setObjectName("regionsTitle")
        left_layout.addWidget(title)
        self.plot = graph_plot()
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setLogMode(x=False, y=True)
        edge = pg.mkPen(None)
        self.low, self.high = self.plot.plot(pen=edge), self.plot.plot(pen=edge)
        self.plot.addItem(pg.FillBetweenItem(self.low, self.high, brush=pg.mkBrush(faded(C_ACCENT, 38))))
        self.curve = self.plot.plot(pen=pg.mkPen(C_ACCENT, width=2))
        self.bars = pg.ErrorBarItem(x=np.zeros(1), y=np.zeros(1), height=np.zeros(1), beam=14, pen=pg.mkPen(C_TEXT, width=1.4))
        self.points = pg.ScatterPlotItem(size=9, pen=None, brush=pg.mkBrush(C_TEXT))
        self.plot.addItem(self.bars)
        self.plot.addItem(self.points)
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=C_TEXT_DIM), "Efficiency (%)")
        self.texts.bind(lambda text: self.plot.setLabel("bottom", text, color=C_TEXT_DIM), "Energy (keV)")
        left_layout.addWidget(self.plot, stretch=1)
        left_layout.addWidget(self.texts.label(
            _dim(), "Dots: measured with your known sources. Line and band: efficiency at the other energies, and its error."))
        panel = self.texts.label(QLabel(), "Lines used")
        panel.setObjectName("panelTitle")
        left_layout.addWidget(panel)
        self.lines_table = _table((("Source", 0), ("Line (keV)", 100), ("Net cps", 170), ("Efficiency", 110), ("Activity", 170)), self.texts)
        self.lines_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.lines_table.setFixedHeight(190)
        left_layout.addWidget(self.lines_table)

        # On the right: the geometry and the result
        right = QWidget()
        right.setFixedWidth(430)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        panel = self.texts.label(QLabel(), "Geometry")
        panel.setObjectName("panelTitle")
        right_layout.addWidget(panel)
        self.cmb_geometry = QComboBox()
        self.cmb_geometry.currentIndexChanged.connect(self._geometry_chosen)
        right_layout.addWidget(self.cmb_geometry)
        self.lbl_geometry = _dim()
        right_layout.addWidget(self.lbl_geometry)
        buttons = QHBoxLayout()
        self.btn_calibrate = self.texts.label(QPushButton(), "Calibrate…")
        self.texts.bind(self.btn_calibrate.setToolTip, "With the known source whose spectrum is on screen: a new geometry or another point of this one")
        self.btn_delete = self.texts.label(QPushButton(), "Delete…")
        self.btn_delete.clicked.connect(self.delete_geometry)
        for btn in (self.btn_first, self.btn_calibrate):
            btn.clicked.connect(self.calibrate)
        for btn in (self.btn_calibrate, self.btn_delete):
            buttons.addWidget(btn)
        buttons.addStretch()
        right_layout.addLayout(buttons)
        right_layout.addSpacing(6)
        panel = self.texts.label(QLabel(), "What the sample has")
        panel.setObjectName("panelTitle")
        right_layout.addWidget(panel)
        row = QHBoxLayout()
        row.addWidget(self.texts.label(QLabel(), "Weight of the sample"))
        self.spin_mass = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=1e5, suffix=" g")
        self.texts.bind(self.spin_mass.setSpecialValueText, "not weighed")
        self.spin_mass.valueChanged.connect(self._draw)
        row.addWidget(self.spin_mass, stretch=1)
        right_layout.addLayout(row)
        self.table = _table((("Source", 0), ("Activity", 150), ("Per kg", 150)), self.texts)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        right_layout.addWidget(self.table, stretch=1)
        buttons = QHBoxLayout()
        self.btn_add = self.texts.label(QPushButton(), "Add source")
        self.btn_add.setObjectName("btnPrimary")
        self.menu = QMenu(self.btn_add)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.btn_add.setMenu(self.menu)
        self.btn_remove = self.texts.label(QPushButton(), "Remove")
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_auto = self.texts.label(QPushButton(), "Those of the result")
        self.texts.bind(self.btn_auto.setToolTip, "Only the sources that the neural network has identified")
        self.btn_auto.clicked.connect(self.use_result)
        for btn in (self.btn_add, self.btn_remove, self.btn_auto):
            buttons.addWidget(btn)
        buttons.addStretch()
        right_layout.addLayout(buttons)
        for btn in (self.btn_first, self.btn_calibrate, self.btn_delete, self.btn_add, self.btn_remove, self.btn_auto):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_warning = QLabel(wordWrap=True)
        right_layout.addWidget(self.lbl_warning)
        right_layout.addWidget(self.texts.label(
            _dim(), "The error is one standard deviation. It is only true for samples measured like the known source. "
                    "In a series, all its isotopes are taken as being in equilibrium. It is an estimate, not the result of a certified laboratory."))

        full = QWidget()
        full_layout = QHBoxLayout(full)
        full_layout.setContentsMargins(0, 0, 0, 0)
        full_layout.setSpacing(24)
        full_layout.addWidget(left, stretch=1)
        full_layout.addWidget(right)
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

    # --- Data ---
    def _ready(self):
        """Whether the spectrum can be measured, with or without a geometry."""
        s = self.sample
        return s is not None and s.background is not None and bool(s.live_time_s)

    def show_sample(self, sample):
        """New data of the same spectrum or another one. None leaves the page empty."""
        if self.geometries is None:
            self.geometries = act.load_geometries()
            same = [g for g in self.geometries if sample is not None and g.serial == sample.serial]
            self._list_geometries((same or self.geometries or [None])[-1])
        self.sample = sample
        wait = LIVE_S - (time.monotonic() - self._last)
        if sample is not None and sample.live and self.results and wait > 0:
            if not self._timer.isActive():
                self._timer.start(int(1000 * wait))
            return
        self.refresh()

    def refresh(self):
        """Measure again and draw everything."""
        self._timer.stop()
        self.results = {}
        if self._ready() and self.geometry:
            s = self.sample
            if self.automatic:
                self.labels = [label for label in s.labels if label in act.SOURCES]
            self.results = act.activities(self.labels, s.labels, self.geometry, *_spectrum(s))
            self._last = time.monotonic()
        self._draw()

    def _draw(self):
        s = self.sample
        full = self._ready() and self.geometry is not None
        self.stack.setCurrentIndex(1 if full else 0)
        if not full:
            self.btn_first.setVisible(self._ready())
            if s is None:
                title, text = tr("No spectrum yet"), tr("Connect the Radiacode over USB, open a saved spectrum or start a simulation.")
            elif s.background is None:
                title, text = tr("Your background is missing"), tr(
                    "To know what the sample adds, measure your background or load it from a file, in Gamma spectrum.")
            elif not s.live_time_s:
                title, text = tr("The time of the measurement is missing"), tr("This file does not say how long it was measured.")
            else:
                title, text = tr("First, a source of known activity"), tr(
                    "The becquerels depend on the distance and on the container, so they have to be compared with something known. "
                    "Potassium chloride is enough: it has 16.6 Bq of K-40 per gram. Measure it, and calibrate with its spectrum.")
            self.lbl_empty_title.setText(title)
            self.lbl_empty.setText(text)
            return
        self._draw_curve()
        self._fill_tables()
        g = self.geometry
        self.lbl_geometry.setText(tr("Calibrated with: {sources}.", sources=", ".join(label_name(source) for source in g.sources)))
        warnings = []
        if g.serial != s.serial:
            warnings.append(tr("This geometry was calibrated with another detector: the activities are not reliable."))
        apart = [label_name(source) for source, a in self.results.items() if a and not a.consistent]
        if apart:
            warnings.append(tr("The lines of {sources} do not agree with each other. The sample may absorb more than the known "
                               "source, not be in equilibrium, or have something else.", sources=", ".join(apart)))
        if len({*self.results, *s.labels}) > 1:
            hidden = [label_name(source) for source, a in self.results.items() if a is None]
            if hidden:
                warnings.append(tr("The lines of the other sources hide those of {sources}.", sources=", ".join(hidden)))
        others = [label_name(label) for label in s.labels if label not in act.SOURCES]
        if others:
            warnings.append(tr("Without a line to measure its activity: {sources}.", sources=", ".join(others)))
        self.lbl_warning.setText("\n".join(warnings))
        self.lbl_warning.setVisible(bool(warnings))

    def _draw_curve(self):
        g = self.geometry
        x = np.geomspace(40, 2800, 200)
        efficiency, covariance = g.efficiency(x)
        error = np.exp(np.sqrt(np.diag(covariance)))
        y = 100 * efficiency
        self.curve.setData(x, y)
        self.low.setData(x, y / error)
        self.high.setData(x, y * error)
        energies = np.array([p.energy for p in g.points])
        seen = np.log10([100 * p.efficiency for p in g.points])
        height = np.array([math.sqrt(p.error ** 2 + p.activity_error ** 2 + p.line_error ** 2) for p in g.points]) / math.log(10)
        self.points.setData(energies, seen)
        self.bars.setData(x=energies, y=seen, height=2 * height)
        self.plot.setXRange(0, 2800, padding=0)
        self.plot.setYRange(math.log10((y / error).min()) - 0.05, math.log10((y * error).max()) + 0.05, padding=0)

    def _fill_tables(self):
        kept, grams = self._selected(), self.spin_mass.value()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.results))
        rows = []
        for row, (source, a) in enumerate(self.results.items()):
            per_kg = "–"
            if a is None:
                shown = tr("hidden") if len({*self.results, *self.sample.labels}) > 1 else "–"
            elif a.value is None:
                shown = f"< {amount(a.limit)}"
                per_kg = f"< {amount(1000 * a.limit / grams)}" if grams else "–"
            else:
                shown = amount(a.value, a.error)
                per_kg = amount(1000 * a.value / grams, 1000 * a.error / grams) if grams else "–"
            name = QTableWidgetItem(label_name(source))
            name.setData(Qt.ItemDataRole.UserRole, source)
            for col, item in enumerate((name, QTableWidgetItem(shown), QTableWidgetItem(per_kg))):
                item.setToolTip(item.text())
                self.table.setItem(row, col, item)
            if source == kept:
                self.table.selectRow(row)
            for line, value, error in a.lines if a else []:
                efficiency = float(self.geometry.efficiency([line.energy])[0][0])
                rows.append((label_name(source), number(line.energy, 1), f"{number(line.rate, 3)} ± {number(line.rate_error, 3)}",
                             f"{number(100 * efficiency, 3)}%", amount(value, error)))
        self.table.blockSignals(False)
        self.lines_table.setRowCount(len(rows))
        for row, texts in enumerate(rows):
            for col, text in enumerate(texts):
                self.lines_table.setItem(row, col, QTableWidgetItem(text))
        self._update_buttons()

    # --- Geometries ---
    def _list_geometries(self, current):
        self.cmb_geometry.blockSignals(True)
        self.cmb_geometry.clear()
        self.cmb_geometry.addItems([g.name for g in self.geometries])
        self.geometry = current
        self.cmb_geometry.setCurrentIndex(self.geometries.index(current) if current else -1)
        self.cmb_geometry.blockSignals(False)

    def _geometry_chosen(self, index):
        self.geometry = self.geometries[index] if index >= 0 else None
        self.refresh()

    def _store(self, geometries, current):
        """Write them first: if it fails, nothing changes."""
        try:
            act.save_geometries(geometries)
        except OSError as e:
            QMessageBox.critical(self, tr("Calibrate a geometry"), str(e))
            return
        self.geometries = geometries
        self._list_geometries(current)
        self.refresh()

    def calibrate(self):
        dialog = GeometryDialog(self.sample, self.geometries, self.geometry, self)
        if dialog.exec():
            new = dialog.geometry
            self._store([g for g in self.geometries if g.name != new.name] + [new], new)

    def delete_geometry(self):
        question = tr("Delete the geometry «{name}»? Its calibration cannot be recovered.", name=self.geometry.name)
        if QMessageBox.question(self, tr("Delete the geometry"), question) == QMessageBox.StandardButton.Yes:
            rest = [g for g in self.geometries if g is not self.geometry]
            self._store(rest, rest[-1] if rest else None)

    # --- Sources ---
    def _selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole) if rows else ""

    def _update_buttons(self):
        self.btn_remove.setEnabled(bool(self._selected()))
        self.btn_auto.setEnabled(not self.automatic)

    def _fill_menu(self):
        self.menu.clear()
        for source in sorted(set(act.SOURCES) - set(self.labels), key=label_name):
            self.menu.addAction(label_name(source), lambda source=source: self.add_source(source))

    def add_source(self, source):
        self.automatic = False
        self.labels = self.labels + [source]
        self.refresh()

    def remove_selected(self):
        source = self._selected()
        if source:
            self.automatic = False
            self.labels = [other for other in self.labels if other != source]
            self.refresh()

    def use_result(self):
        self.automatic = True
        self.refresh()

    def can_save(self):
        return any(self.results.values())

    def save_csv(self, path):
        kilos = self.spin_mass.value() / 1000
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Source", "Activity (Bq)", "Error (Bq)", "Detection limit (Bq)", "Bq/kg", "Error (Bq/kg)", "Lines (keV)", "Geometry"])
            for source, a in self.results.items():
                if a is None:
                    continue
                found = a.value is not None
                writer.writerow([
                    label_name(source), f"{a.value:.4g}" if found else "", f"{a.error:.3g}" if found else "", f"{a.limit:.3g}",
                    f"{a.value / kilos:.4g}" if found and kilos else "", f"{a.error / kilos:.3g}" if found and kilos else "",
                    " ".join(f"{line.energy:.1f}" for line, _, _ in a.lines), self.geometry.name])

    def retranslate(self):
        self.texts.refresh()
        self._draw()

"""Count rate and dose against time, with an alarm. The page only shows them: the window decides how to warn."""
import csv
import time
from bisect import bisect_left

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget
)

from gammanet import alarm_sound, theme
from gammanet.i18n import Texts, number, tr
from gammanet.plots import paint_plot


class RateHistory:
    """Readings in order. A NaN one marks each time the device was disconnected, so that the line breaks there."""
    MAX_READINGS = 100_000  # more than a day, at one per second

    def __init__(self):
        self.clear()

    def clear(self):
        self.rows = []  # (Unix time, cpm, µSv/h)

    def add(self, when, cpm, dose):
        if self.rows and when <= self.rows[-1][0]:
            return
        self.rows.append((when, cpm, dose))
        if len(self.rows) > self.MAX_READINGS:
            del self.rows[:self.MAX_READINGS // 10]

    def add_gap(self):
        if self.rows and not np.isnan(self.rows[-1][1]):
            self.rows.append((self.rows[-1][0] + 1e-3, np.nan, np.nan))

    def since(self, start=None) -> np.ndarray:
        """Columns of time, cpm and dose from `start`, or from the beginning."""
        first = 0 if start is None else bisect_left(self.rows, start, key=lambda row: row[0])
        return np.array(self.rows[first:], dtype=float).reshape(-1, 3)


class Alarm:
    """Compares the mean of the last readings, because a single one is too noisy, with the levels that are on."""
    READINGS = 3
    RELEASE = 0.9  # it ends below this part of the level, so that it does not go on and off around it

    def __init__(self):
        self.restart()

    def restart(self):
        self._last = []
        self.active = False
        self.dismissed = False
        self.started_at = None
        self.exceeded = []          # (quantity, mean, level) of the levels exceeded now
        self.highest = {}           # quantity -> highest mean since the alarm went off

    def add(self, when, cpm, dose, levels) -> bool:
        """`levels`: {"cpm": level, "dose": level}, only with those that are on. Whether the alarm has just gone off."""
        self._last = (self._last + [(cpm, dose)])[-self.READINGS:]
        if len(self._last) < self.READINGS:
            return False
        means = dict(zip(("cpm", "dose"), np.mean(self._last, axis=0)))
        before = {q for q, _, _ in self.exceeded}
        self.exceeded = [(q, means[q], level) for q, level in levels.items()
                         if means[q] > level * (self.RELEASE if q in before else 1.0)]
        was_active, self.active = self.active, bool(self.exceeded)
        if self.active and not was_active and (self.started_at is None or self.dismissed):
            self.started_at, self.highest, self.dismissed = when, {}, False  # otherwise, it goes on with the last one
        for q, mean, _ in self.exceeded:
            self.highest[q] = max(mean, self.highest.get(q, 0.0))
        return self.active and not was_active

    def dismiss(self):
        """Quiet until the levels are exceeded again."""
        self.dismissed = True
        if not self.active:
            self.started_at = None


class RatePage(QWidget):
    changed = Signal(str, object)  # setting, value
    WINDOWS = (("Last 5 minutes", 300), ("Last hour", 3600), ("Everything", None))

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.texts = Texts()
        self.history = RateHistory()
        self._marks = []  # (Unix time, line in each plot) of each time the alarm went off
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        controls = QFrame()
        controls.setObjectName("card")
        row = QHBoxLayout(controls)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        self.combo_window = QComboBox()
        for i, (text, seconds) in enumerate(self.WINDOWS):
            self.combo_window.addItem(text, seconds)
            self.texts.bind(lambda shown, i=i: self.combo_window.setItemText(i, shown), text)
        self.combo_window.setMinimumWidth(150)
        self.combo_window.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.combo_window)
        row.addStretch()
        title = QLabel()
        title.setObjectName("dim")
        self.texts.label(title, "Alarm above")
        row.addWidget(title)
        self.spin_dose = self._level("alarm_dose", row, " µSv/h", 3, 0.05)
        self.spin_cpm = self._level("alarm_cpm", row, " CPM", 0, 100)
        self.chk_sound = self.texts.label(QCheckBox(), "Sound")
        self.chk_sound.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_sound.setChecked(settings["alarm_sound"])
        self.chk_sound.toggled.connect(lambda on: self.changed.emit("alarm_sound", on))
        row.addWidget(self.chk_sound)
        self.combo_sound = QComboBox()
        for i, (value, text) in enumerate(alarm_sound.SOUNDS.items()):
            self.combo_sound.addItem(text, value)
            self.texts.bind(lambda shown, i=i: self.combo_sound.setItemText(i, shown), text)
        self.texts.bind(self.combo_sound.setAccessibleName, "Sound of the alarm")
        self.texts.bind(self.combo_sound.setToolTip, "Choose one to hear it")
        self.combo_sound.setCurrentIndex(self.combo_sound.findData(settings["alarm_tone"]))
        self.combo_sound.activated.connect(self._choose_sound)  # also when it is the same one, to hear it again
        row.addWidget(self.combo_sound)
        self.slider_volume = QSlider(Qt.Orientation.Horizontal)
        self.slider_volume.setRange(5, 100)
        self.slider_volume.setPageStep(10)
        self.slider_volume.setObjectName("smoothSlider")
        self.slider_volume.setFixedWidth(90)
        self.slider_volume.setCursor(Qt.CursorShape.PointingHandCursor)
        self.slider_volume.setValue(settings["alarm_volume"])
        self.texts.bind(self.slider_volume.setAccessibleName, "Volume of the alarm")
        row.addWidget(self.slider_volume)
        self.lbl_volume = QLabel()
        self.lbl_volume.setObjectName("dim")
        self.lbl_volume.setFixedWidth(34)
        row.addWidget(self.lbl_volume)
        self._volume_timer = QTimer(self, singleShot=True, interval=400)
        self._volume_timer.timeout.connect(self._choose_volume)
        self.slider_volume.valueChanged.connect(self._volume_changed)
        self.slider_volume.sliderReleased.connect(self._choose_volume)
        self.slider_volume.valueChanged.connect(self._update_sound_controls)
        self.chk_sound.toggled.connect(self._update_sound_controls)
        self._update_sound_controls()
        layout.addWidget(controls)

        card = QFrame()
        card.setObjectName("card")
        plots = QVBoxLayout(card)
        plots.setContentsMargins(12, 10, 12, 8)
        self.lbl_cpm, self.plot_cpm, self.curve_cpm, self.line_cpm = self._plot(plots, "C_ACCENT")
        self.lbl_dose, self.plot_dose, self.curve_dose, self.line_dose = self._plot(plots, "C_COMPARE")
        note = self.texts.label(QLabel(), "The alarm is only a help: it does not replace a calibrated dosimeter.")
        note.setObjectName("dim")
        plots.addWidget(note)
        layout.addWidget(card, stretch=1)
        self.apply_unit()

    def _level(self, key, row, suffix, decimals, step):
        """Check box and level of one of the two alarms."""
        box, spin = QCheckBox(), QDoubleSpinBox()
        name = {"alarm_dose": "Dose alarm", "alarm_cpm": "Count rate alarm"}[key]
        self.texts.bind(box.setAccessibleName, name)
        self.texts.bind(spin.setAccessibleName, name)
        box.setChecked(self.settings[key + "_on"])
        spin.setDecimals(decimals)
        spin.setRange(10 ** -decimals, 1e7)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(self.settings[key])
        spin.setKeyboardTracking(False)
        spin.setFixedWidth(112)
        spin.setEnabled(box.isChecked())
        box.toggled.connect(spin.setEnabled)
        box.toggled.connect(lambda on: self._set(key + "_on", on))
        spin.valueChanged.connect(lambda value: self._set(key, value / (self._per_cpm if key == "alarm_cpm" else 1.0)))
        row.addWidget(box)
        row.addWidget(spin)
        return spin

    def _choose_sound(self):
        name = self.combo_sound.currentData()
        self.changed.emit("alarm_tone", name)
        self._update_sound_controls()
        alarm_sound.play(name, self.slider_volume.value())

    def _volume_changed(self):
        """Dragging is silent until the release. With the keyboard or the wheel there is none: it waits for a pause."""
        if not self.slider_volume.isSliderDown():
            self._volume_timer.start()

    def _choose_volume(self):
        self._volume_timer.stop()
        self.changed.emit("alarm_volume", self.slider_volume.value())
        alarm_sound.play(self.combo_sound.currentData(), self.slider_volume.value())

    def _update_sound_controls(self):
        on = self.chk_sound.isChecked()
        adjustable = alarm_sound.has_volume(self.combo_sound.currentData())
        self.combo_sound.setEnabled(on)
        self.slider_volume.setEnabled(on and adjustable)
        self.slider_volume.setToolTip(tr("Volume of the alarm") if adjustable else
                                      tr("The volume of this one is changed in the system"))
        self.lbl_volume.setText(f"{self.slider_volume.value()}%" if adjustable else "")

    def _set(self, key, value):
        self.changed.emit(key, value)
        self.refresh()

    def _plot(self, layout, color):
        """`color`: its name in the theme."""
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        plot.setMouseEnabled(x=False, y=False)  # it follows the measurement
        plot.setMenuEnabled(False)
        plot.hideButtons()
        for name in ("bottom", "left"):
            plot.getAxis(name).enableAutoSIPrefix(False)
        plot.getAxis("left").setWidth(64)
        curve = plot.plot(connect="finite")
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        line = pg.InfiniteLine(angle=0)

        def paint():
            paint_plot(plot)
            curve.setPen(pg.mkPen(color=getattr(theme, color), width=1.5))
            line.setPen(pg.mkPen(theme.C_ALARM, width=1.5, style=Qt.PenStyle.DashLine))
        self.texts.paint(paint)
        plot.addItem(line, ignoreBounds=True)
        layout.addWidget(label)
        layout.addWidget(plot, stretch=1)
        return label, plot, curve, line

    def apply_unit(self):
        """Unit of the count rate chosen in the settings."""
        self._per_cpm = 1 / 60 if self.settings["rate_unit"] == "cps" else 1.0
        self.spin_cpm.blockSignals(True)
        self.spin_cpm.setSuffix(" CPS" if self.settings["rate_unit"] == "cps" else " CPM")
        self.spin_cpm.setDecimals(1 if self.settings["rate_unit"] == "cps" else 0)
        self.spin_cpm.setValue(self.settings["alarm_cpm"] * self._per_cpm)
        self.spin_cpm.blockSignals(False)
        self.refresh()

    def retranslate(self):
        self.texts.refresh()
        for _, lines in self._marks:
            for line in lines:
                line.setPen(pg.mkPen(theme.C_ALARM, width=1.5))
                line.label.setColor(theme.C_ALARM)
        self._update_sound_controls()
        self.refresh()

    def levels(self):
        return {q: self.settings[f"alarm_{q}"] for q in ("cpm", "dose") if self.settings[f"alarm_{q}_on"]}

    def add(self, when, cpm, dose):
        self.history.add(when, cpm, dose)
        if self.isVisible():
            self.refresh()

    def mark_alarm(self, when):
        """Vertical line, with the time, at the reading that made the alarm go off."""
        lines = []
        for plot in (self.plot_cpm, self.plot_dose):
            line = pg.InfiniteLine(when, angle=90, pen=pg.mkPen(theme.C_ALARM, width=1.5),
                                   label=time.strftime("%H:%M:%S", time.localtime(when)),
                                   labelOpts={"position": 0.94, "color": theme.C_ALARM})
            plot.addItem(line, ignoreBounds=True)
            lines.append(line)
        self._marks.append((when, lines))
        if self.isVisible():
            self.refresh()

    def _remove_marks(self, before=np.inf):
        for when, lines in self._marks:
            if when < before:
                for line, plot in zip(lines, (self.plot_cpm, self.plot_dose)):
                    plot.removeItem(line)
        self._marks = [mark for mark in self._marks if mark[0] >= before]

    def _place_marks(self, start, end):
        """Hides the times that would overlap: of several alarms close together, the last one keeps it."""
        room = 70 * (end - start) / max(self.plot_cpm.getViewBox().width(), 1.0)  # seconds that a time takes up
        next_shown = np.inf
        for when, lines in reversed(self._marks):
            shown = next_shown - when >= room
            if shown:
                next_shown = when
            for line in lines:
                line.label.setVisible(shown)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def clear(self):
        self.history.clear()
        self._remove_marks()
        self.refresh()

    def refresh(self):
        window = self.combo_window.currentData()
        rows = self.history.rows
        end = rows[-1][0] if rows else time.time()
        data = self.history.since(end - window if window else None)
        start = end - window if window else (rows[0][0] if rows else end - 300)
        if rows:
            self._remove_marks(before=rows[0][0])
        self._place_marks(start, max(end, start + 60))
        headroom = 1.2 if any(when >= start for when, _ in self._marks) else 1.1  # room for the times of the alarms
        for column, label, plot, curve, line, name, unit, factor, digits in (
            (1, self.lbl_cpm, self.plot_cpm, self.curve_cpm, self.line_cpm, tr("Count rate"),
             "CPS" if self._per_cpm < 1 else "CPM", self._per_cpm, 1 if self._per_cpm < 1 else 0),
            (2, self.lbl_dose, self.plot_dose, self.curve_dose, self.line_dose, tr("Estimated dose"), "µSv/h", 1.0, 3),
        ):
            values = data[:, column] * factor
            known = values[np.isfinite(values)]
            text = f"<b>{name}</b> ({unit})"
            if len(known):
                numbers = ((tr("Now"), known[-1]), (tr("Mean"), known.mean()), (tr("Maximum"), known.max()))
                text += f'<span style="color:{theme.C_TEXT_DIM}">' + "".join(
                    f"&nbsp;&nbsp;&nbsp;&nbsp;{word}: {number(value, digits)}" for word, value in numbers) + "</span>"
            label.setText(text)
            curve.setData(data[:, 0], values)
            level = self.levels().get("cpm" if column == 1 else "dose")
            top = float(known.max()) if len(known) else 1.0
            line.setVisible(level is not None)
            if level is not None:
                line.setPos(level * factor)
                if level * factor < 3 * top:  # one that is far above would flatten the curve
                    top = max(top, level * factor)
            plot.setXRange(start, max(end, start + 60), padding=0.01)
            plot.setYRange(0.0, max(top, 1e-3) * headroom, padding=0)

    def save_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([tr("date"), "cpm", "uSv_h"])
            for when, cpm, dose in self.history.rows:
                if np.isfinite(cpm):
                    date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when))
                    writer.writerow([date, f"{cpm:.1f}", f"{dose:.4f}"])

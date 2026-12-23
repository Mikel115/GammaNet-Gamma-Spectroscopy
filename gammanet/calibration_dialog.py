"""Dialog to calibrate the energies: the source that is being measured, and what each of its lines says."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QHeaderView, QLabel, QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout
)

from gammanet.calibration import CURVE, GAIN, SINGLE_SOURCES, calibrate
from gammanet.i18n import label_name, tr

# Classes of the CNN and of the rules whose lines are those of a source
CLASS_SOURCES = {"Serie Th-232": "Th-232", "Serie Ra-226": "Ra-226"}
# Name to show, in the languages of the app, of the sources that are measured with their daughters
SOURCE_CLASSES = {source: label for label, source in CLASS_SOURCES.items()}


def _shift(measured, energy) -> str:
    return f"{round(measured - energy, 1) + 0.0:+.1f}"  # the sum turns -0.0 into 0.0


class CalibrationDialog(QDialog):
    """After it is accepted, `calibration` is the one to apply."""

    def __init__(self, energies, counts, identified=(), parent=None):
        """`energies` are those of the device; `identified`, the classes of the verdict, to choose the source."""
        super().__init__(parent)
        self._energies, self._counts = energies, counts
        self.calibration = None
        self.setWindowTitle(tr("Energy calibration"))
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(self._text(tr("Choose the source that you are measuring:")))
        grid = QGridLayout()
        self.boxes = {}
        measured = {CLASS_SOURCES.get(label, label) for label in identified}
        first = next((source for source in SINGLE_SOURCES if source in measured), None)
        for i, source in enumerate(SINGLE_SOURCES):
            box = QRadioButton(label_name(SOURCE_CLASSES.get(source, source)))
            box.setChecked(source == first)
            box.toggled.connect(lambda checked: checked and self._calculate())
            self.boxes[source] = box
            grid.addWidget(box, i // 4, i % 4)
        layout.addLayout(grid)
        if first:
            self.boxes[first].setFocus()

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("Line (keV)"), tr("Before"), tr("After")])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setMinimumHeight(250)
        layout.addWidget(self.table, stretch=1)
        self.lbl_result = self._text()
        self.lbl_note = self._text()
        self.lbl_note.setObjectName("dim")
        layout.addWidget(self.lbl_result)
        layout.addWidget(self.lbl_note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.btn_apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.btn_apply.setText(tr("Apply and save"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._calculate()

    @staticmethod
    def _text(text=""):
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def chosen(self) -> str | None:
        return next((source for source, box in self.boxes.items() if box.isChecked()), None)

    def _calculate(self):
        source = self.chosen()
        found = self.calibration = calibrate(self._energies, self._counts, [source]) if source else None
        self.btn_apply.setEnabled(found is not None)
        rows = []
        if found:
            rows = [(p.energy, f"{p.before:.1f} ({_shift(p.before, p.energy)})",
                     f"{p.after:.1f} ({_shift(p.after, p.energy)})") for p in found.peaks]
            rows = sorted(rows + [(energy, tr("not found"), "") for _, energy in found.missing])
        self.table.setRowCount(len(rows))
        for i, (energy, before, after) in enumerate(rows):
            for j, text in enumerate((f"{energy:.1f}", before, after)):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        if not found:
            self.lbl_result.setText(tr("No line above 500 keV is clear enough. Measure for longer or nearer.") if source else "")
            self.lbl_note.setText("")
            return
        self.lbl_result.setText(tr("Mean error of these lines: {before} % before, {after} % after.",
                                   before=f"{found.error('before'):.2f}", after=f"{found.error('after'):.2f}"))
        notes = []
        if found.doubtful:
            notes.append(tr("These peaks do not fit well with the source chosen: check it before applying it."))
        if found.kind == GAIN:
            notes.append(tr("With so few lines, all the energies are corrected by the same factor. Those far from the lines "
                            "may get worse."))
        elif found.kind != CURVE:
            notes.append(tr("Above the last line it may get worse. Th-232 reaches 2614.5 keV."))
        self.lbl_note.setText("\n".join(notes))

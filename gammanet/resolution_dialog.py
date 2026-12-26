"""Dialog to measure the resolution of the detector with the spectrum of a known source."""
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QGridLayout, QLabel, QRadioButton, QVBoxLayout

from gammanet import resolution as res
from gammanet.i18n import number, tr
from gammanet.refined_page import SOURCE_NAMES, source_name


class ResolutionDialog(QDialog):
    """After it is accepted, `measured` is what to save."""

    def __init__(self, tails, sample, parent=None):
        super().__init__(parent)
        self._tails, self._sample = tails, sample
        self.measured = None
        self.setWindowTitle(tr("Resolution of the detector"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(self._text(tr("Choose the source of the spectrum on screen. There should be no other one in it, except the background:")))
        grid = QGridLayout()
        self.boxes = {}
        for i, source in enumerate(res.LINES):
            box = QRadioButton(source_name(source))
            box.toggled.connect(lambda checked: checked and self._calculate())
            self.boxes[source] = box
            grid.addWidget(box, i // 4, i % 4)
        layout.addLayout(grid)
        self.lbl_result, self.lbl_note = self._text(), self._text()
        self.lbl_result.setObjectName("regionValue")
        self.lbl_note.setObjectName("dim")
        layout.addWidget(self.lbl_result)
        layout.addWidget(self.lbl_note)
        layout.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.btn_save = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.btn_save.setText(tr("Save"))
        self.btn_save.setEnabled(False)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        first = next((source for source in res.LINES if SOURCE_NAMES.get(source, source) in sample.labels), None)
        if first:
            self.boxes[first].setChecked(True)

    @staticmethod
    def _text(text=""):
        label = QLabel(text)
        label.setWordWrap(True)
        return label

    def _calculate(self):
        source, s = next(source for source, box in self.boxes.items() if box.isChecked()), self._sample
        found = self.measured = res.measure(self._tails, [source], s.serial, s.energies, s.counts, s.background, s.bg_scale)
        self.btn_save.setEnabled(found is not None)
        if found is None:
            self.lbl_result.setText("")
            self.lbl_note.setText(tr("The peaks of this source are not clear enough. Measure for longer or nearer."))
            return
        self.lbl_result.setText(tr("{percent} ± {error}% at 662 keV", percent=number(found.percent, 2),
                                   error=number(found.percent * found.error, 2)))
        usual = res.usual(s.serial).percent
        self.lbl_note.setText(
            tr("It is far from the usual one of the model, {percent}%: check that the source is the right one.", percent=number(usual, 1))
            if abs(found.percent / usual - 1) > 3 * res.USUAL_ERROR else
            tr("The usual one of the model is {percent}%. It is saved for this detector only.", percent=number(usual, 1)))

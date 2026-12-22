"""Dialog to open a spectrum: a rectangle to drop the file on, and a button to look for it in the file explorer."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QFrame, QLabel, QPushButton, QVBoxLayout

from gammanet.i18n import tr
from gammanet.sidebar import line_icon
from gammanet.spectra import EXTENSIONS
from gammanet.theme import C_ACCENT, C_TEXT_OFF


def dropped_file(event):
    """Path of the file being dropped, if it is a single one that may have spectra."""
    urls = event.mimeData().urls()
    path = urls[0].toLocalFile() if len(urls) == 1 else ""
    return path if path.lower().endswith(EXTENSIONS) else ""


class OpenSpectrumDialog(QDialog):
    """After it is accepted, `path` is the chosen file. The whole dialog takes the drop, not only the rectangle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = ""
        self.setWindowTitle(tr("Open spectrum"))
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 16)
        layout.setSpacing(14)

        self.zone = QFrame()
        self.zone.setObjectName("dropZone")
        self.zone.setMinimumSize(460, 250)
        zone_layout = QVBoxLayout(self.zone)
        zone_layout.setContentsMargins(24, 24, 24, 24)
        zone_layout.setSpacing(8)
        icon = QLabel()
        dpr = self.devicePixelRatioF()
        icon.setPixmap(line_icon("save", C_ACCENT, C_TEXT_OFF, dpr, 44).pixmap(44, 44))
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("emptyTitle")
        lbl_or = QLabel(tr("or"))
        lbl_or.setObjectName("dim")
        self.btn_browse = QPushButton(tr("Browse files…"))
        self.btn_browse.setObjectName("btnPrimary")
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.clicked.connect(self.browse)
        self.lbl_types = QLabel(tr("Radiacode files: {types}", types=", ".join(EXTENSIONS)))
        self.lbl_types.setObjectName("dim")
        zone_layout.addStretch()
        for widget in (icon, self.lbl_title, lbl_or, self.btn_browse):
            zone_layout.addWidget(widget, alignment=Qt.AlignmentFlag.AlignHCenter)
        zone_layout.addSpacing(8)
        zone_layout.addWidget(self.lbl_types, alignment=Qt.AlignmentFlag.AlignHCenter)
        zone_layout.addStretch()
        layout.addWidget(self.zone, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._show_state("")

    def _show_state(self, state):
        """`state` is "over" with a valid file on top, "bad" with one that cannot be opened, or empty."""
        self.lbl_title.setText({
            "": tr("Drag the file here"),
            "over": tr("Drop it to open it"),
            "bad": tr("Drop a single Radiacode file"),
        }[state])
        self.zone.setProperty("state", state)
        self.zone.style().unpolish(self.zone)
        self.zone.style().polish(self.zone)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open spectrum"), "",
            tr("Radiacode spectra ({types})", types=" ".join(f"*{ext}" for ext in EXTENSIONS)),
        )
        if path:
            self._choose(path)

    def _choose(self, path):
        self.path = path
        self.accept()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()  # also a wrong file: this way its notice is seen
            self._show_state("over" if dropped_file(event) else "bad")

    def dragLeaveEvent(self, event):
        self._show_state("")

    def dropEvent(self, event):
        path = dropped_file(event)
        if path:
            event.acceptProposedAction()
            self._choose(path)
        # Otherwise the notice stays, so that there is time to read it

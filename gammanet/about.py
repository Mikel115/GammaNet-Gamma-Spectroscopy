"""
"About" dialog and the web pages opened from the help menu.

If the address of a page is empty, its buttons are hidden.
"""
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QMessageBox, QVBoxLayout

from gammanet.i18n import tr

APP_VERSION = "0.5.1-beta"
APP_AUTHOR = "GammaNet"
DONATE_URL = "https://ko-fi.com/gammanet"
FEEDBACK_URL = "https://tally.so/r/aOxWOy"  # form for suggestions and questions
SPECTRUM_URL = "https://tally.so/r/rDKXOp"  # form to attach a shared spectrum


def open_page(url, parent=None):
    """Open `url` in the browser; if that fails, show the address."""
    if url and not QDesktopServices.openUrl(QUrl(url)):
        QMessageBox.information(parent, "GammaNet", tr("Could not open the browser. The page is:\n{url}", url=url))


class AboutDialog(QDialog):
    def __init__(self, logo, parent=None):
        """`logo` is a QPixmap; it is left out if it is null."""
        super().__init__(parent)
        self.setWindowTitle(tr("About GammaNet"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(10)

        if not logo.isNull():
            picture = QLabel()
            picture.setPixmap(logo)
            layout.addWidget(picture, alignment=Qt.AlignmentFlag.AlignHCenter)
        for text, style in (
            ("GammaNet", "emptyTitle"),
            (tr("Version {v}", v=APP_VERSION), "dim"),
            (tr("Isotope identification from gamma spectra."), ""),
            (tr("© 2026 {author}. Free for noncommercial use under the PolyForm Strict License 1.0.0.",
                author=APP_AUTHOR), ""),
            (tr("Unofficial project, not affiliated with or endorsed by Radiacode. "
                "It complements the official apps and does not replace them. "
                "“Radiacode” is a trademark of its owner."), "dim"),
        ):
            label = QLabel(text)
            label.setObjectName(style)
            label.setWordWrap(True)
            label.setFixedWidth(380)
            label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            layout.addWidget(label)
        layout.addSpacing(6)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(tr("Close"))
        buttons.rejected.connect(self.reject)
        self.btn_donate = buttons.addButton(tr("☕ Support GammaNet"), QDialogButtonBox.ButtonRole.ActionRole)
        self.btn_donate.clicked.connect(lambda: open_page(DONATE_URL, self))
        self.btn_donate.setVisible(bool(DONATE_URL))
        layout.addWidget(buttons)

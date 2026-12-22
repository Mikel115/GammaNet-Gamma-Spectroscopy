"""Welcome window: it opens over the app when it starts, with the logo and the links of the help menu."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QCheckBox, QDialog, QGridLayout, QLabel, QPushButton, QVBoxLayout

from about import APP_VERSION, DONATE_URL, FEEDBACK_URL, open_page
from i18n import tr


class WelcomeDialog(QDialog):
    show_again_changed = Signal(bool)
    check_updates = Signal()
    update_accepted = Signal()
    about = Signal()

    def __init__(self, logo, parent=None):
        """`logo` is a QPixmap; it is left out if it is null."""
        super().__init__(parent)
        self.setWindowTitle("GammaNet")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 28, 32, 20)
        layout.setSpacing(8)

        if not logo.isNull():
            picture = QLabel()
            picture.setPixmap(logo)
            layout.addWidget(picture, alignment=Qt.AlignmentFlag.AlignHCenter)
            layout.addSpacing(8)
        for text, style in (
            (tr("Welcome to GammaNet"), "welcomeTitle"),
            (tr("Isotope identification from gamma spectra."), ""),
            (tr("Version {v}", v=APP_VERSION), "dim"),
        ):
            label = QLabel(text)
            label.setObjectName(style)
            layout.addWidget(label, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(12)

        self.btn_start = self._button(tr("Start"), self.accept)
        self.btn_start.setObjectName("btnPrimary")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.setDefault(True)
        layout.addWidget(self.btn_start)
        layout.addSpacing(8)

        self.btn_feedback = self._button(tr("Send feedback"), lambda: open_page(FEEDBACK_URL, self))
        self.btn_donate = self._button(tr("☕ Support GammaNet"), lambda: open_page(DONATE_URL, self))
        self.btn_check = self._button(tr("Check for updates"), self.check_updates.emit)
        self.btn_about = self._button(tr("About GammaNet"), self.about.emit)
        self.btn_feedback.setVisible(bool(FEEDBACK_URL))
        self.btn_donate.setVisible(bool(DONATE_URL))
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, button in enumerate((self.btn_feedback, self.btn_donate, self.btn_check, self.btn_about)):
            button.setMinimumWidth(190)
            grid.addWidget(button, i // 2, i % 2)
        layout.addLayout(grid)

        # Result of looking for updates: hidden until there is one
        self.lbl_update = QLabel()
        self.lbl_update.setWordWrap(True)
        self.lbl_update.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_update.hide()
        layout.addWidget(self.lbl_update)
        self.btn_update = self._button("", self._accept_update)
        self.btn_update.hide()
        layout.addWidget(self.btn_update, alignment=Qt.AlignmentFlag.AlignHCenter)

        layout.addSpacing(8)
        self.chk_show = QCheckBox(tr("Show this window when the app opens"))
        palette = self.chk_show.palette()  # an empty checkbox would not stand out on the background
        palette.setColor(QPalette.ColorRole.Base, QColor("#3a4350"))
        self.chk_show.setPalette(palette)
        self.chk_show.setChecked(True)
        self.chk_show.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_show.toggled.connect(self.show_again_changed)
        layout.addWidget(self.chk_show, alignment=Qt.AlignmentFlag.AlignHCenter)

    @staticmethod
    def _button(text, action):
        button = QPushButton(text)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: action())
        return button

    def show_update(self, text, button=""):
        """What is known about updates; `button` is the text of the one that starts the update, if there is one."""
        self.lbl_update.setText(text)
        self.lbl_update.show()
        self.btn_update.setText(button)
        self.btn_update.setVisible(bool(button))

    def _accept_update(self):
        self.accept()
        self.update_accepted.emit()

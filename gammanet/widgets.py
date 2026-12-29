"""Pieces that several pages of analysis share."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from gammanet.i18n import tr


def make_table(columns, texts=None):
    """`columns`: (title, width or 0 to take the space left). With `texts` the titles follow the language."""
    table = QTableWidget(0, len(columns))
    table.setObjectName("regionsTable")
    table.setHorizontalHeaderLabels([tr(title) if title else "" for title, _ in columns])
    head = table.horizontalHeader()
    head.setHighlightSections(False)
    for col, (title, width) in enumerate(columns):
        item = table.horizontalHeaderItem(col)
        item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if texts and title:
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


def set_row(table, row, texts, data=None):
    """Write a row of `table`. `data` is kept in its first cell."""
    for col, text in enumerate(texts):
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        if col == 0 and data is not None:
            item.setData(Qt.ItemDataRole.UserRole, data)
        table.setItem(row, col, item)


def dim_label(text=""):
    label = QLabel(text)
    label.setObjectName("dim")
    label.setWordWrap(True)
    return label


class EmptyPage(QWidget):
    """What a page shows when it has nothing: a title, what to do, and the button to do it, if there is one."""

    def __init__(self, button=None):
        super().__init__()
        self.title, self.text = QLabel(), QLabel()
        self.title.setObjectName("emptyTitle")
        self.text.setObjectName("dim")
        layout = QVBoxLayout(self)
        layout.addStretch()
        for lbl in (self.title, self.text):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
            layout.addWidget(lbl)
        if button is not None:
            layout.addSpacing(10)
            layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()

    def show_text(self, title, text):
        self.title.setText(title)
        self.text.setText(text)

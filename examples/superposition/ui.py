# =============================================================================
#  Small Qt helpers shared by builder.py and viewer.py
# =============================================================================

import os

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QSizePolicy, QToolButton, QVBoxLayout, QWidget

_SETTINGS = ("arch-rosetta", "superposition")


# -----------------------------------------------------------------------------
# collapsible section
# -----------------------------------------------------------------------------
class Section(QWidget):
    """A titled panel whose body folds/unfolds when the header is clicked.
    Put the content in `self.body` (a QVBoxLayout)."""

    def __init__(self, title, expanded=True, key=None, level=1):
        super().__init__()
        self.setObjectName("section" if level == 1 else "subsection")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._key = f"section/{key or title}"
        expanded = QSettings(*_SETTINGS).value(self._key, expanded, type=bool)

        self.header = QToolButton()
        self.header.setObjectName("sectionHeader" if level == 1 else "subsectionHeader")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.header.toggled.connect(self.set_expanded)

        self.content = QWidget()
        self.content.setObjectName("sectionBody")
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(*((10, 2, 10, 10) if level == 1 else (8, 0, 8, 8)))
        self.body.setSpacing(8)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.header)
        lay.addWidget(self.content)
        self.set_expanded(expanded)

    def set_expanded(self, on):
        self.header.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.content.setVisible(on)
        QSettings(*_SETTINGS).setValue(self._key, bool(on))


# -----------------------------------------------------------------------------
# file dialogs
#
# Qt's own dialog (not the macOS native one): it is themed, it never leaves the
# menu bar dead when it is cancelled, and the last folder is remembered per kind
# of file (`key`).
# -----------------------------------------------------------------------------
def _dialog(parent, title, filters, key, mode, default_name=""):
    s = QSettings(*_SETTINGS)
    folder = s.value(f"dir/{key}", os.getcwd(), type=str)
    if not os.path.isdir(folder):
        folder = os.getcwd()
    dlg = QFileDialog(parent, title, folder, filters)
    dlg.setOption(QFileDialog.DontUseNativeDialog, True)
    dlg.setAcceptMode(mode)
    if mode == QFileDialog.AcceptOpen:
        dlg.setFileMode(QFileDialog.ExistingFile)
    else:
        dlg.setFileMode(QFileDialog.AnyFile)
        if default_name:
            dlg.selectFile(default_name)
    dlg.setWindowModality(Qt.WindowModal)
    path = dlg.selectedFiles()[0] if dlg.exec() and dlg.selectedFiles() else ""
    dlg.deleteLater()
    if path:
        s.setValue(f"dir/{key}", os.path.dirname(path))
    return path


def open_file(parent, title, filters, key):
    """-> selected path, or "" if cancelled."""
    return _dialog(parent, title, filters, key, QFileDialog.AcceptOpen)


def save_file(parent, title, default_name, filters, key, suffix=None):
    """-> selected path (with `suffix` appended if missing), or "" if cancelled."""
    path = _dialog(parent, title, filters, key, QFileDialog.AcceptSave, default_name)
    if path and suffix and not path.lower().endswith(suffix):
        path += suffix
    return path


def deferred(fn):
    """Slot that runs `fn` once the event loop is back: a modal dialog opened
    straight from a menu action can leave the menu stuck on macOS."""
    return lambda *_: QTimer.singleShot(0, fn)

# =============================================================================
#  Dark theme shared by builder.py and viewer.py (Qt side; scene.py holds the
#  matching VTK colours)
# =============================================================================

import os

from PySide6.QtGui import QColor, QPalette

_ICONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons").replace(os.sep, "/")

BG = "#1b2027"         # window
PANEL = "#232932"      # side panels, group boxes
FIELD = "#2b323c"      # inputs, tables
BORDER = "#3a424e"
TEXT = "#e8ecf1"
MUTED = "#9aa4b1"
ACCENT = "#29b6d9"     # cyan: selection, primary actions, focus
ACCENT_DARK = "#1e8fac"
PURPLE = "#7c4dff"
PINK = "#e4307f"

# VTK colours (0..1)
VTK_BG = (0.137, 0.161, 0.196)
VTK_TEXT = (0.91, 0.93, 0.95)
VTK_LINES = (0.62, 0.66, 0.72)

QSS = f"""
QComboBox::down-arrow {{ image: url({_ICONS}/chevron_down.svg); width: 12px; height: 12px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({_ICONS}/chevron_up.svg); width: 9px; height: 9px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({_ICONS}/chevron_down.svg); width: 9px; height: 9px; }}
* {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QScrollArea {{ background: {BG}; border: none; }}
QScrollArea > QWidget#qt_scrollarea_viewport, QWidget#panel {{ background: {BG}; }}
QTabWidget > QWidget, QStackedWidget > QWidget {{ background: {PANEL}; }}

QWidget#section {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}
QWidget#sectionBody {{ background: transparent; border: none; }}
QToolButton#sectionHeader {{
    background: transparent; border: none; padding: 9px 8px; font-weight: 700; font-size: 14px;
    text-align: left;
}}
QToolButton#sectionHeader:hover {{ color: {ACCENT}; }}
QWidget#subsection {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 6px; }}
QToolButton#subsectionHeader {{
    background: transparent; border: none; padding: 7px 6px; font-weight: 600; font-size: 13px;
    text-align: left; color: {MUTED};
}}
QToolButton#subsectionHeader:checked {{ color: {TEXT}; }}
QToolButton#subsectionHeader:hover {{ color: {ACCENT}; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}

QMenuBar {{ background: {BG}; padding: 2px; }}
QMenuBar::item {{ padding: 6px 14px; font-weight: 600; font-size: 14px; }}
QMenuBar::item:selected {{ background: {FIELD}; border-radius: 6px; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT}; color: #0d1117; }}
QStatusBar {{ background: {BG}; color: {MUTED}; }}

QGroupBox {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px;
    margin-top: 22px; padding: 10px 8px 8px 8px; font-weight: 700; font-size: 14px;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; top: 2px; padding: 0 4px; }}
QGroupBox QLabel, QGroupBox QCheckBox {{ font-weight: 400; font-size: 13px; }}
QLabel {{ background: transparent; }}

QTabWidget::pane {{ border: none; background: {PANEL}; border-radius: 8px; top: -1px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; padding: 9px 16px; margin-right: 2px;
    border-bottom: 3px solid transparent; font-weight: 600;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 3px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}

QPushButton {{
    background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT_DARK}; }}
QPushButton:disabled {{ color: #5d6672; border-color: #2e353f; }}
QPushButton#primary {{ background: {ACCENT}; color: #0d1117; border: none; font-weight: 700; }}
QPushButton#primary:hover {{ background: #45c6e6; }}
QPushButton#primary:disabled {{ background: #2b4e59; color: #6d8b94; }}
QPushButton#danger {{ background: {PINK}; border: none; font-weight: 700; }}
QPushButton#danger:disabled {{ background: {FIELD}; color: #5d6672; border: 1px solid #2e353f; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QListWidget, QTableWidget {{
    background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {ACCENT}; selection-color: #0d1117;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: {ACCENT};
    selection-color: #0d1117; outline: none;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 16px; border: none; background: transparent;
}}
QPlainTextEdit {{ font-family: Menlo, monospace; font-size: 11px; color: #c9d1db; }}

QTableWidget {{ gridline-color: {BORDER}; }}
QTableWidget QComboBox {{ border-radius: 4px; padding: 2px 4px; }}
QHeaderView::section {{
    background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px; font-weight: 600;
}}
QTableCornerButton::section {{ background: {PANEL}; border: none; }}
QListWidget::item {{ padding: 5px; border-radius: 4px; }}
QListWidget::item:selected {{ background: {ACCENT}; color: #0d1117; }}

QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border: 2px solid {MUTED}; border-radius: 4px; background: transparent;
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({_ICONS}/check.svg); }}
QCheckBox::indicator:disabled {{ border-color: #4a525e; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: {TEXT};
    border: 2px solid {ACCENT};
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}

QProgressBar {{
    background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px; text-align: center; height: 18px;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {ACCENT}; padding: 4px; }}
"""


def apply(app):
    """Fusion style + dark palette + stylesheet."""
    app.setStyle("Fusion")
    p = QPalette()
    for role, color in ((QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, FIELD),
                        (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, FIELD),
                        (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT),
                        (QPalette.HighlightedText, "#0d1117"), (QPalette.ToolTipBase, PANEL),
                        (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, MUTED)):
        p.setColor(role, QColor(color))
    app.setPalette(p)
    app.setStyleSheet(QSS)

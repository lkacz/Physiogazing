"""
NOVA dark-theme stylesheet for PySide6.

Professional dark palette with accent colours for interactive elements.

Qt6 enables high-DPI scaling by default — stylesheet ``px`` values are
logical pixels that Qt automatically maps to physical pixels via the
platform scale factor.  We do **not** multiply values by
``devicePixelRatio()`` here, because that would cause double-scaling.
The HiDPI rounding policy (set in ``main.py``) handles fractional
scale factors (125 %, 150 %) cleanly.
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication


def _dpi_ratio() -> float:
    """Return the primary screen's device-pixel ratio, or 1.0 if unavailable.

    Useful for code that deals with raw pixel buffers (icons, pixmaps)
    where Qt does **not** auto-scale.  Stylesheet values must NOT use
    this — Qt6 already scales logical ``px`` values in stylesheets.
    """
    app = QApplication.instance()
    if app is None:
        return 1.0
    screen = app.primaryScreen()
    if screen is None:
        return 1.0
    return screen.devicePixelRatio()


def build_stylesheet() -> str:
    """Generate the full stylesheet.

    All pixel values are in **logical** pixels.  Qt6's high-DPI
    framework scales them to physical pixels automatically.
    """
    return _STYLESHEET_TEMPLATE


_STYLESHEET_TEMPLATE = """
/* ── Global ────────────────────────────────────────────────────── */

QWidget {
    background-color: #2b2b2b;
    color: #e0e0e0;
    font-family: "Segoe UI", "Roboto", "Helvetica Neue", Arial, sans-serif;
    font-size: 10pt;
}

/* ── Main Window ───────────────────────────────────────────────── */

QMainWindow {
    background-color: #2b2b2b;
}

QMainWindow::separator {
    background-color: #444444;
    width: 2px;
    height: 2px;
}

/* ── Menu Bar ──────────────────────────────────────────────────── */

QMenuBar {
    background-color: #1e1e1e;
    color: #e0e0e0;
    border-bottom: 1px solid #3a3a3a;
    padding: 2px 0;
}

QMenuBar::item {
    padding: 4px 12px;
    border-radius: 3px;
}

QMenuBar::item:selected {
    background-color: #4a9eff;
    color: #ffffff;
}

QMenu {
    background-color: #333333;
    border: 1px solid #4a4a4a;
    border-radius: 4px;
    padding: 4px 0;
}

QMenu::item {
    padding: 6px 28px 6px 20px;
}

QMenu::item:selected {
    background-color: #4a9eff;
    color: #ffffff;
    border-radius: 2px;
}

QMenu::separator {
    height: 1px;
    background-color: #4a4a4a;
    margin: 4px 8px;
}

/* ── Toolbar ───────────────────────────────────────────────────── */

QToolBar {
    background-color: #1e1e1e;
    border-bottom: 1px solid #3a3a3a;
    padding: 4px 8px;
    spacing: 6px;
}

QToolBar::separator {
    width: 1px;
    background-color: #4a4a4a;
    margin: 4px 6px;
}

QToolBar QToolButton {
    background-color: transparent;
    color: #e0e0e0;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 24px;
}

QToolBar QToolButton:hover {
    background-color: #3c3c3c;
    border-color: #555555;
}

QToolBar QToolButton:focus {
    border-color: #8fc6ff;
}

QToolBar QToolButton:checked {
    background-color: #4a9eff;
    color: #ffffff;
    border-color: #4a9eff;
}

QToolBar QToolButton:checked:hover {
    background-color: #5ab0ff;
    border-color: #5ab0ff;
}

QToolBar QToolButton#qt_toolbar_ext_button {
    padding: 0;
    color: #f2f2f2;
    background-color: #34383e;
    border: 1px solid #787e86;
}

QToolBar QToolButton#qt_toolbar_ext_button:hover,
QToolBar QToolButton#qt_toolbar_ext_button:focus {
    border-color: #8fc6ff;
    background-color: #414b59;
}

/* ── Buttons ───────────────────────────────────────────────────── */

QPushButton {
    background-color: #3c3c3c;
    color: #e0e0e0;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 6px 16px;
    min-height: 22px;
}

QPushButton:hover {
    background-color: #4a4a4a;
    border-color: #4a9eff;
}

QPushButton:pressed {
    background-color: #2a2a2a;
    border-color: #4a9eff;
}

QPushButton:disabled {
    background-color: #2e2e2e;
    color: #888888;
    border-color: #3a3a3a;
}

QPushButton[accent="true"] {
    background-color: #4a9eff;
    color: #ffffff;
    border: 1px solid #3a8eef;
    font-weight: bold;
}

QPushButton[accent="true"]:hover {
    background-color: #5aaeFF;
}

QPushButton[accent="true"]:pressed {
    background-color: #3a8eef;
}

QPushButton[success="true"] {
    background-color: #4caf50;
    color: #ffffff;
    border: 1px solid #43a047;
    font-weight: bold;
}

QPushButton[success="true"]:hover {
    background-color: #66bb6a;
}

QPushButton[warning="true"] {
    background-color: #ff9800;
    color: #1e1e1e;
    border: 1px solid #f57c00;
    font-weight: bold;
}

QPushButton[danger="true"] {
    background-color: #f44336;
    color: #ffffff;
    border: 1px solid #e53935;
    font-weight: bold;
}

/* ── Combo Box ─────────────────────────────────────────────────── */

QComboBox {
    background-color: #3c3c3c;
    color: #e0e0e0;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 22px;
}

QComboBox:hover {
    border-color: #4a9eff;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 6px solid #e0e0e0;
    margin-right: 6px;
}

QComboBox QAbstractItemView {
    background-color: #333333;
    color: #e0e0e0;
    border: 1px solid #4a4a4a;
    selection-background-color: #4a9eff;
    selection-color: #ffffff;
}

/* ── Spin Boxes ────────────────────────────────────────────────── */

QSpinBox, QDoubleSpinBox {
    background-color: #3c3c3c;
    color: #e0e0e0;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 22px;
}

QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #4a9eff;
}

QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: #4a4a4a;
    border: none;
    width: 18px;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #5a5a5a;
}

/* ── Line Edit ─────────────────────────────────────────────────── */

QLineEdit {
    background-color: #3c3c3c;
    color: #e0e0e0;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 22px;
    selection-background-color: #4a9eff;
}

QLineEdit:focus {
    border-color: #4a9eff;
}

/* ── Group Box ─────────────────────────────────────────────────── */

QGroupBox {
    background-color: #333333;
    border: 1px solid #4a4a4a;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 2px 10px;
    color: #4a9eff;
}

/* ── Tab Widget ────────────────────────────────────────────────── */

QTabWidget::pane {
    background-color: #333333;
    border: 1px solid #4a4a4a;
    border-radius: 4px;
    top: -1px;
}

QTabBar::tab {
    background-color: #2b2b2b;
    color: #aaaaaa;
    border: 1px solid #4a4a4a;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 6px 14px;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #333333;
    color: #e0e0e0;
    border-bottom: 2px solid #4a9eff;
}

QTabBar::tab:hover:!selected {
    background-color: #3a3a3a;
    color: #e0e0e0;
}

/* ── Splitter ──────────────────────────────────────────────────── */

QSplitter::handle {
    background-color: #444444;
}

QSplitter::handle:horizontal {
    width: 3px;
}

QSplitter::handle:vertical {
    height: 3px;
}

QSplitter::handle:hover {
    background-color: #4a9eff;
}

/* ── Status Bar ────────────────────────────────────────────────── */

QStatusBar {
    background-color: #1e1e1e;
    color: #aaaaaa;
    border-top: 1px solid #3a3a3a;
    padding: 2px;
}

QStatusBar::item {
    border: none;
}

/* ── Scroll Bar ────────────────────────────────────────────────── */

QScrollBar:vertical {
    background-color: #2b2b2b;
    width: 10px;
    border: none;
}

QScrollBar::handle:vertical {
    background-color: #555555;
    border-radius: 4px;
    min-height: 30px;
    margin: 2px;
}

QScrollBar::handle:vertical:hover {
    background-color: #666666;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background-color: #2b2b2b;
    height: 10px;
    border: none;
}

QScrollBar::handle:horizontal {
    background-color: #555555;
    border-radius: 4px;
    min-width: 30px;
    margin: 2px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #666666;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

/* ── Tree Widget / List Widget ─────────────────────────────────── */

QTreeWidget, QListWidget, QTableWidget {
    background-color: #333333;
    alternate-background-color: #2e2e2e;
    color: #e0e0e0;
    border: 1px solid #4a4a4a;
    border-radius: 4px;
    outline: none;
}

QTreeWidget::item, QListWidget::item {
    padding: 4px 6px;
    border-radius: 2px;
}

QTreeWidget::item:selected, QListWidget::item:selected,
QTableWidget::item:selected {
    background-color: #4a9eff;
    color: #ffffff;
}

QTreeWidget::item:hover, QListWidget::item:hover {
    background-color: #3a3a3a;
}

QHeaderView::section {
    background-color: #363636;
    color: #cccccc;
    border: none;
    border-right: 1px solid #4a4a4a;
    border-bottom: 1px solid #4a4a4a;
    padding: 4px 8px;
    font-weight: bold;
}

/* ── Check Box / Radio Button ──────────────────────────────────── */

QCheckBox, QRadioButton {
    spacing: 6px;
    color: #e0e0e0;
}

QCheckBox:disabled, QRadioButton:disabled {
    color: #8c8c8c;
}

/* Checkbox indicators are painted by ReadableCheckBoxStyle.  QSS-only
   indicators collapse into ambiguous filled squares in item views on the dark
   theme, especially on selected table rows. */

QRadioButton::indicator:unchecked {
    border: 2px solid #9aa0a6;
    border-radius: 9px;
    background-color: #242424;
}

QRadioButton::indicator:unchecked:hover {
    border-color: #d2e4ff;
    background-color: #303842;
}

QRadioButton::indicator:checked {
    border: 2px solid #ffffff;
    border-radius: 9px;
    background: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5,
                                fx: 0.5, fy: 0.5,
                                stop: 0 #ffffff,
                                stop: 0.32 #ffffff,
                                stop: 0.36 #0d6efd,
                                stop: 1 #0d6efd);
}

QRadioButton::indicator:checked:hover {
    border-color: #ffffff;
    background: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5,
                                fx: 0.5, fy: 0.5,
                                stop: 0 #ffffff,
                                stop: 0.32 #ffffff,
                                stop: 0.36 #2d8cff,
                                stop: 1 #2d8cff);
}

QRadioButton::indicator:checked:disabled {
    border-color: #9aa0a6;
    background-color: #596274;
}

QRadioButton::indicator:unchecked:disabled {
    border-color: #5f6368;
    background-color: #2f2f2f;
}

/* ── Label ─────────────────────────────────────────────────────── */

QLabel {
    color: #e0e0e0;
    background-color: transparent;
}

QLabel[heading="true"] {
    font-size: 11pt;
    font-weight: bold;
    color: #4a9eff;
    padding-bottom: 4px;
}

/* ── Progress Bar ──────────────────────────────────────────────── */

QProgressBar {
    background-color: #3c3c3c;
    border: 1px solid #555555;
    border-radius: 4px;
    text-align: center;
    color: #e0e0e0;
    height: 18px;
}

QProgressBar::chunk {
    background-color: #4a9eff;
    border-radius: 3px;
}

/* ── Tool Tip ──────────────────────────────────────────────────── */

QToolTip {
    background-color: #444444;
    color: #e0e0e0;
    border: 1px solid #666666;
    border-radius: 3px;
    padding: 4px 8px;
}

"""

# Backward-compatible constant.
STYLESHEET = _STYLESHEET_TEMPLATE

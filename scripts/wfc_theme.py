"""Shared light (white) Qt theme for the WFC DS tools."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor


def apply_light_theme(app):
    """White windows with black text, regardless of the system's colour
    scheme (Fusion is otherwise light grey, or dark in Windows dark mode)."""
    from PySide6.QtGui import QPalette
    app.setStyle('Fusion')
    pal = app.style().standardPalette()
    white, black = QColor('#ffffff'), QColor('#000000')
    for group in (QPalette.Active, QPalette.Inactive):
        pal.setColor(group, QPalette.Window, white)
        pal.setColor(group, QPalette.Base, white)
        pal.setColor(group, QPalette.AlternateBase, QColor('#f6f6f6'))
        pal.setColor(group, QPalette.WindowText, black)
        pal.setColor(group, QPalette.Text, black)
        pal.setColor(group, QPalette.ButtonText, black)
        pal.setColor(group, QPalette.Button, QColor('#f4f4f4'))
        pal.setColor(group, QPalette.ToolTipBase, QColor('#ffffdc'))
        pal.setColor(group, QPalette.ToolTipText, black)
        pal.setColor(group, QPalette.PlaceholderText, QColor('#808080'))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor('#a0a0a0'))
    pal.setColor(QPalette.Disabled, QPalette.Window, white)
    pal.setColor(QPalette.Disabled, QPalette.Base, white)
    pal.setColor(QPalette.Disabled, QPalette.Button, QColor('#f4f4f4'))
    app.setPalette(pal)
    try:                                     # Qt 6.8+: stop following the OS dark mode
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except Exception:
        pass

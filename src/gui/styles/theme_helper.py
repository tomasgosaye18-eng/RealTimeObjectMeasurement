"""
theme_helper.py
===============
Utility that re-builds any inline stylesheet using the current theme palette.

Usage inside a widget
---------------------
    from src.gui.styles.theme_helper import recolor

    class MyWidget(QFrame):
        def _apply_style(self):
            self._do_style()

        def _do_style(self):
            C = current_colors()
            self.setStyleSheet(f"QFrame {{ background: {C.BACKGROUND_LIGHT}; }}")

        def refresh_colors(self, _mode: str = "") -> None:
            self._do_style()
"""

from __future__ import annotations
from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS, ColorPalette


def current_colors() -> ColorPalette:
    """Return the ColorPalette for the currently active theme mode."""
    from src.gui.styles.theme_manager import theme_manager
    return DARK_COLORS if theme_manager.is_dark() else LIGHT_COLORS

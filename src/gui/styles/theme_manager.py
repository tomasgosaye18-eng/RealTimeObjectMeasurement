"""
theme_manager.py
================
Central theme manager — handles dark / light mode switching.

Usage
-----
    from src.gui.styles.theme_manager import ThemeManager

    tm = ThemeManager()
    tm.set_mode("light")       # or "dark"
    app.setStyleSheet(tm.get_stylesheet())

The manager emits a ``theme_changed`` signal whenever the mode is
switched so every widget that holds a local stylesheet can refresh.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class ThemeManager(QObject):
    """
    Singleton-style theme manager.

    Signals
    -------
    theme_changed : str
        Emitted with the new mode ("dark" | "light") after a switch.
    """

    theme_changed = Signal(str)

    _instance: "ThemeManager | None" = None

    def __new__(cls):
        if cls._instance is None:
            # Can't call QObject.__new__ without an app, so we delay
            obj = super().__new__(cls)
            obj._mode = "dark"
            obj._initialized = False
            cls._instance = obj
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        super().__init__()
        self._mode = "dark"
        self._initialized = True

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    def is_dark(self) -> bool:
        return self._mode == "dark"

    def is_light(self) -> bool:
        return self._mode == "light"

    def set_mode(self, mode: str) -> None:
        """Switch theme to *mode* (``"dark"`` or ``"light"``)."""
        if mode not in ("dark", "light"):
            raise ValueError(f"Unknown theme mode: {mode!r}")
        if mode == self._mode:
            return
        self._mode = mode
        self.theme_changed.emit(mode)

    def toggle(self) -> str:
        """Toggle between dark and light; return the new mode."""
        new = "light" if self._mode == "dark" else "dark"
        self.set_mode(new)
        return new

    def get_stylesheet(self) -> str:
        """Return the full QSS stylesheet for the current mode."""
        from src.gui.styles import get_stylesheet
        return get_stylesheet(self._mode)

    def get_colors(self):
        """Return the ``ColorPalette`` for the current mode."""
        from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS
        return DARK_COLORS if self._mode == "dark" else LIGHT_COLORS


# Module-level convenience singleton
theme_manager = ThemeManager()

"""
colors.py
=========
Color palettes for dark and light themes.

Usage
-----
    from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS, Colors

    # Legacy code that imported COLORS still works (always = dark palette)
    from src.gui.styles.colors import COLORS
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ColorPalette:
    """Color palette — one instance per theme mode."""

    # Main backgrounds
    BACKGROUND_DARK: str = "#1A1D23"
    BACKGROUND_MEDIUM: str = "#22252C"
    BACKGROUND_LIGHT: str = "#2A2E38"
    BACKGROUND_HOVER: str = "#353A47"

    # Borders and dividers
    BORDER_SUBTLE: str = "#34384A"
    BORDER_MEDIUM: str = "#42465A"
    BORDER_STRONG: str = "#52566A"

    # Text colors
    TEXT_PRIMARY: str = "#E8EAED"
    TEXT_SECONDARY: str = "#9AA0A6"
    TEXT_DISABLED: str = "#5F6368"
    TEXT_INVERTED: str = "#1A1D23"

    # Accent colors
    ACCENT_PRIMARY: str = "#4A9EFF"
    ACCENT_PRIMARY_HOVER: str = "#5FA9FF"
    ACCENT_PRIMARY_PRESSED: str = "#3A8EEF"
    ACCENT_PRIMARY_DARK: str = "#2A7EDF"

    # Semantic colors
    SUCCESS: str = "#4CAF50"
    SUCCESS_LIGHT: str = "#6FBF73"
    WARNING: str = "#FF9800"
    WARNING_LIGHT: str = "#FFB333"
    ERROR: str = "#F44336"
    ERROR_LIGHT: str = "#F6665A"
    INFO: str = "#2196F3"
    INFO_LIGHT: str = "#4CA7F4"

    # Detection visualization (OpenCV overlays — same in both themes)
    DETECTION_CONTOUR: str = "#00FF00"
    DETECTION_YOLO: str = "#FF0000"
    DETECTION_MATCHED: str = "#FFFF00"

    # Measurement visualization
    MEASUREMENT_LINE: str = "#00FFFF"
    MEASUREMENT_TEXT: str = "#FFFFFF"
    CALIBRATION_POINT: str = "#FF00FF"

    # Chart
    CHART_PRIMARY: str = "#4A9EFF"
    CHART_SECONDARY: str = "#9C27B0"
    CHART_GRID: str = "#34384A"

    # Special
    TRANSPARENT: str = "transparent"
    OVERLAY_DARK: str = "rgba(26, 29, 35, 0.8)"
    OVERLAY_LIGHT: str = "rgba(42, 46, 56, 0.9)"


# ---------------------------------------------------------------------------
# Dark palette (original, unchanged)
# ---------------------------------------------------------------------------
DARK_COLORS = ColorPalette()

# ---------------------------------------------------------------------------
# Light palette
# ---------------------------------------------------------------------------
LIGHT_COLORS = ColorPalette(
    # Backgrounds — whites and very light grays
    BACKGROUND_DARK="#F0F2F5",       # Page background
    BACKGROUND_MEDIUM="#FFFFFF",     # Sidebar / topbar
    BACKGROUND_LIGHT="#FFFFFF",      # Cards / panels
    BACKGROUND_HOVER="#E8ECF0",      # Hover

    # Borders
    BORDER_SUBTLE="#DDE1E8",
    BORDER_MEDIUM="#C8CDD7",
    BORDER_STRONG="#A8AEBB",

    # Text
    TEXT_PRIMARY="#1A1D23",          # Near-black
    TEXT_SECONDARY="#5F6B7A",        # Medium gray
    TEXT_DISABLED="#A0A8B4",
    TEXT_INVERTED="#FFFFFF",         # White text on accent backgrounds

    # Accent (slightly deeper blue reads better on white)
    ACCENT_PRIMARY="#1A73E8",
    ACCENT_PRIMARY_HOVER="#1557B0",
    ACCENT_PRIMARY_PRESSED="#0D47A1",
    ACCENT_PRIMARY_DARK="#0A3D91",

    # Semantic (brighter on light background)
    SUCCESS="#2E7D32",
    SUCCESS_LIGHT="#43A047",
    WARNING="#E65100",
    WARNING_LIGHT="#F57C00",
    ERROR="#C62828",
    ERROR_LIGHT="#E53935",
    INFO="#0D47A1",
    INFO_LIGHT="#1565C0",

    # Detection / measurement overlays stay the same
    DETECTION_CONTOUR="#00C853",
    DETECTION_YOLO="#D50000",
    DETECTION_MATCHED="#FFD600",
    MEASUREMENT_LINE="#0091EA",
    MEASUREMENT_TEXT="#000000",
    CALIBRATION_POINT="#AA00FF",

    # Chart
    CHART_PRIMARY="#1A73E8",
    CHART_SECONDARY="#7B1FA2",
    CHART_GRID="#DDE1E8",

    TRANSPARENT="transparent",
    OVERLAY_DARK="rgba(240, 242, 245, 0.85)",
    OVERLAY_LIGHT="rgba(255, 255, 255, 0.9)",
)


class Colors:
    """Static color palette access (always dark for backward compat)."""

    palette = DARK_COLORS

    @classmethod
    def get_rgb(cls, hex_color: str) -> Tuple[int, int, int]:
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

    @classmethod
    def get_bgr(cls, hex_color: str) -> Tuple[int, int, int]:
        rgb = cls.get_rgb(hex_color)
        return (rgb[2], rgb[1], rgb[0])

    @classmethod
    def with_alpha(cls, hex_color: str, alpha: float) -> str:
        r, g, b = cls.get_rgb(hex_color)
        return f"rgba({r}, {g}, {b}, {alpha})"


# Legacy alias (always dark — existing code that imports COLORS is unaffected)
COLORS = DARK_COLORS

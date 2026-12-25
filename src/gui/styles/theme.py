"""
theme.py
========
Professional dark theme configuration for the desktop application.

Provides consistent styling constants for:
- Typography (fonts, sizes, weights)
- Spacing (margins, padding)
- Dimensions (widget sizes, icon sizes)
- Border radius
- Animation durations
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass(frozen=True)
class Typography:
    """Typography configuration."""
    
    # Font families
    FONT_FAMILY: str = "Segoe UI, Arial, sans-serif"
    FONT_FAMILY_MONO: str = "Consolas, Courier New, monospace"
    
    # Font sizes (points)
    FONT_SIZE_SMALL: int = 9
    FONT_SIZE_NORMAL: int = 10
    FONT_SIZE_MEDIUM: int = 11
    FONT_SIZE_LARGE: int = 12
    FONT_SIZE_XLARGE: int = 14
    FONT_SIZE_TITLE: int = 16
    FONT_SIZE_HEADING: int = 20
    
    # Font weights
    WEIGHT_NORMAL: int = 400
    WEIGHT_MEDIUM: int = 500
    WEIGHT_SEMIBOLD: int = 600
    WEIGHT_BOLD: int = 700


@dataclass(frozen=True)
class Spacing:
    """Spacing configuration (pixels)."""
    
    # Padding
    PADDING_TINY: int = 4
    PADDING_SMALL: int = 8
    PADDING_MEDIUM: int = 12
    PADDING_LARGE: int = 16
    PADDING_XLARGE: int = 24
    
    # Margins
    MARGIN_TINY: int = 4
    MARGIN_SMALL: int = 8
    MARGIN_MEDIUM: int = 12
    MARGIN_LARGE: int = 16
    MARGIN_XLARGE: int = 24
    
    # Component spacing
    ITEM_SPACING: int = 8
    SECTION_SPACING: int = 16
    PAGE_SPACING: int = 24


@dataclass(frozen=True)
class Dimensions:
    """Dimension configuration (pixels)."""
    
    # Sidebar
    SIDEBAR_WIDTH: int = 220
    SIDEBAR_COLLAPSED_WIDTH: int = 60
    SIDEBAR_ITEM_HEIGHT: int = 48
    
    # Topbar
    TOPBAR_HEIGHT: int = 60
    
    # Statusbar
    STATUSBAR_HEIGHT: int = 32
    
    # Icons
    ICON_SIZE_SMALL: int = 16
    ICON_SIZE_NORMAL: int = 20
    ICON_SIZE_MEDIUM: int = 24
    ICON_SIZE_LARGE: int = 32
    ICON_SIZE_XLARGE: int = 48
    
    # Buttons
    BUTTON_HEIGHT: int = 36
    BUTTON_HEIGHT_SMALL: int = 28
    BUTTON_HEIGHT_LARGE: int = 44
    BUTTON_MIN_WIDTH: int = 100
    
    # Input fields
    INPUT_HEIGHT: int = 36
    INPUT_HEIGHT_SMALL: int = 28
    
    # Cards
    CARD_MIN_HEIGHT: int = 100
    CARD_MIN_WIDTH: int = 200
    
    # Metric cards
    METRIC_CARD_WIDTH: int = 180
    METRIC_CARD_HEIGHT: int = 120
    
    # Result panel
    RESULT_PANEL_MIN_WIDTH: int = 300
    
    # Border radius
    RADIUS_SMALL: int = 4
    RADIUS_MEDIUM: int = 6
    RADIUS_LARGE: int = 8
    RADIUS_XLARGE: int = 12
    
    # Border width
    BORDER_WIDTH: int = 1
    BORDER_WIDTH_MEDIUM: int = 2
    BORDER_WIDTH_THICK: int = 3


@dataclass(frozen=True)
class Animation:
    """Animation configuration (milliseconds)."""
    
    DURATION_FAST: int = 150
    DURATION_NORMAL: int = 250
    DURATION_SLOW: int = 350
    
    # Easing
    EASING_STANDARD: str = "ease-in-out"
    EASING_ENTER: str = "ease-out"
    EASING_EXIT: str = "ease-in"


class Theme:
    """
    Centralized theme configuration.
    
    Provides access to all styling constants used throughout the application.
    """
    
    typography = Typography()
    spacing = Spacing()
    dimensions = Dimensions()
    animation = Animation()
    
    @classmethod
    def as_dict(cls) -> Dict[str, Any]:
        """
        Export theme as a dictionary.
        
        Returns
        -------
        Dict[str, Any]
            All theme configuration values
        """
        return {
            "typography": {
                k: v for k, v in cls.typography.__dict__.items()
                if not k.startswith('_')
            },
            "spacing": {
                k: v for k, v in cls.spacing.__dict__.items()
                if not k.startswith('_')
            },
            "dimensions": {
                k: v for k, v in cls.dimensions.__dict__.items()
                if not k.startswith('_')
            },
            "animation": {
                k: v for k, v in cls.animation.__dict__.items()
                if not k.startswith('_')
            },
        }


# Convenience exports
TYPOGRAPHY = Theme.typography
SPACING = Theme.spacing
DIMENSIONS = Theme.dimensions
ANIMATION = Theme.animation

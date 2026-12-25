"""
src.gui.widgets
===============
Reusable GUI components for the desktop application.
"""

from .sidebar import SidebarWidget
from .topbar import TopBarWidget
from .image_viewer import ImageViewer
from .video_viewer import VideoViewer
from .result_panel import ResultPanel
from .metric_card import MetricCard
from .status_indicator import StatusIndicator
from .control_panel import ControlPanel
from .notification_widget import NotificationWidget

__all__ = [
    "SidebarWidget",
    "TopBarWidget",
    "ImageViewer",
    "VideoViewer",
    "ResultPanel",
    "MetricCard",
    "StatusIndicator",
    "ControlPanel",
    "NotificationWidget",
]

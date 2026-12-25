"""
src.gui.pages
=============
Application pages — Phases 1–10.
"""

from .dashboard_page import DashboardPage
from .live_detection_page import LiveDetectionPage
from .image_processing_page import ImageProcessingPage
from .object_detection_page import ObjectDetectionPage
from .measurement_page import MeasurementPage
from .calibration_page import CalibrationPage
from .comparison_page import ComparisonPage
from .settings_page import SettingsPage

# Phase 10 — data management pages
from .history_page import HistoryPage
from .analytics_page import AnalyticsPage
from .reports_page import ReportsPage

__all__ = [
    # Phase 1–9 pages
    "DashboardPage",
    "LiveDetectionPage",
    "ImageProcessingPage",
    "ObjectDetectionPage",
    "MeasurementPage",
    "CalibrationPage",
    "ComparisonPage",
    "SettingsPage",
    # Phase 10 pages
    "HistoryPage",
    "AnalyticsPage",
    "ReportsPage",
]

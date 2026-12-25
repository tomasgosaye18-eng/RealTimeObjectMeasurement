"""
comparison_page.py
==================
Detection method comparison page (Phase 8 integration).
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from ..utils.ui_helpers import UIHelpers


class ComparisonPage(QWidget):
    """
    Detection comparison page for contour vs YOLO.
    
    TODO: Implement comparison UI with:
    - Side-by-side detection visualization
    - Performance metrics comparison
    - IoU calculation
    - Method recommendations
    """
    
    def __init__(self, app_controller, parent=None):
        super().__init__(parent)
        self._controller = app_controller
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        title = UIHelpers.create_label("Detection Comparison", "title")
        layout.addWidget(title)
        
        info = UIHelpers.create_label(
            "🚧  Coming Soon\n\n"
            "The Detection Comparison workspace is currently under development\n"
            "and will be available in the next few weeks.",
            "secondary"
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        layout.addStretch()

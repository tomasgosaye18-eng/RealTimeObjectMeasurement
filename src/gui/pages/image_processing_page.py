"""
image_processing_page.py
========================
Image processing workspace (Phase 3-4 integration).
"""

import numpy as np
import cv2
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QGroupBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QFileDialog, QSplitter, QSlider, QLineEdit
)
from PySide6.QtCore import Qt, QThread
from pathlib import Path
from typing import Optional

from ..widgets.image_viewer import ImageViewer
from ..widgets.notification_widget import NotificationWidget
from ..workers.image_processing_worker import ImageProcessingWorker
from ..styles.colors import COLORS
from ..styles.theme import SPACING
from ..utils.ui_helpers import UIHelpers

from src.preprocessing import PreprocessingEngine, PreprocessingConfig
from src.segmentation import SegmentationEngine, SegmentationConfig
from src.camera import ImageSource


class ImageProcessingPage(QWidget):
    """Image preprocessing and segmentation workspace."""
    
    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller
        self._original_image: Optional[np.ndarray] = None
        self._processed_image: Optional[np.ndarray] = None
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Setup UI."""
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Left controls
        ctrl = self._create_controls()
        main_layout.addWidget(ctrl)
        
        # Right image panels
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
                                         SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM)
        right_layout.setSpacing(SPACING.PADDING_MEDIUM)
        
        # Notification
        self._notification = NotificationWidget()
        right_layout.addWidget(self._notification)
        
        # Image viewers side by side
        viewers_layout = QHBoxLayout()
        
        orig_group = QGroupBox("Original Image")
        og_layout = QVBoxLayout(orig_group)
        self._original_viewer = ImageViewer()
        og_layout.addWidget(self._original_viewer)
        viewers_layout.addWidget(orig_group)
        
        proc_group = QGroupBox("Processed Image")
        pc_layout = QVBoxLayout(proc_group)
        self._processed_viewer = ImageViewer()
        pc_layout.addWidget(self._processed_viewer)
        viewers_layout.addWidget(proc_group)
        
        right_layout.addLayout(viewers_layout)
        
        # Action buttons
        btn_layout = QHBoxLayout()
        save_btn = UIHelpers.create_button("💾  Save Result", "primary")
        save_btn.clicked.connect(self._save_result)
        reset_btn = UIHelpers.create_button("↩  Reset")
        reset_btn.clicked.connect(self._reset)
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(reset_btn)
        btn_layout.addStretch()
        right_layout.addLayout(btn_layout)
        
        main_layout.addWidget(right, 1)
    
    def _create_controls(self) -> QWidget:
        """Create control panel."""
        panel = QWidget()
        panel.setObjectName("imgProcPanel")
        self._ctrl_panel = panel
        panel.setFixedWidth(230)
        self._do_panel_style()
        
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(SPACING.PADDING_MEDIUM, SPACING.PADDING_LARGE,
                                   SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM)
        layout.setSpacing(SPACING.PADDING_MEDIUM)
        
        # Title
        layout.addWidget(UIHelpers.create_label("Image Processing", "heading"))
        
        # Load image
        load_btn = UIHelpers.create_button("📂  Open Image", "primary")
        load_btn.clicked.connect(self._open_image)
        layout.addWidget(load_btn)
        
        # Preprocessing
        pre_group = QGroupBox("Preprocessing (Phase 3)")
        pre_layout = QVBoxLayout(pre_group)
        pre_layout.setSpacing(6)
        
        self._gaussian_check = QCheckBox("Gaussian Blur")
        self._gaussian_check.setChecked(True)
        pre_layout.addWidget(self._gaussian_check)
        
        # Kernel Size indented under Gaussian Blur
        kernel_row = QHBoxLayout()
        kernel_row.setContentsMargins(20, 0, 0, 0)
        kernel_row.addWidget(UIHelpers.create_label("Kernel:", "secondary"))
        self._gaussian_kernel = QLineEdit("5")
        self._gaussian_kernel.setFixedWidth(44)
        self._gaussian_kernel.setMaxLength(2)
        self._gaussian_kernel.setAlignment(Qt.AlignCenter)
        kernel_row.addWidget(self._gaussian_kernel)
        kernel_row.addStretch()
        pre_layout.addLayout(kernel_row)
        
        pre_layout.addSpacing(4)
        
        self._clahe_check = QCheckBox("CLAHE Enhancement")
        self._clahe_check.setChecked(True)
        self._clahe_check.toggled.connect(self._on_clahe_toggled)
        pre_layout.addWidget(self._clahe_check)
        
        self._median_check = QCheckBox("Median Filter")
        self._median_check.setChecked(False)
        pre_layout.addWidget(self._median_check)
        
        self._hist_eq_check = QCheckBox("Histogram Equalization")
        self._hist_eq_check.setChecked(False)
        self._hist_eq_check.toggled.connect(self._on_hist_eq_toggled)
        pre_layout.addWidget(self._hist_eq_check)
        
        layout.addWidget(pre_group)
        
        # Segmentation (Phase 4) — hidden for now
        seg_group = QGroupBox("Segmentation (Phase 4)")
        seg_layout = QVBoxLayout(seg_group)
        seg_layout.setSpacing(8)
        seg_layout.setContentsMargins(8, 12, 8, 8)

        self._seg_enable = QCheckBox("Apply Segmentation")
        self._seg_enable.setChecked(False)
        seg_layout.addWidget(self._seg_enable)

        seg_layout.addWidget(UIHelpers.create_label("Method:", "secondary"))
        self._seg_method = QComboBox()
        self._seg_method.addItems([
            "Adaptive Gaussian", "Binary", "Adaptive Mean",
            "Otsu", "Canny Edge"
        ])
        self._seg_method.setFixedHeight(28)
        seg_layout.addWidget(self._seg_method)

        self._morph_check = QCheckBox("Morphological Cleanup")
        self._morph_check.setChecked(True)
        self._morph_check.toggled.connect(self._on_morph_toggled)
        seg_layout.addWidget(self._morph_check)

        # Morph operation indented under Morphological Cleanup
        morph_row = QHBoxLayout()
        morph_row.setContentsMargins(20, 0, 0, 0)
        morph_row.addWidget(UIHelpers.create_label("Operation:", "secondary"))
        self._morph_op = QComboBox()
        self._morph_op.addItems(["close", "open", "erode", "dilate"])
        self._morph_op.setFixedHeight(28)
        morph_row.addWidget(self._morph_op)
        seg_layout.addLayout(morph_row)

        layout.addWidget(seg_group)
        seg_group.setVisible(False)   # disabled from UI for now
        
        # Apply button
        apply_btn = UIHelpers.create_button("⚡  Apply Processing", "success")
        apply_btn.clicked.connect(self._apply_processing)
        layout.addWidget(apply_btn)
        
        layout.addStretch()
        return panel
    
    def _open_image(self) -> None:
        """Open an image file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image",
            str(Path.home()),
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff)"
        )
        
        if not path:
            return
        
        try:
            src = ImageSource()
            src.load_image(path)
            image = src.get_image()
            src.release()
            
            if image is None:
                self._notification.show_error("Failed to load image")
                return
            
            self._original_image = image.copy()
            self._processed_image = None
            
            # Record in application state (used by save-session)
            if hasattr(self._controller, "set_current_image"):
                self._controller.set_current_image(image, str(path))
            
            self._original_viewer.display_cv_image(image)
            self._processed_viewer.clear()
            
            self._notification.show_success(f"Loaded: {Path(path).name}")
        
        except Exception as e:
            self._notification.show_error(f"Error loading image: {e}")
    
    def _apply_processing(self) -> None:
        """Apply selected processing operations."""
        if self._original_image is None:
            self._notification.show_warning("Please load an image first")
            return
        
        try:
            # Build config
            kernel = int(self._gaussian_kernel.text() or "5")
            if kernel % 2 == 0:
                kernel += 1
            
            preprocess_config = PreprocessingConfig(
                enable_gaussian=self._gaussian_check.isChecked(),
                gaussian_kernel_size=(kernel, kernel),
                enable_clahe=self._clahe_check.isChecked(),
                enable_median=self._median_check.isChecked(),
                allow_dual_filter=self._gaussian_check.isChecked() and self._median_check.isChecked(),
                enable_histogram_eq=self._hist_eq_check.isChecked()
            )
            
            # Preprocessing
            engine = PreprocessingEngine(preprocess_config)
            result = engine.process_frame(self._original_image)
            
            # Segmentation
            if self._seg_enable.isChecked():
                method_text = self._seg_method.currentText()
                use_morph = self._morph_check.isChecked()
                morph_op = self._morph_op.currentText()  # "close", "open", "erode", "dilate"

                is_canny = method_text == "Canny Edge"

                # Map the morph-operation combo to the two boolean flags
                # that SegmentationConfig actually supports.
                # "erode" and "dilate" have no dedicated flags; we apply
                # them manually after the engine runs.
                enable_opening = use_morph and morph_op == "open"
                enable_closing = use_morph and morph_op == "close"

                seg_config = SegmentationConfig(
                    enable_binary=method_text == "Binary",
                    enable_adaptive=method_text in ("Adaptive Gaussian", "Adaptive Mean"),
                    enable_otsu=method_text == "Otsu",
                    enable_opening=enable_opening,
                    enable_closing=enable_closing,
                )

                seg_engine = SegmentationEngine(seg_config)
                seg_result = seg_engine.segment_image(result)

                if is_canny:
                    # Canny produces an edge map, not a binary mask
                    seg_output = seg_result.edge_map if seg_result.edge_map is not None else result
                else:
                    seg_output = seg_result.binary_mask if seg_result.binary_mask is not None else result

                # Apply erode/dilate manually when selected (not natively
                # supported as flags in SegmentationConfig)
                if use_morph and morph_op in ("erode", "dilate") and seg_output is not None:
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                    if morph_op == "erode":
                        seg_output = cv2.erode(seg_output, kernel, iterations=1)
                    else:
                        seg_output = cv2.dilate(seg_output, kernel, iterations=1)

                result = seg_output
            
            self._processed_image = result
            self._processed_viewer.display_cv_image(result)
            self._notification.show_success("Processing complete")
        
        except Exception as e:
            self._notification.show_error(f"Processing failed: {e}")
    
    def _save_result(self) -> None:
        """Save the processed image."""
        if self._processed_image is None:
            self._notification.show_warning("No processed image to save")
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Processed Image",
            str(Path("results/images/processed.png")),
            "Images (*.png *.jpg)"
        )
        
        if path:
            cv2.imwrite(path, self._processed_image)
            self._notification.show_success(f"Saved: {Path(path).name}")
    
    def _do_panel_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        # Only set the panel background and border — everything else
        # (GroupBox, QSpinBox, QComboBox, QPushButton, QCheckBox) is
        # handled by the global QSS so layout is never disturbed.
        self._ctrl_panel.setStyleSheet(f"""
            QWidget#imgProcPanel {{
                background: {C.BACKGROUND_MEDIUM};
                border-right: 1px solid {C.BORDER_SUBTLE};
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_panel_style()

    def _on_clahe_toggled(self, checked: bool) -> None:
        """CLAHE and Histogram Equalization are mutually exclusive."""
        if checked and self._hist_eq_check.isChecked():
            self._hist_eq_check.blockSignals(True)
            self._hist_eq_check.setChecked(False)
            self._hist_eq_check.blockSignals(False)

    def _on_hist_eq_toggled(self, checked: bool) -> None:
        """Histogram Equalization and CLAHE are mutually exclusive."""
        if checked and self._clahe_check.isChecked():
            self._clahe_check.blockSignals(True)
            self._clahe_check.setChecked(False)
            self._clahe_check.blockSignals(False)

    def _on_morph_toggled(self, checked: bool) -> None:
        """Enable/disable the morph operation combo with its parent checkbox."""
        self._morph_op.setEnabled(checked)

    def _reset(self) -> None:
        """Reset to original image."""
        if self._original_image is not None:
            self._original_viewer.display_cv_image(self._original_image)
        
        self._processed_image = None
        self._processed_viewer.clear()
        self._notification.show_info("Reset to original")

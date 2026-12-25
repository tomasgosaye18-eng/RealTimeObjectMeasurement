"""
segmentation subpackage
-----------------------
Phase 4: Image Segmentation and Edge Detection Engine.

This package provides a fully modular, configurable segmentation engine
that sits between the Phase 3 preprocessing layer and the Phase 5
contour-based object detection layer.

Exported names
--------------
Configuration
    SegmentationConfig

Exceptions
    SegmentationError
    InvalidImageError
    InvalidThresholdError
    InvalidKernelError
    InvalidMaskError
    EdgeDetectionError
    SegmentationConfigError

Processing components
    ThresholdingProcessor
    EdgeDetector
    MorphologicalProcessor
    MaskProcessor

Engine
    SegmentationEngine
    SegmentationResult

Visualization
    SegmentationVisualizer

Typical usage
-------------
    from src.preprocessing import PreprocessingEngine
    from src.segmentation  import SegmentationEngine, SegmentationConfig

    pre = PreprocessingEngine()
    seg = SegmentationEngine()

    enhanced = pre.process_frame(bgr_frame)   # Phase 3 output
    result   = seg.segment_image(enhanced)    # Phase 4 output

    mask  = result.binary_mask                # clean binary mask
    edges = result.edge_map                   # Canny edge map
    stats = result.mask_statistics            # foreground percentage etc.
"""

from src.segmentation.exceptions import (
    SegmentationError,
    InvalidImageError,
    InvalidThresholdError,
    InvalidKernelError,
    InvalidMaskError,
    EdgeDetectionError,
    SegmentationConfigError,
)
from src.segmentation.segmentation_config import SegmentationConfig
from src.segmentation.thresholding import ThresholdingProcessor
from src.segmentation.edge_detector import EdgeDetector
from src.segmentation.morphological_operations import MorphologicalProcessor
from src.segmentation.mask_processor import MaskProcessor
from src.segmentation.segmentation_engine import SegmentationEngine, SegmentationResult
from src.segmentation.segmentation_visualizer import SegmentationVisualizer

__all__ = [
    # Exceptions
    "SegmentationError",
    "InvalidImageError",
    "InvalidThresholdError",
    "InvalidKernelError",
    "InvalidMaskError",
    "EdgeDetectionError",
    "SegmentationConfigError",
    # Configuration
    "SegmentationConfig",
    # Processing components
    "ThresholdingProcessor",
    "EdgeDetector",
    "MorphologicalProcessor",
    "MaskProcessor",
    # Engine + result
    "SegmentationEngine",
    "SegmentationResult",
    # Visualization
    "SegmentationVisualizer",
]

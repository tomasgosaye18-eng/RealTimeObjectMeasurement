"""
detection subpackage
--------------------
Phase 5: Contour-Based Object Detection.

This package provides a fully modular, configurable contour-detection
engine that consumes the binary mask produced by the Phase 4
segmentation layer and produces structured, pixel-based object
records for the future measurement layer (Phase 7).

Exported names
--------------
Configuration
    DetectionConfig

Exceptions
    DetectionError
    InvalidMaskError
    ContourExtractionError
    ContourFilterError
    BoundingBoxError
    ObjectPropertyError
    DetectionConfigError
    DetectionVisualizationError

Result models
    BoundingBox
    DetectedObject
    DetectionStatus
    DetectionResult

Processing components
    ContourExtractor
    ContourFilter
    BoundingBoxCalculator
    ObjectPropertyCalculator

Engine
    ContourDetector

Pipeline (Phases 2-5 integration)
    DetectionPipeline

Visualization
    DetectionVisualizer

Typical usage
-------------
    from src.segmentation import SegmentationEngine
    from src.detection  import ContourDetector, DetectionVisualizer

    seg = SegmentationEngine()
    det = ContourDetector()

    seg_result = seg.segment_image(enhanced_frame)   # Phase 4
    det_result = det.detect(seg_result.binary_mask)  # Phase 5

    for obj in det_result.objects:
        print(obj.object_id, obj.bbox.width, obj.bbox.height)

    annotated = DetectionVisualizer().draw(original_frame, det_result)
"""

from src.detection.exceptions import (
    DetectionError,
    InvalidMaskError,
    ContourExtractionError,
    ContourFilterError,
    BoundingBoxError,
    ObjectPropertyError,
    DetectionConfigError,
    DetectionVisualizationError,
)
from src.detection.detection_config import DetectionConfig
from src.detection.detection_result import (
    BoundingBox,
    DetectedObject,
    DetectionStatus,
    DetectionResult,
)
from src.detection.contour_extractor import ContourExtractor
from src.detection.contour_filter import ContourFilter
from src.detection.bounding_box import BoundingBoxCalculator
from src.detection.object_properties import ObjectPropertyCalculator
from src.detection.contour_detector import ContourDetector
from src.detection.detection_visualizer import DetectionVisualizer
from src.detection.detection_pipeline import DetectionPipeline

__all__ = [
    # Exceptions
    "DetectionError",
    "InvalidMaskError",
    "ContourExtractionError",
    "ContourFilterError",
    "BoundingBoxError",
    "ObjectPropertyError",
    "DetectionConfigError",
    "DetectionVisualizationError",
    # Configuration
    "DetectionConfig",
    # Result models
    "BoundingBox",
    "DetectedObject",
    "DetectionStatus",
    "DetectionResult",
    # Processing components
    "ContourExtractor",
    "ContourFilter",
    "BoundingBoxCalculator",
    "ObjectPropertyCalculator",
    # Engine
    "ContourDetector",
    # Pipeline
    "DetectionPipeline",
    # Visualization
    "DetectionVisualizer",
]

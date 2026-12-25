"""
yolo.detection_comparator
--------------------------
Comparison tool for YOLO vs contour-based detection results.

This module provides side-by-side comparison of two detection approaches:
- **YOLO** (deep learning, semantic class labels)
- **Contour** (classical computer vision, geometry-based)

The comparator calculates:
- Detection count differences.
- Bounding-box IoU (Intersection over Union) for spatial overlap.
- Processing time comparison.
- Class distribution (YOLO only).

It does NOT determine which method is "correct" — ground-truth evaluation
requires a labeled dataset.  This tool reports observable differences to
help users understand detection behavior.

Usage
-----
    from src.yolo import DetectionComparator

    comp = DetectionComparator()
    summary = comp.compare(yolo_result, contour_detection_result)

    print(summary["yolo_count"], summary["contour_count"])
    print(summary["avg_iou"])

    # Side-by-side visualization
    combined = comp.draw_comparison(
        image, yolo_result, contour_detection_result
    )
    cv2.imshow("Comparison", combined)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.yolo.yolo_result import YOLOResult, YOLODetection
from src.detection.detection_result import DetectionResult, DetectedObject
from src.yolo.yolo_visualizer import YOLOVisualizer
from src.detection.detection_visualizer import DetectionVisualizer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectionComparator:
    """
    Compares YOLO detection results with contour-based detection results.

    Parameters
    ----------
    iou_threshold : float, optional
        IoU threshold for considering two boxes as matching (default: 0.5).
    """

    def __init__(self, iou_threshold: float = 0.5) -> None:
        self.iou_threshold = max(0.0, min(1.0, float(iou_threshold)))

    # ------------------------------------------------------------------
    # IoU calculation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_iou(
        box1: Tuple[int, int, int, int],
        box2: Tuple[int, int, int, int],
    ) -> float:
        """
        Compute Intersection over Union (IoU) for two bounding boxes.

        Parameters
        ----------
        box1, box2 : tuple[int, int, int, int]
            Bounding boxes in ``(x, y, width, height)`` format.

        Returns
        -------
        float
            IoU score in [0.0, 1.0].
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Convert to (x1, y1, x2, y2)
        x1_max = x1 + w1
        y1_max = y1 + h1
        x2_max = x2 + w2
        y2_max = y2 + h2

        # Intersection rectangle
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1_max, x2_max)
        yi2 = min(y1_max, y2_max)

        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        inter_area = inter_w * inter_h

        # Union
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        if union_area == 0:
            return 0.0

        return float(inter_area) / float(union_area)

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def compare(
        self,
        yolo_result: YOLOResult,
        contour_result: DetectionResult,
    ) -> Dict[str, object]:
        """
        Compare two detection results and return a summary dictionary.

        Parameters
        ----------
        yolo_result : YOLOResult
            YOLO detection result.
        contour_result : DetectionResult
            Contour-based detection result.

        Returns
        -------
        dict
            Summary with keys:
            - ``yolo_count`` (int): YOLO detection count.
            - ``contour_count`` (int): Contour detection count.
            - ``count_difference`` (int): abs(yolo_count - contour_count).
            - ``yolo_time_ms`` (float): YOLO inference time.
            - ``contour_time_ms`` (float): Contour processing time.
            - ``time_difference_ms`` (float): yolo_time - contour_time.
            - ``yolo_classes`` (dict): Class name → count for YOLO.
            - ``avg_iou`` (float or None): Average IoU for matched boxes.
            - ``max_iou`` (float or None): Maximum IoU.
            - ``min_iou`` (float or None): Minimum IoU (excluding zeros).
            - ``matched_pairs`` (int): Number of box pairs with IoU >= threshold.
        """
        yolo_count = yolo_result.detection_count
        contour_count = contour_result.object_count

        yolo_time = yolo_result.inference_time_ms
        contour_time = contour_result.processing_time_ms

        yolo_classes = yolo_result.get_class_counts()

        # Compute pairwise IoU for all bounding boxes
        ious = self._compute_all_ious(
            yolo_result.detections,
            contour_result.objects,
        )

        avg_iou = None
        max_iou = None
        min_iou = None
        matched_pairs = 0

        if ious:
            avg_iou = sum(ious) / len(ious)
            max_iou = max(ious)
            nonzero = [iou for iou in ious if iou > 0.0]
            min_iou = min(nonzero) if nonzero else 0.0
            matched_pairs = sum(1 for iou in ious if iou >= self.iou_threshold)

        return {
            "yolo_count": yolo_count,
            "contour_count": contour_count,
            "count_difference": abs(yolo_count - contour_count),
            "yolo_time_ms": yolo_time,
            "contour_time_ms": contour_time,
            "time_difference_ms": yolo_time - contour_time,
            "yolo_classes": yolo_classes,
            "avg_iou": round(avg_iou, 3) if avg_iou is not None else None,
            "max_iou": round(max_iou, 3) if max_iou is not None else None,
            "min_iou": round(min_iou, 3) if min_iou is not None else None,
            "matched_pairs": matched_pairs,
        }

    def _compute_all_ious(
        self,
        yolo_detections: List[YOLODetection],
        contour_objects: List[DetectedObject],
    ) -> List[float]:
        """Compute IoU for every YOLO-contour bounding-box pair."""
        ious = []
        for ydet in yolo_detections:
            ybox = (ydet.x, ydet.y, ydet.width, ydet.height)
            for cobj in contour_objects:
                cbox = (
                    cobj.bbox.x, cobj.bbox.y,
                    cobj.bbox.width, cobj.bbox.height,
                )
                iou = self.compute_iou(ybox, cbox)
                if iou > 0.0:
                    ious.append(iou)
        return ious

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def draw_comparison(
        self,
        image: np.ndarray,
        yolo_result: YOLOResult,
        contour_result: DetectionResult,
        yolo_visualizer: Optional[YOLOVisualizer] = None,
        contour_visualizer: Optional[DetectionVisualizer] = None,
    ) -> np.ndarray:
        """
        Draw YOLO and contour detections side by side on the same image.

        Parameters
        ----------
        image : np.ndarray
            Original BGR uint8 image.
        yolo_result : YOLOResult
            YOLO detection result.
        contour_result : DetectionResult
            Contour detection result.
        yolo_visualizer : YOLOVisualizer, optional
            Custom YOLO visualizer.  If None, default is used.
        contour_visualizer : DetectionVisualizer, optional
            Custom contour visualizer.  If None, default is used.

        Returns
        -------
        np.ndarray
            Horizontally concatenated image showing both results side by side.

        Notes
        -----
        The left half shows YOLO detections; the right half shows contour
        detections.  A dividing line separates them.
        """
        if yolo_visualizer is None:
            yolo_visualizer = YOLOVisualizer(show_overlay=True)
        if contour_visualizer is None:
            contour_visualizer = DetectionVisualizer()

        # Draw YOLO detections
        yolo_vis = yolo_visualizer.draw(image, yolo_result)

        # Draw contour detections
        contour_vis = contour_visualizer.draw(image, contour_result)

        # Ensure both images have the same height (pad if necessary)
        h1, w1 = yolo_vis.shape[:2]
        h2, w2 = contour_vis.shape[:2]
        h = max(h1, h2)

        if h1 < h:
            pad = np.zeros((h - h1, w1, 3), dtype=np.uint8)
            yolo_vis = np.vstack([yolo_vis, pad])
        if h2 < h:
            pad = np.zeros((h - h2, w2, 3), dtype=np.uint8)
            contour_vis = np.vstack([contour_vis, pad])

        # Concatenate horizontally
        combined = np.hstack([yolo_vis, contour_vis])

        # Draw vertical dividing line
        div_x = w1
        cv2.line(
            combined,
            (div_x, 0),
            (div_x, h),
            (255, 255, 255),
            thickness=3,
        )

        # Add labels
        cv2.putText(
            combined,
            "YOLO",
            (10, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            combined,
            "Contour",
            (div_x + 10, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

        return combined

    def __repr__(self) -> str:
        return f"DetectionComparator(iou_threshold={self.iou_threshold})"

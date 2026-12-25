"""
yolo.measurement_adapter
------------------------
Adapter for integrating YOLO detection results with Phase 7 measurement.

YOLO detections provide bounding boxes and class labels, but NOT precise
contours.  The bounding box width and height can be used to estimate
physical dimensions **only when**:
1. A valid calibration profile is available.
2. The object plane is roughly parallel to the camera's image plane.
3. The bounding box tightly fits the object (little background padding).

This adapter performs safe, limited measurement integration:
- Transforms YOLO bounding-box centers using Phase 6 calibration.
- Computes approximate physical width and height from bounding-box pixel
  dimensions and the calibration scale.
- Marks all measurements as **approximate** in validation messages.
- Returns CALIBRATION_REQUIRED status when no calibration is available.
- Does NOT invent contour-based area or perimeter (these require
  segmentation, which YOLO alone does not provide).

Usage
-----
    from src.yolo import YOLOResult, YOLOMeasurementAdapter
    from src.calibration import CalibrationManager

    result = yolo_detector.detect(image)
    cal_mgr = CalibrationManager()
    profile = cal_mgr.active_profile

    adapter = YOLOMeasurementAdapter()
    measurements = adapter.measure(result, profile)

    for m in measurements.measurements:
        if m.is_successful:
            print(f"Object {m.object_id}: {m.width:.2f} × {m.height:.2f} {m.length_unit}")
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from src.yolo.yolo_result import YOLOResult, YOLODetection
from src.measurement.measurement_result import (
    MeasurementResult,
    ObjectMeasurement,
    MeasurementStatus,
)
from src.calibration.calibration_profile import CalibrationProfile
from src.calibration.coordinate_transformer import CoordinateTransformer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class YOLOMeasurementAdapter:
    """
    Integrates YOLO detection results with Phase 7 measurement.

    This adapter computes approximate physical dimensions for YOLO bounding
    boxes using the active calibration profile.  It explicitly marks all
    measurements as approximate and does not compute contour-based area or
    perimeter.

    Parameters
    ----------
    default_unit : str, optional
        Length unit for measurements when not specified by the calibration
        (default: "cm").
    precision : int, optional
        Number of decimal places for rounding (default: 2).
    """

    def __init__(
        self,
        default_unit: str = "cm",
        precision: int = 2,
    ) -> None:
        self.default_unit = default_unit
        self.precision = max(0, int(precision))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure(
        self,
        yolo_result: YOLOResult,
        calibration_profile: Optional[CalibrationProfile],
    ) -> MeasurementResult:
        """
        Compute approximate physical measurements for YOLO detections.

        Parameters
        ----------
        yolo_result : YOLOResult
            YOLO detection result.
        calibration_profile : CalibrationProfile, optional
            Active calibration profile.  When ``None`` or not usable,
            all measurements are marked as CALIBRATION_REQUIRED.

        Returns
        -------
        MeasurementResult
            Aggregate measurement result with per-object measurements.

        Notes
        -----
        - Width and height are computed from bounding-box pixel dimensions
          using the calibration scale.
        - Area and perimeter are set to ``None`` (YOLO bounding boxes do
          not represent precise object boundaries).
        - All measurements include a validation message stating they are
          approximate.
        """
        t_start = time.perf_counter()

        # Validate calibration availability
        if calibration_profile is None or not calibration_profile.is_usable:
            logger.info(
                "YOLOMeasurementAdapter: no usable calibration — "
                "all measurements marked as CALIBRATION_REQUIRED."
            )
            measurements = self._create_uncalibrated_measurements(yolo_result)
            t_end = time.perf_counter()
            return MeasurementResult(
                measurements=measurements,
                total_objects=yolo_result.detection_count,
                successful_count=0,
                failed_count=len(measurements),
                calibration_profile_id=None,
                processing_time_ms=(t_end - t_start) * 1000.0,
            )

        # Measure each detection
        measurements = []
        for det in yolo_result.detections:
            m = self._measure_detection(det, calibration_profile)
            measurements.append(m)

        successful = sum(1 for m in measurements if m.is_successful)
        failed = len(measurements) - successful

        t_end = time.perf_counter()
        result = MeasurementResult(
            measurements=measurements,
            total_objects=yolo_result.detection_count,
            successful_count=successful,
            failed_count=failed,
            calibration_profile_id=calibration_profile.profile_id,
            processing_time_ms=(t_end - t_start) * 1000.0,
        )

        logger.info(
            "YOLOMeasurementAdapter: measured %d detection(s) → "
            "%d success, %d failed.",
            yolo_result.detection_count,
            successful,
            failed,
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_uncalibrated_measurements(
        self,
        yolo_result: YOLOResult,
    ) -> list:
        """Return a list of CALIBRATION_REQUIRED measurements."""
        return [
            ObjectMeasurement(
                object_id=det.object_id,
                length_unit=self.default_unit,
                area_unit=f"{self.default_unit}2",
                center_x_px=det.center_x,
                center_y_px=det.center_y,
                status=MeasurementStatus.CALIBRATION_REQUIRED,
                validation_messages=[
                    "No valid calibration profile available. "
                    "Physical measurements cannot be computed."
                ],
            )
            for det in yolo_result.detections
        ]

    def _measure_detection(
        self,
        det: YOLODetection,
        profile: CalibrationProfile,
    ) -> ObjectMeasurement:
        """Compute measurements for a single YOLO detection."""
        unit = profile.unit if profile.is_scale else self.default_unit
        area_unit = f"{unit}2"

        measurement = ObjectMeasurement(
            object_id=det.object_id,
            length_unit=unit,
            area_unit=area_unit,
            center_x_px=det.center_x,
            center_y_px=det.center_y,
            calibration_profile_id=profile.profile_id,
            measurement_method=(
                "scale" if profile.is_scale else "perspective"
            ),
            status=MeasurementStatus.FAILED,
        )

        # Add explanatory message upfront
        measurement.validation_messages.append(
            "Approximate measurement from YOLO bounding box. "
            "Width/height may include background padding. "
            "Area/perimeter require contour segmentation (not available)."
        )

        try:
            if profile.is_scale:
                self._measure_scale(det, profile, measurement)
            elif profile.is_perspective:
                self._measure_perspective(det, profile, measurement)
            else:
                measurement.validation_messages.append(
                    f"Unknown calibration method: {profile.method}"
                )
        except Exception as exc:
            logger.warning(
                "Measurement failed for detection %d: %s",
                det.object_id, exc,
            )
            measurement.validation_messages.append(
                f"Measurement computation failed: {exc}"
            )

        # Determine final status
        if measurement.width is not None and measurement.height is not None:
            measurement.status = MeasurementStatus.SUCCESS
        elif measurement.width is not None or measurement.height is not None:
            measurement.status = MeasurementStatus.PARTIAL
        else:
            measurement.status = MeasurementStatus.FAILED

        return measurement

    def _measure_scale(
        self,
        det: YOLODetection,
        profile: CalibrationProfile,
        measurement: ObjectMeasurement,
    ) -> None:
        """Measure using scale calibration (pixels_per_unit)."""
        ppu = profile.pixels_per_unit
        if ppu is None or ppu <= 0:
            measurement.validation_messages.append(
                "Invalid pixels_per_unit in calibration profile."
            )
            return

        width_real = det.width / ppu
        height_real = det.height / ppu

        measurement.width = round(width_real, self.precision)
        measurement.height = round(height_real, self.precision)

        # Area/perimeter remain None — cannot accurately compute from bbox alone

    def _measure_perspective(
        self,
        det: YOLODetection,
        profile: CalibrationProfile,
        measurement: ObjectMeasurement,
    ) -> None:
        """Measure using perspective calibration (homography)."""
        if profile.homography is None or profile.inverse_homography is None:
            measurement.validation_messages.append(
                "Homography matrix not available in calibration profile."
            )
            return

        transformer = CoordinateTransformer(profile.homography)

        # Transform bounding-box corners to plane coordinates
        # Top-left and bottom-right
        corners_px = np.array([
            [det.x, det.y],                 # top-left
            [det.x2, det.y2],               # bottom-right
        ], dtype=np.float32)

        try:
            corners_plane = transformer.to_plane(corners_px)
        except Exception as exc:
            measurement.validation_messages.append(
                f"Coordinate transformation failed: {exc}"
            )
            return

        x1_plane, y1_plane = corners_plane[0]
        x2_plane, y2_plane = corners_plane[1]

        width_real = abs(x2_plane - x1_plane)
        height_real = abs(y2_plane - y1_plane)

        measurement.width = round(width_real, self.precision)
        measurement.height = round(height_real, self.precision)

        # Also compute and store plane center
        center_px = np.array([[det.center_x, det.center_y]], dtype=np.float32)
        try:
            center_plane = transformer.to_plane(center_px)[0]
            measurement.center_x_plane = round(center_plane[0], self.precision)
            measurement.center_y_plane = round(center_plane[1], self.precision)
        except Exception as exc:
            measurement.validation_messages.append(
                f"Center transformation failed: {exc}"
            )

    def __repr__(self) -> str:
        return (
            f"YOLOMeasurementAdapter("
            f"unit='{self.default_unit}', "
            f"precision={self.precision})"
        )

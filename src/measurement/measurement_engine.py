"""
measurement.measurement_engine
-------------------------------
Main measurement engine coordinating all Phase 7 sub-modules.

MeasurementEngine is the single entry point for converting Phase 5
detection results into physical measurements.  It orchestrates:

1. Calibration validation.
2. Per-object measurement (width, height, area, perimeter, centre).
3. Unit conversion.
4. Result aggregation.

The engine processes all objects in one ``DetectionResult`` as a
batch and returns a ``MeasurementResult`` containing one
``ObjectMeasurement`` per detected object (or per successful object
when ``include_failed_measurements=False``).

Usage
-----
    from src.calibration import CalibrationEngine
    from src.detection import ContourDetector
    from src.measurement import MeasurementEngine

    cal_engine = CalibrationEngine()
    detector = ContourDetector()
    measurer = MeasurementEngine()

    # Calibrate (once).
    profile = cal_engine.calibrate_scale(
        known_length=10.0, pixel_length=500.0, unit="cm"
    )

    # Detect objects.
    detection_result = detector.detect(binary_mask)

    # Measure objects.
    measurement_result = measurer.measure(detection_result, profile)

    for m in measurement_result.measurements:
        print(m.object_id, m.width, m.height, m.area)
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import DetectedObject, DetectionResult
from src.measurement.area_calculator import AreaCalculator
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.dimension_calculator import DimensionCalculator
from src.measurement.exceptions import (
    CalibrationRequiredError,
    InvalidCalibrationError,
    MeasurementError,
)
from src.measurement.measurement_config import MeasurementConfig
from src.measurement.measurement_result import (
    MeasurementResult,
    MeasurementStatus,
    ObjectMeasurement,
)
from src.measurement.measurement_validator import MeasurementValidator
from src.measurement.perimeter_calculator import PerimeterCalculator
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class MeasurementEngine:
    """
    Main Phase 7 measurement engine.

    Parameters
    ----------
    config : MeasurementConfig, optional
        Configuration controlling units, precision, validation, and
        measurement method.  Defaults to ``MeasurementConfig()``.
    """

    def __init__(self, config: Optional[MeasurementConfig] = None) -> None:
        self._config = config or MeasurementConfig()
        self._validator = MeasurementValidator(self._config)

        # Per-frame state (reset every measure() call).
        self._profile: Optional[CalibrationProfile] = None
        self._coord_measurer: Optional[CoordinateMeasurer] = None
        self._dimension_calc: Optional[DimensionCalculator] = None
        self._area_calc: Optional[AreaCalculator] = None
        self._perimeter_calc: Optional[PerimeterCalculator] = None

    @property
    def config(self) -> MeasurementConfig:
        """The active measurement configuration."""
        return self._config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure(
        self,
        detection_result: DetectionResult,
        calibration_profile: Optional[CalibrationProfile],
    ) -> MeasurementResult:
        """
        Measure all objects in a detection result using the given
        calibration profile.

        Parameters
        ----------
        detection_result : DetectionResult
            Phase 5 output containing detected objects.
        calibration_profile : CalibrationProfile or None
            Phase 6 calibration profile.  When ``None``, all
            measurements fail with ``CALIBRATION_REQUIRED`` status.

        Returns
        -------
        MeasurementResult
            Aggregate result with one ``ObjectMeasurement`` per
            detected object (or fewer when
            ``include_failed_measurements=False``).

        Raises
        ------
        MeasurementError
            Only for unexpected structural problems in the detection
            result or configuration.  Per-object measurement failures
            are recorded in the result, not raised.
        """
        t_start = time.perf_counter()

        # Validate calibration upfront.
        cal_validation = self._validator.check_calibration(
            calibration_profile
        )
        if not cal_validation.is_valid:
            logger.warning(
                "Calibration validation failed: %s",
                cal_validation.errors,
            )
            # Proceed with CALIBRATION_REQUIRED status for all objects.
            return self._measure_without_calibration(
                detection_result, t_start
            )

        # Calibration is usable: initialise calculators.
        self._profile = calibration_profile
        self._initialise_calculators()

        # Measure each object.
        measurements = []
        for detected_obj in detection_result.objects:
            obj_meas = self._measure_object(detected_obj)
            if (
                obj_meas.is_successful
                or self._config.include_failed_measurements
            ):
                measurements.append(obj_meas)

        # Aggregate.
        successful = sum(1 for m in measurements if m.is_successful)
        failed = len(measurements) - successful

        t_end = time.perf_counter()
        processing_time_ms = (t_end - t_start) * 1000.0

        result = MeasurementResult(
            measurements=measurements,
            total_objects=detection_result.object_count,
            successful_count=successful,
            failed_count=failed,
            calibration_profile_id=(
                self._profile.profile_id if self._profile else None
            ),
            processing_time_ms=processing_time_ms,
        )

        logger.info(
            "Measured %d object(s) in %.2f ms: %d successful, %d failed.",
            result.total_objects,
            result.processing_time_ms,
            result.successful_count,
            result.failed_count,
        )
        return result

    # ------------------------------------------------------------------
    # No-calibration path
    # ------------------------------------------------------------------

    def _measure_without_calibration(
        self,
        detection_result: DetectionResult,
        t_start: float,
    ) -> MeasurementResult:
        """
        Return a result where all measurements have
        CALIBRATION_REQUIRED status.
        """
        measurements = []
        for obj in detection_result.objects:
            obj_meas = ObjectMeasurement(
                object_id=obj.object_id,
                width=None,
                height=None,
                area=None,
                perimeter=None,
                length_unit=self._config.default_length_unit,
                area_unit=self._config.default_area_unit,
                center_x_px=obj.center_x,
                center_y_px=obj.center_y,
                center_x_plane=None,
                center_y_plane=None,
                calibration_profile_id=None,
                measurement_method="none",
                status=MeasurementStatus.CALIBRATION_REQUIRED,
                validation_messages=[
                    "No valid calibration profile available."
                ],
            )
            if self._config.include_failed_measurements:
                measurements.append(obj_meas)

        t_end = time.perf_counter()
        return MeasurementResult(
            measurements=measurements,
            total_objects=detection_result.object_count,
            successful_count=0,
            failed_count=len(measurements),
            calibration_profile_id=None,
            processing_time_ms=(t_end - t_start) * 1000.0,
        )

    # ------------------------------------------------------------------
    # Calculator initialisation
    # ------------------------------------------------------------------

    def _initialise_calculators(self) -> None:
        """
        Build the calculator instances for the current calibration
        profile.
        """
        if self._profile is None:
            raise InvalidCalibrationError(
                "Cannot initialise calculators without a profile."
            )
        self._coord_measurer = CoordinateMeasurer(self._profile)
        self._dimension_calc = DimensionCalculator(
            self._profile, self._coord_measurer
        )
        self._area_calc = AreaCalculator(
            self._profile, self._coord_measurer
        )
        self._perimeter_calc = PerimeterCalculator(
            self._profile, self._coord_measurer
        )
        logger.debug(
            "Measurement calculators initialised for profile %s.",
            self._profile.profile_id,
        )

    # ------------------------------------------------------------------
    # Per-object measurement
    # ------------------------------------------------------------------

    def _measure_object(
        self, obj: DetectedObject
    ) -> ObjectMeasurement:
        """
        Measure one detected object.

        Returns an ``ObjectMeasurement`` with status SUCCESS, PARTIAL,
        or FAILED depending on how many values could be computed.
        """
        messages = []

        # Pre-validation.
        obj_validation = self._validator.check_object(obj)
        if not obj_validation.is_valid:
            messages.extend(obj_validation.errors)
            return self._failed_measurement(obj, messages)

        # Pixel-space centre (always available).
        cx_px, cy_px = CoordinateMeasurer.center_pixels(obj.bbox)

        # Plane-space centre (perspective only).
        cx_plane, cy_plane = None, None
        if self._profile.is_perspective and self._coord_measurer:
            cx_plane, cy_plane = self._coord_measurer.center_plane(
                obj.bbox
            )

        # Width and height.
        width, height = None, None
        try:
            width, height = self._dimension_calc.calculate(obj)
        except Exception as exc:
            messages.append(f"Dimension calculation failed: {exc}")
            logger.warning(
                "Dimension calculation failed for object %d: %s",
                obj.object_id, exc,
            )

        # Area.
        area = None
        try:
            area = self._area_calc.calculate(obj)
        except Exception as exc:
            messages.append(f"Area calculation failed: {exc}")
            logger.warning(
                "Area calculation failed for object %d: %s",
                obj.object_id, exc,
            )

        # Perimeter.
        perimeter = None
        try:
            perimeter = self._perimeter_calc.calculate(obj)
        except Exception as exc:
            messages.append(f"Perimeter calculation failed: {exc}")
            logger.warning(
                "Perimeter calculation failed for object %d: %s",
                obj.object_id, exc,
            )

        # Post-validation.
        result_validation = self._validator.check_measurement_values(
            width, height, area, perimeter
        )
        if not result_validation.is_valid:
            messages.extend(result_validation.errors)

        # Determine status.
        success_count = sum(
            1 for v in (width, height, area, perimeter) if v is not None
        )
        if success_count == 4 and result_validation.is_valid:
            status = MeasurementStatus.SUCCESS
        elif success_count > 0:
            status = MeasurementStatus.PARTIAL
        else:
            status = MeasurementStatus.FAILED

        return ObjectMeasurement(
            object_id=obj.object_id,
            width=width,
            height=height,
            area=area,
            perimeter=perimeter,
            length_unit=self._profile.unit,
            area_unit=f"{self._profile.unit}2",
            center_x_px=cx_px,
            center_y_px=cy_px,
            center_x_plane=cx_plane,
            center_y_plane=cy_plane,
            calibration_profile_id=self._profile.profile_id,
            measurement_method=(
                "perspective" if self._profile.is_perspective else "scale"
            ),
            status=status,
            validation_messages=messages,
        )

    def _failed_measurement(
        self, obj: DetectedObject, messages: list[str]
    ) -> ObjectMeasurement:
        """Build a fully-failed ObjectMeasurement."""
        return ObjectMeasurement(
            object_id=obj.object_id,
            width=None,
            height=None,
            area=None,
            perimeter=None,
            length_unit=(
                self._profile.unit if self._profile
                else self._config.default_length_unit
            ),
            area_unit=(
                f"{self._profile.unit}2" if self._profile
                else self._config.default_area_unit
            ),
            center_x_px=obj.center_x,
            center_y_px=obj.center_y,
            center_x_plane=None,
            center_y_plane=None,
            calibration_profile_id=(
                self._profile.profile_id if self._profile else None
            ),
            measurement_method=(
                "perspective" if self._profile and self._profile.is_perspective
                else "scale"
            ),
            status=MeasurementStatus.FAILED,
            validation_messages=messages,
        )

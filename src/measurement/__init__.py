"""
measurement subpackage
----------------------
Phase 7: Object Measurement Engine.

Converts Phase 5 contour-detection results into physical measurements
(width, height, area, perimeter, centre) using Phase 6 camera
calibration profiles.

Supported calibration methods
------------------------------
- Scale calibration: pixels_per_unit factor applied uniformly.
- Perspective calibration: contours projected via homography, then
  measured in calibrated-plane coordinates.

Supported units
---------------
Length: mm, cm, m, in
Area:   mm2, cm2, m2, in2

Exported names
--------------
Exceptions
    MeasurementError
    MeasurementConfigError
    CalibrationRequiredError
    InvalidCalibrationError
    DimensionCalculationError
    AreaCalculationError
    PerimeterCalculationError
    CoordinateMeasurementError
    UnitConversionError
    MeasurementValidationError
    MeasurementVisualizationError

Configuration
    MeasurementConfig

Result models
    MeasurementStatus
    ObjectMeasurement
    MeasurementResult

Unit conversion
    UnitConverter

Validation
    MeasurementValidationResult
    MeasurementValidator

Calculators
    CoordinateMeasurer
    DimensionCalculator
    AreaCalculator
    PerimeterCalculator

Engine
    MeasurementEngine

Visualizer
    MeasurementVisualizer

Typical usage
-------------
    from src.calibration import CalibrationEngine
    from src.detection import ContourDetector
    from src.measurement import MeasurementEngine, MeasurementVisualizer

    cal_engine = CalibrationEngine()
    profile = cal_engine.calibrate_scale(
        known_length=10.0, pixel_length=500.0, unit="cm"
    )

    detector = ContourDetector()
    detection_result = detector.detect(binary_mask)

    engine = MeasurementEngine()
    measurement_result = engine.measure(detection_result, profile)

    for m in measurement_result.measurements:
        print(m.object_id, m.width, m.height, m.area, m.length_unit)

    annotated_image = MeasurementVisualizer().draw(
        original_image, detection_result, measurement_result
    )
"""

from src.measurement.exceptions import (
    MeasurementError,
    MeasurementConfigError,
    CalibrationRequiredError,
    InvalidCalibrationError,
    DimensionCalculationError,
    AreaCalculationError,
    PerimeterCalculationError,
    CoordinateMeasurementError,
    UnitConversionError,
    MeasurementValidationError,
    MeasurementVisualizationError,
)
from src.measurement.measurement_config import MeasurementConfig
from src.measurement.measurement_result import (
    MeasurementStatus,
    ObjectMeasurement,
    MeasurementResult,
)
from src.measurement.measurement_converter import UnitConverter
from src.measurement.measurement_validator import (
    MeasurementValidationResult,
    MeasurementValidator,
)
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.dimension_calculator import DimensionCalculator
from src.measurement.area_calculator import AreaCalculator
from src.measurement.perimeter_calculator import PerimeterCalculator
from src.measurement.measurement_engine import MeasurementEngine
from src.measurement.measurement_visualizer import MeasurementVisualizer

__all__ = [
    # Exceptions
    "MeasurementError",
    "MeasurementConfigError",
    "CalibrationRequiredError",
    "InvalidCalibrationError",
    "DimensionCalculationError",
    "AreaCalculationError",
    "PerimeterCalculationError",
    "CoordinateMeasurementError",
    "UnitConversionError",
    "MeasurementValidationError",
    "MeasurementVisualizationError",
    # Configuration
    "MeasurementConfig",
    # Result models
    "MeasurementStatus",
    "ObjectMeasurement",
    "MeasurementResult",
    # Converter
    "UnitConverter",
    # Validation
    "MeasurementValidationResult",
    "MeasurementValidator",
    # Calculators
    "CoordinateMeasurer",
    "DimensionCalculator",
    "AreaCalculator",
    "PerimeterCalculator",
    # Engine
    "MeasurementEngine",
    # Visualizer
    "MeasurementVisualizer",
]

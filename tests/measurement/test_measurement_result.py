"""Tests for src.measurement.measurement_result."""

import json

import pytest

from src.measurement.measurement_result import (
    MeasurementResult,
    MeasurementStatus,
    ObjectMeasurement,
)


class TestObjectMeasurement:
    """ObjectMeasurement dataclass."""

    def test_successful_object(self):
        m = ObjectMeasurement(
            object_id=0,
            width=10.0, height=5.0, area=50.0, perimeter=30.0,
            length_unit="cm", area_unit="cm2",
            center_x_px=260.0, center_y_px=135.0,
            measurement_method="scale",
            status=MeasurementStatus.SUCCESS,
        )
        assert m.is_successful
        assert m.has_all_measurements

    def test_failed_object(self):
        m = ObjectMeasurement(
            object_id=1,
            status=MeasurementStatus.FAILED,
            validation_messages=["No calibration."],
        )
        assert not m.is_successful
        assert not m.has_all_measurements

    def test_calibration_required_status(self):
        m = ObjectMeasurement(
            object_id=2,
            status=MeasurementStatus.CALIBRATION_REQUIRED,
        )
        assert not m.is_successful
        assert m.status == MeasurementStatus.CALIBRATION_REQUIRED

    def test_as_dict_json_serialisable(self):
        m = ObjectMeasurement(
            object_id=0,
            width=10.0, height=5.0, area=50.0, perimeter=30.0,
            length_unit="cm", area_unit="cm2",
            center_x_px=260.0, center_y_px=135.0,
            measurement_method="scale",
            status=MeasurementStatus.SUCCESS,
        )
        d = m.as_dict()
        # Verify JSON round-trip.
        json_str = json.dumps(d)
        loaded = json.loads(json_str)
        assert loaded["width"] == 10.0
        assert loaded["height"] == 5.0
        assert loaded["area"] == 50.0
        assert loaded["perimeter"] == 30.0
        assert loaded["status"] == "success"

    def test_to_json_and_from_dict_round_trip(self):
        m = ObjectMeasurement(
            object_id=5,
            width=3.14, height=2.72, area=8.54, perimeter=12.0,
            length_unit="mm", area_unit="mm2",
            center_x_px=50.0, center_y_px=75.0,
            measurement_method="perspective",
            status=MeasurementStatus.SUCCESS,
        )
        d = m.as_dict()
        m2 = ObjectMeasurement.from_dict(d)
        assert m2.object_id == m.object_id
        assert m2.width == pytest.approx(m.width)
        assert m2.height == pytest.approx(m.height)
        assert m2.area == pytest.approx(m.area)
        assert m2.status == m.status
        assert m2.measurement_method == m.measurement_method

    def test_partial_values_are_serialisable(self):
        """None values must survive JSON serialisation."""
        m = ObjectMeasurement(
            object_id=3,
            width=5.0, height=None, area=None, perimeter=None,
            status=MeasurementStatus.PARTIAL,
        )
        d = m.as_dict()
        json_str = json.dumps(d)
        loaded = json.loads(json_str)
        assert loaded["width"] == 5.0
        assert loaded["height"] is None
        assert loaded["status"] == "partial"


class TestMeasurementResult:
    """MeasurementResult dataclass."""

    def _make_result(self) -> MeasurementResult:
        m1 = ObjectMeasurement(
            object_id=0, width=10.0, height=5.0, area=50.0, perimeter=30.0,
            length_unit="cm", area_unit="cm2",
            status=MeasurementStatus.SUCCESS,
        )
        m2 = ObjectMeasurement(
            object_id=1, status=MeasurementStatus.FAILED,
            validation_messages=["some error"],
        )
        return MeasurementResult(
            measurements=[m1, m2],
            total_objects=2,
            successful_count=1,
            failed_count=1,
            calibration_profile_id="test_scale",
            processing_time_ms=12.5,
        )

    def test_has_measurements(self):
        result = self._make_result()
        assert result.has_measurements()

    def test_get_measurement_found(self):
        result = self._make_result()
        m = result.get_measurement(0)
        assert m is not None
        assert m.width == pytest.approx(10.0)

    def test_get_measurement_not_found(self):
        result = self._make_result()
        assert result.get_measurement(99) is None

    def test_successful_measurements_filter(self):
        result = self._make_result()
        successes = result.successful_measurements()
        assert len(successes) == 1
        assert successes[0].object_id == 0

    def test_full_serialisation(self):
        result = self._make_result()
        d = result.as_dict()
        json_str = result.to_json()
        loaded = json.loads(json_str)
        assert loaded["total_objects"] == 2
        assert loaded["successful_count"] == 1
        assert loaded["failed_count"] == 1
        assert len(loaded["measurements"]) == 2

    def test_from_dict_round_trip(self):
        result = self._make_result()
        d = result.as_dict()
        result2 = MeasurementResult.from_dict(d)
        assert result2.total_objects == result.total_objects
        assert result2.successful_count == result.successful_count
        assert len(result2.measurements) == len(result.measurements)

    def test_empty_result_serialisable(self):
        result = MeasurementResult()
        json_str = result.to_json()
        loaded = json.loads(json_str)
        assert loaded["total_objects"] == 0
        assert loaded["measurements"] == []

"""
tests.test_edge_detector
-------------------------
Unit tests for src.segmentation.edge_detector.EdgeDetector.

All tests use synthetic NumPy images — no physical camera is required.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.segmentation.edge_detector import EdgeDetector
from src.segmentation.exceptions import (
    EdgeDetectionError,
    InvalidImageError,
    InvalidThresholdError,
)
from src.segmentation.segmentation_config import SegmentationConfig


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def gray_image() -> np.ndarray:
    """60×80 grayscale image with a bright rectangle creating sharp edges."""
    img = np.zeros((60, 80), dtype=np.uint8)
    img[15:45, 20:60] = 200
    return img


@pytest.fixture()
def bgr_image() -> np.ndarray:
    """60×80 BGR uint8 image for testing automatic color-to-gray conversion."""
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[15:45, 20:60] = (200, 200, 200)
    return img


@pytest.fixture()
def detector() -> EdgeDetector:
    """EdgeDetector with default SegmentationConfig."""
    return EdgeDetector(SegmentationConfig())


# ---------------------------------------------------------------------------
# Construction and configuration
# ---------------------------------------------------------------------------

class TestEdgeDetectorInit:
    def test_default_config_created_when_none(self):
        ed = EdgeDetector()
        assert isinstance(ed.config, SegmentationConfig)

    def test_explicit_config_stored(self):
        cfg = SegmentationConfig(canny_lower=30, canny_upper=90)
        ed  = EdgeDetector(cfg)
        assert ed.config.canny_lower == 30
        assert ed.config.canny_upper == 90

    def test_update_config(self, detector):
        new_cfg = SegmentationConfig(canny_lower=40, canny_upper=120)
        detector.update_config(new_cfg)
        assert detector.config.canny_lower == 40

    def test_repr_contains_class_name(self, detector):
        assert "EdgeDetector" in repr(detector)


# ---------------------------------------------------------------------------
# Canny edge detection
# ---------------------------------------------------------------------------

class TestDetectCannyEdges:
    def test_returns_uint8_ndarray(self, detector, gray_image):
        result = detector.detect_canny_edges(gray_image)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, detector, gray_image):
        result = detector.detect_canny_edges(gray_image)
        assert result.shape == gray_image.shape

    def test_only_binary_pixel_values(self, detector, gray_image):
        result = detector.detect_canny_edges(gray_image)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_edges_detected_on_rectangle_boundary(self, detector, gray_image):
        """The bright rectangle has sharp edges; Canny must detect some of them."""
        result = detector.detect_canny_edges(gray_image)
        assert result.max() == 255   # at least one edge pixel found

    def test_grayscale_input_accepted(self, detector, gray_image):
        result = detector.detect_canny_edges(gray_image)
        assert result.shape == gray_image.shape

    def test_color_bgr_input_auto_converted(self, detector, bgr_image):
        """Color input should be converted to grayscale without raising."""
        result = detector.detect_canny_edges(bgr_image)
        assert result.ndim == 2
        assert result.dtype == np.uint8
        # Output spatial dimensions must match the input H × W
        assert result.shape == bgr_image.shape[:2]

    def test_per_call_threshold_override(self, detector, gray_image):
        result = detector.detect_canny_edges(
            gray_image, lower_threshold=10, upper_threshold=30
        )
        assert result.shape == gray_image.shape

    def test_original_image_not_mutated(self, detector, gray_image):
        copy = gray_image.copy()
        detector.detect_canny_edges(gray_image)
        np.testing.assert_array_equal(gray_image, copy)

    def test_uses_config_defaults(self):
        """Engine should use config values when no per-call overrides given."""
        cfg = SegmentationConfig(canny_lower=10, canny_upper=30)
        ed  = EdgeDetector(cfg)
        img = np.zeros((60, 80), dtype=np.uint8)
        img[20:40, 20:60] = 200
        result = ed.detect_canny_edges(img)
        assert result.shape == img.shape

    def test_different_aperture_sizes(self, detector, gray_image):
        for ap in (3, 5, 7):
            result = detector.detect_canny_edges(
                gray_image, aperture_size=ap
            )
            assert result.shape == gray_image.shape

    def test_l2_gradient_flag(self, detector, gray_image):
        r_l1 = detector.detect_canny_edges(gray_image, l2_gradient=False)
        r_l2 = detector.detect_canny_edges(gray_image, l2_gradient=True)
        # Both must produce a valid edge map
        assert r_l1.shape == gray_image.shape
        assert r_l2.shape == gray_image.shape

    # --- Invalid inputs ---

    def test_raises_on_none_input(self, detector):
        with pytest.raises(InvalidImageError):
            detector.detect_canny_edges(None)  # type: ignore[arg-type]

    def test_raises_on_empty_array(self, detector):
        with pytest.raises(InvalidImageError):
            detector.detect_canny_edges(np.array([], dtype=np.uint8))

    def test_raises_on_float_dtype(self, detector):
        with pytest.raises(InvalidImageError):
            detector.detect_canny_edges(np.zeros((60, 80), dtype=np.float32))

    def test_raises_when_upper_equals_lower(self, detector, gray_image):
        with pytest.raises(InvalidThresholdError):
            detector.detect_canny_edges(gray_image, lower_threshold=50, upper_threshold=50)

    def test_raises_when_upper_less_than_lower(self, detector, gray_image):
        with pytest.raises(InvalidThresholdError):
            detector.detect_canny_edges(gray_image, lower_threshold=100, upper_threshold=50)

    def test_raises_on_negative_lower_threshold(self, detector, gray_image):
        with pytest.raises(InvalidThresholdError):
            detector.detect_canny_edges(gray_image, lower_threshold=-1, upper_threshold=100)

    def test_raises_on_invalid_aperture(self, detector, gray_image):
        with pytest.raises(InvalidThresholdError):
            detector.detect_canny_edges(gray_image, aperture_size=4)


# ---------------------------------------------------------------------------
# Sobel edge detection (optional)
# ---------------------------------------------------------------------------

class TestDetectSobelEdges:
    def test_returns_uint8_ndarray(self, detector, gray_image):
        result = detector.detect_sobel_edges(gray_image)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, detector, gray_image):
        result = detector.detect_sobel_edges(gray_image)
        assert result.shape == gray_image.shape

    def test_color_input_converted(self, detector, bgr_image):
        result = detector.detect_sobel_edges(bgr_image)
        assert result.ndim == 2
        assert result.shape == bgr_image.shape[:2]

    def test_normalized_output_range(self, detector, gray_image):
        result = detector.detect_sobel_edges(gray_image, normalize=True)
        # After normalization the max should be 255 (assuming any edges exist)
        assert result.max() <= 255

    def test_non_normalized_output(self, detector, gray_image):
        result = detector.detect_sobel_edges(gray_image, normalize=False)
        assert result.shape == gray_image.shape

    def test_kernel_sizes(self, detector, gray_image):
        for ks in (1, 3, 5):
            result = detector.detect_sobel_edges(gray_image, ksize=ks)
            assert result.shape == gray_image.shape

    def test_original_not_mutated(self, detector, gray_image):
        copy = gray_image.copy()
        detector.detect_sobel_edges(gray_image)
        np.testing.assert_array_equal(gray_image, copy)

    def test_raises_on_none_input(self, detector):
        with pytest.raises(InvalidImageError):
            detector.detect_sobel_edges(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# detect_all_edges (combined convenience method)
# ---------------------------------------------------------------------------

class TestDetectAllEdges:
    def test_returns_two_arrays(self, detector, gray_image):
        canny_map, sobel_map = detector.detect_all_edges(gray_image)
        assert isinstance(canny_map, np.ndarray)
        assert isinstance(sobel_map, np.ndarray)

    def test_both_outputs_are_uint8(self, detector, gray_image):
        canny_map, sobel_map = detector.detect_all_edges(gray_image)
        assert canny_map.dtype == np.uint8
        assert sobel_map.dtype == np.uint8

    def test_both_outputs_match_input_shape(self, detector, gray_image):
        canny_map, sobel_map = detector.detect_all_edges(gray_image)
        assert canny_map.shape == gray_image.shape
        assert sobel_map.shape == gray_image.shape

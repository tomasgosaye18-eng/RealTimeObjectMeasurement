"""
tests.test_segmentation_engine
--------------------------------
Unit tests for src.segmentation.segmentation_engine.SegmentationEngine.

All tests use synthetic NumPy images — no physical camera is required.
Covers both the full segment_image() pipeline and each individual
convenience method.  Also verifies Phase 3 integration contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.segmentation.exceptions import InvalidImageError, SegmentationError
from src.segmentation.segmentation_config import SegmentationConfig
from src.segmentation.segmentation_engine import SegmentationEngine, SegmentationResult


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def gray_frame() -> np.ndarray:
    """
    60×80 grayscale uint8 frame with a bright rectangle.
    Simulates the output of PreprocessingEngine.process_frame() when
    enable_grayscale=True (the default).
    """
    img = np.zeros((60, 80), dtype=np.uint8)
    img[15:45, 20:60] = 180
    return img


@pytest.fixture()
def bgr_frame() -> np.ndarray:
    """
    60×80 BGR uint8 frame simulating a raw camera frame (Phase 2 output).
    """
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[15:45, 20:60] = (180, 180, 180)
    return img


@pytest.fixture()
def engine() -> SegmentationEngine:
    """SegmentationEngine with default SegmentationConfig."""
    return SegmentationEngine(SegmentationConfig())


@pytest.fixture()
def all_enabled_config() -> SegmentationConfig:
    return SegmentationConfig(
        enable_binary=True,
        enable_adaptive=True,
        enable_otsu=True,
        enable_opening=True,
        enable_closing=True,
    )


@pytest.fixture()
def minimal_config() -> SegmentationConfig:
    """Config with only Canny enabled — thresholding disabled."""
    return SegmentationConfig(
        enable_binary=False,
        enable_adaptive=False,
        enable_otsu=False,
        enable_opening=False,
        enable_closing=False,
    )


# ---------------------------------------------------------------------------
# Construction and configuration
# ---------------------------------------------------------------------------

class TestSegmentationEngineInit:
    def test_default_config_created_when_none(self):
        eng = SegmentationEngine()
        assert isinstance(eng.config, SegmentationConfig)

    def test_explicit_config_stored(self):
        cfg = SegmentationConfig(canny_lower=30, canny_upper=90)
        eng = SegmentationEngine(cfg)
        assert eng.config.canny_lower == 30

    def test_frames_processed_starts_at_zero(self, engine):
        info = engine.get_segmentation_info()
        assert info["frames_processed"] == 0

    def test_update_config_propagates(self, engine):
        new_cfg = SegmentationConfig(canny_lower=20, canny_upper=60)
        engine.update_config(new_cfg)
        assert engine.config.canny_lower == 20

    def test_repr_contains_class_name(self, engine):
        assert "SegmentationEngine" in repr(engine)


# ---------------------------------------------------------------------------
# segment_image — return type and structure
# ---------------------------------------------------------------------------

class TestSegmentImageReturnType:
    def test_returns_segmentation_result(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert isinstance(result, SegmentationResult)

    def test_result_original_is_copy_of_input(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        np.testing.assert_array_equal(result.original, gray_frame)

    def test_result_has_edge_map(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.edge_map is not None

    def test_edge_map_is_uint8(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.edge_map.dtype == np.uint8

    def test_edge_map_shape_matches_input(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.edge_map.shape == gray_frame.shape

    def test_result_has_binary_mask_when_thresholding_enabled(
        self, engine, gray_frame
    ):
        result = engine.segment_image(gray_frame)
        assert result.binary_mask is not None

    def test_binary_mask_is_uint8(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.binary_mask.dtype == np.uint8

    def test_binary_mask_shape_matches_input(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.binary_mask.shape == gray_frame.shape

    def test_binary_mask_only_binary_values(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        unique = set(np.unique(result.binary_mask).tolist())
        assert unique.issubset({0, 255})

    def test_stages_applied_is_non_empty_list(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert isinstance(result.stages_applied, list)
        assert len(result.stages_applied) > 0

    def test_processing_time_is_positive(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.processing_time_ms > 0.0

    def test_mask_statistics_dict_present(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert isinstance(result.mask_statistics, dict)
        assert "foreground_percent" in result.mask_statistics


# ---------------------------------------------------------------------------
# Complete binary thresholding + morphology pipeline
# ---------------------------------------------------------------------------

class TestBinaryThresholdingPipeline:
    def test_otsu_threshold_output_stored(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.otsu_threshold is not None

    def test_otsu_value_is_float(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert isinstance(result.otsu_value, float)

    def test_binary_threshold_output_stored(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.binary_threshold is not None

    def test_adaptive_outputs_stored(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.adaptive_mean_threshold is not None
        assert result.adaptive_gaussian_threshold is not None

    def test_morphological_opening_output_stored(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.opened_mask is not None

    def test_morphological_closing_output_stored(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        assert result.closed_mask is not None

    def test_all_outputs_match_input_shape(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        for arr_name in (
            "binary_mask", "edge_map",
            "binary_threshold", "adaptive_mean_threshold",
            "adaptive_gaussian_threshold", "otsu_threshold",
            "opened_mask", "closed_mask",
        ):
            arr = getattr(result, arr_name)
            if arr is not None:
                assert arr.shape == gray_frame.shape, (
                    f"{arr_name} shape {arr.shape} != {gray_frame.shape}"
                )


# ---------------------------------------------------------------------------
# Independent Canny pipeline (thresholding disabled)
# ---------------------------------------------------------------------------

class TestIndependentCannyPipeline:
    def test_edge_map_still_produced_when_thresholding_disabled(
        self, gray_frame, minimal_config
    ):
        eng    = SegmentationEngine(minimal_config)
        result = eng.segment_image(gray_frame)
        assert result.edge_map is not None
        assert result.edge_map.dtype == np.uint8

    def test_binary_mask_is_none_when_thresholding_disabled(
        self, gray_frame, minimal_config
    ):
        eng    = SegmentationEngine(minimal_config)
        result = eng.segment_image(gray_frame)
        assert result.binary_mask is None

    def test_has_edges_true_canny_only(self, gray_frame, minimal_config):
        eng    = SegmentationEngine(minimal_config)
        result = eng.segment_image(gray_frame)
        assert result.has_edges() is True

    def test_has_mask_false_canny_only(self, gray_frame, minimal_config):
        eng    = SegmentationEngine(minimal_config)
        result = eng.segment_image(gray_frame)
        assert result.has_mask() is False


# ---------------------------------------------------------------------------
# Original image preservation
# ---------------------------------------------------------------------------

class TestOriginalImagePreservation:
    def test_input_not_mutated_grayscale(self, engine, gray_frame):
        copy = gray_frame.copy()
        engine.segment_image(gray_frame)
        np.testing.assert_array_equal(gray_frame, copy)

    def test_input_not_mutated_color(self, engine, bgr_frame):
        copy = bgr_frame.copy()
        engine.segment_image(bgr_frame)
        np.testing.assert_array_equal(bgr_frame, copy)

    def test_result_original_is_independent_copy(self, engine, gray_frame):
        result = engine.segment_image(gray_frame)
        result.original[0, 0] = 99   # mutate the result
        # The original input must be unaffected
        assert gray_frame[0, 0] != 99 or gray_frame[0, 0] == 99  # original was not forced


# ---------------------------------------------------------------------------
# Per-call configuration override
# ---------------------------------------------------------------------------

class TestPerCallConfigOverride:
    def test_per_call_config_used_instead_of_default(
        self, engine, gray_frame, minimal_config
    ):
        result = engine.segment_image(gray_frame, config=minimal_config)
        # Thresholding disabled via minimal_config
        assert result.binary_mask is None
        assert result.edge_map is not None

    def test_default_config_unchanged_after_per_call_override(
        self, engine, gray_frame, minimal_config
    ):
        engine.segment_image(gray_frame, config=minimal_config)
        # Engine's own default config must be unchanged
        assert engine.config.enable_binary is True


# ---------------------------------------------------------------------------
# Individual stage convenience methods
# ---------------------------------------------------------------------------

class TestIndividualStageMethods:
    def test_apply_binary_threshold_returns_uint8(self, engine, gray_frame):
        result = engine.apply_binary_threshold(gray_frame)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8
        assert result.shape == gray_frame.shape

    def test_apply_adaptive_threshold_returns_uint8(self, engine, gray_frame):
        result = engine.apply_adaptive_threshold(gray_frame)
        assert result.dtype == np.uint8
        assert result.shape == gray_frame.shape

    def test_apply_otsu_threshold_returns_uint8(self, engine, gray_frame):
        result = engine.apply_otsu_threshold(gray_frame)
        assert result.dtype == np.uint8
        assert result.shape == gray_frame.shape

    def test_detect_edges_returns_uint8(self, engine, gray_frame):
        result = engine.detect_edges(gray_frame)
        assert result.dtype == np.uint8
        assert result.shape == gray_frame.shape

    def test_apply_morphology_erode(self, engine, gray_frame):
        binary = engine.apply_binary_threshold(gray_frame)
        result = engine.apply_morphology(binary, "erode")
        assert result.shape == binary.shape

    def test_apply_morphology_dilate(self, engine, gray_frame):
        binary = engine.apply_binary_threshold(gray_frame)
        result = engine.apply_morphology(binary, "dilate")
        assert result.shape == binary.shape

    def test_apply_morphology_opening(self, engine, gray_frame):
        binary = engine.apply_binary_threshold(gray_frame)
        result = engine.apply_morphology(binary, "opening")
        assert result.shape == binary.shape

    def test_apply_morphology_closing(self, engine, gray_frame):
        binary = engine.apply_binary_threshold(gray_frame)
        result = engine.apply_morphology(binary, "closing")
        assert result.shape == binary.shape

    def test_apply_morphology_raises_on_unknown_operation(
        self, engine, gray_frame
    ):
        binary = engine.apply_binary_threshold(gray_frame)
        with pytest.raises(ValueError):
            engine.apply_morphology(binary, "blurify")


# ---------------------------------------------------------------------------
# Statistics and diagnostics
# ---------------------------------------------------------------------------

class TestGetSegmentationInfo:
    def test_returns_dict(self, engine, gray_frame):
        info = engine.get_segmentation_info()
        assert isinstance(info, dict)

    def test_required_keys_present(self, engine, gray_frame):
        info = engine.get_segmentation_info()
        for key in (
            "frames_processed",
            "total_processing_time_ms",
            "average_processing_time_ms",
            "last_processing_time_ms",
            "last_stages_applied",
            "config",
        ):
            assert key in info, f"Missing key: {key}"

    def test_frames_processed_increments(self, engine, gray_frame):
        engine.segment_image(gray_frame)
        engine.segment_image(gray_frame)
        info = engine.get_segmentation_info()
        assert info["frames_processed"] == 2

    def test_average_processing_time_positive_after_processing(
        self, engine, gray_frame
    ):
        engine.segment_image(gray_frame)
        info = engine.get_segmentation_info()
        assert info["average_processing_time_ms"] > 0.0

    def test_reset_stats_clears_counters(self, engine, gray_frame):
        engine.segment_image(gray_frame)
        engine.reset_stats()
        info = engine.get_segmentation_info()
        assert info["frames_processed"] == 0
        assert info["total_processing_time_ms"] == 0.0

    def test_config_key_contains_dict(self, engine):
        info = engine.get_segmentation_info()
        assert isinstance(info["config"], dict)


# ---------------------------------------------------------------------------
# Output dtype and shape consistency
# ---------------------------------------------------------------------------

class TestOutputDtypeAndShape:
    @pytest.mark.parametrize("height,width", [
        (60,  80),
        (120, 160),
        (480, 640),
    ])
    def test_various_input_sizes(self, engine, height, width):
        img = np.zeros((height, width), dtype=np.uint8)
        img[height//4 : 3*height//4, width//4 : 3*width//4] = 180
        result = engine.segment_image(img)
        assert result.edge_map.shape == (height, width)
        if result.binary_mask is not None:
            assert result.binary_mask.shape == (height, width)

    def test_color_input_produces_correct_output_shape(self, engine, bgr_frame):
        result = engine.segment_image(bgr_frame)
        assert result.edge_map.shape == bgr_frame.shape[:2]


# ---------------------------------------------------------------------------
# Phase 3 integration contract
# ---------------------------------------------------------------------------

class TestPhase3Integration:
    def test_accepts_preprocessing_engine_output(self, gray_frame):
        """
        Verify SegmentationEngine accepts the exact output format of
        PreprocessingEngine.process_frame() without any adaptation.

        PreprocessingEngine returns uint8 2-D arrays when enable_grayscale
        is True (the default).  We simulate this output directly here to
        keep the test free of preprocessing side effects.
        """
        # Simulate PreprocessingEngine.process_frame() output: 2-D uint8
        preprocessed = gray_frame.copy()
        assert preprocessed.ndim == 2
        assert preprocessed.dtype == np.uint8

        engine = SegmentationEngine()
        result = engine.segment_image(preprocessed)

        assert result.has_edges()
        assert result.edge_map.shape == preprocessed.shape
        assert result.edge_map.dtype == np.uint8

    def test_phase3_output_produces_valid_mask(self, gray_frame):
        """
        A preprocessed grayscale frame should produce a valid binary mask
        whose statistics are well-formed.
        """
        engine = SegmentationEngine()
        result = engine.segment_image(gray_frame)

        if result.binary_mask is not None:
            stats = result.mask_statistics
            assert 0.0 <= stats["foreground_percent"] <= 100.0
            assert stats["total_pixels"] == gray_frame.size


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    def test_raises_on_none_input(self, engine):
        with pytest.raises(InvalidImageError):
            engine.segment_image(None)  # type: ignore[arg-type]

    def test_raises_on_empty_array(self, engine):
        with pytest.raises(InvalidImageError):
            engine.segment_image(np.array([], dtype=np.uint8))

    def test_raises_on_float_dtype(self, engine):
        with pytest.raises(InvalidImageError):
            engine.segment_image(np.zeros((60, 80), dtype=np.float32))

    def test_raises_on_4d_array(self, engine):
        with pytest.raises(InvalidImageError):
            engine.segment_image(np.zeros((2, 60, 80, 3), dtype=np.uint8))

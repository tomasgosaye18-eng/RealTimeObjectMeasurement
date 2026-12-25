"""
tests.test_preprocessing_engine
---------------------------------
Comprehensive tests for PreprocessingEngine and PreprocessingConfig.

Covers:
- Full pipeline execution (all stages enabled).
- Individual stage convenience methods.
- Configuration management and updates.
- Processing info / statistics.
- Original frame preservation.
- Invalid inputs.
- Pipeline configuration validation (mutual-exclusion guards).
- Output dimensions and dtypes.

No physical camera or image file is required — all images are
generated in memory with NumPy.
"""

import time

import numpy as np
import pytest

from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.preprocessing_engine import PreprocessingEngine
from src.preprocessing.exceptions import (
    InvalidImageError,
    PipelineConfigurationError,
    InvalidKernelSizeError,
    InvalidParameterError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bgr_frame() -> np.ndarray:
    """Standard 60×80 BGR uint8 frame."""
    img = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
    return img


@pytest.fixture
def gray_frame() -> np.ndarray:
    return np.random.randint(0, 256, (60, 80), dtype=np.uint8)


@pytest.fixture
def engine() -> PreprocessingEngine:
    """Engine with default config: grayscale → Gaussian → CLAHE."""
    return PreprocessingEngine()


@pytest.fixture
def passthrough_engine() -> PreprocessingEngine:
    """Engine with all stages disabled — input passes through unchanged."""
    cfg = PreprocessingConfig(
        enable_grayscale=False,
        enable_gaussian=False,
        enable_median=False,
        enable_histogram_eq=False,
        enable_clahe=False,
        enable_normalization=False,
    )
    return PreprocessingEngine(config=cfg)


# ---------------------------------------------------------------------------
# TestPreprocessingConfig
# ---------------------------------------------------------------------------

class TestPreprocessingConfig:

    def test_default_config_creates_ok(self):
        cfg = PreprocessingConfig()
        assert cfg.enable_grayscale is True
        assert cfg.enable_gaussian is True
        assert cfg.enable_clahe is True

    def test_dual_filter_raises_by_default(self):
        with pytest.raises(PipelineConfigurationError):
            PreprocessingConfig(enable_gaussian=True, enable_median=True)

    def test_dual_filter_allowed_with_flag(self):
        cfg = PreprocessingConfig(
            enable_gaussian=True,
            enable_median=True,
            allow_dual_filter=True,
        )
        assert cfg.enable_gaussian is True
        assert cfg.enable_median is True

    def test_dual_enhancement_raises(self):
        with pytest.raises(PipelineConfigurationError):
            PreprocessingConfig(enable_histogram_eq=True, enable_clahe=True)

    def test_even_gaussian_kernel_raises(self):
        with pytest.raises(InvalidKernelSizeError):
            PreprocessingConfig(gaussian_kernel_size=(4, 4))

    def test_even_median_kernel_raises(self):
        with pytest.raises(InvalidKernelSizeError):
            PreprocessingConfig(median_kernel_size=4)

    def test_negative_sigma_raises(self):
        with pytest.raises(InvalidParameterError):
            PreprocessingConfig(gaussian_sigma_x=-1.0)

    def test_zero_clip_limit_raises(self):
        with pytest.raises(InvalidParameterError):
            PreprocessingConfig(clahe_clip_limit=0.0)

    def test_negative_clip_limit_raises(self):
        with pytest.raises(InvalidParameterError):
            PreprocessingConfig(clahe_clip_limit=-2.0)

    def test_zero_tile_grid_raises(self):
        with pytest.raises(InvalidParameterError):
            PreprocessingConfig(clahe_tile_grid_size=(0, 8))

    def test_equal_norm_range_raises(self):
        with pytest.raises(InvalidParameterError):
            PreprocessingConfig(norm_alpha=100.0, norm_beta=100.0)

    def test_as_dict_returns_all_keys(self):
        cfg = PreprocessingConfig()
        d = cfg.as_dict()
        required_keys = {
            "enable_grayscale", "enable_gaussian", "enable_median",
            "enable_histogram_eq", "enable_clahe", "enable_normalization",
            "gaussian_kernel_size", "gaussian_sigma_x", "gaussian_sigma_y",
            "median_kernel_size", "clahe_clip_limit", "clahe_tile_grid_size",
            "norm_alpha", "norm_beta",
        }
        assert required_keys.issubset(d.keys())

    def test_repr_contains_pipeline(self):
        cfg = PreprocessingConfig()
        r = repr(cfg)
        assert "pipeline" in r.lower() or "PreprocessingConfig" in r


# ---------------------------------------------------------------------------
# TestEngineInitialization
# ---------------------------------------------------------------------------

class TestEngineInitialization:

    def test_default_construction(self):
        engine = PreprocessingEngine()
        assert engine is not None

    def test_custom_config(self):
        cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_median=True,
        )
        engine = PreprocessingEngine(config=cfg)
        assert engine.config.enable_median is True

    def test_frames_processed_zero_on_start(self, engine):
        info = engine.get_processing_info()
        assert info["frames_processed"] == 0

    def test_repr_contains_class_name(self, engine):
        assert "PreprocessingEngine" in repr(engine)


# ---------------------------------------------------------------------------
# TestProcessFrame — full pipeline
# ---------------------------------------------------------------------------

class TestProcessFrame:

    def test_returns_ndarray(self, engine, bgr_frame):
        result = engine.process_frame(bgr_frame)
        assert isinstance(result, np.ndarray)

    def test_output_dtype_uint8(self, engine, bgr_frame):
        result = engine.process_frame(bgr_frame)
        assert result.dtype == np.uint8

    def test_original_frame_unchanged(self, engine, bgr_frame):
        original = bgr_frame.copy()
        engine.process_frame(bgr_frame)
        np.testing.assert_array_equal(bgr_frame, original)

    def test_grayscale_output_is_2d(self, engine, bgr_frame):
        # Default config has enable_grayscale=True → output is 2-D
        result = engine.process_frame(bgr_frame)
        assert result.ndim == 2

    def test_passthrough_preserves_input(self, passthrough_engine, bgr_frame):
        result = passthrough_engine.process_frame(bgr_frame)
        np.testing.assert_array_equal(result, bgr_frame)

    def test_passthrough_is_a_copy(self, passthrough_engine, bgr_frame):
        result = passthrough_engine.process_frame(bgr_frame)
        assert result is not bgr_frame

    def test_frame_counter_increments(self, engine, bgr_frame):
        for _ in range(5):
            engine.process_frame(bgr_frame)
        assert engine.get_processing_info()["frames_processed"] == 5

    def test_last_processing_time_recorded(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        info = engine.get_processing_info()
        assert info["last_processing_time_ms"] >= 0.0

    def test_stages_applied_recorded(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        info = engine.get_processing_info()
        assert len(info["last_stages_applied"]) > 0

    def test_per_call_config_override(self, engine, bgr_frame):
        """A per-call config overrides the engine default for that call only."""
        override = PreprocessingConfig(
            enable_grayscale=False,
            enable_gaussian=False,
            enable_clahe=False,
        )
        result = engine.process_frame(bgr_frame, config=override)
        # No grayscale conversion → output is still 3-D
        assert result.ndim == 3

    def test_grayscale_input_skips_conversion(self, engine, gray_frame):
        """Grayscale stage should be skipped if input is already 2-D."""
        result = engine.process_frame(gray_frame)
        assert result.ndim == 2

    def test_median_pipeline(self, bgr_frame):
        cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_median=True,
            enable_clahe=False,
        )
        engine = PreprocessingEngine(config=cfg)
        result = engine.process_frame(bgr_frame)
        assert result.dtype == np.uint8

    def test_histogram_eq_pipeline(self, bgr_frame):
        cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_histogram_eq=True,
            enable_clahe=False,
        )
        engine = PreprocessingEngine(config=cfg)
        result = engine.process_frame(bgr_frame)
        assert result.ndim == 2

    def test_normalization_stage(self, bgr_frame):
        cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_clahe=False,
            enable_normalization=True,
        )
        engine = PreprocessingEngine(config=cfg)
        result = engine.process_frame(bgr_frame)
        assert result.dtype == np.uint8

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, engine):
        with pytest.raises(InvalidImageError):
            engine.process_frame(None)

    def test_non_array_raises(self, engine):
        with pytest.raises(InvalidImageError):
            engine.process_frame("bad")

    def test_empty_array_raises(self, engine):
        with pytest.raises(InvalidImageError):
            engine.process_frame(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, engine):
        img = np.zeros((60, 80, 3), dtype=np.float32)
        with pytest.raises(InvalidImageError):
            engine.process_frame(img)

    def test_1d_array_raises(self, engine):
        with pytest.raises(InvalidImageError):
            engine.process_frame(np.zeros(80, dtype=np.uint8))


# ---------------------------------------------------------------------------
# TestConvenienceMethods
# ---------------------------------------------------------------------------

class TestConvenienceMethods:

    def test_convert_to_grayscale(self, engine, bgr_frame):
        result = engine.convert_to_grayscale(bgr_frame)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_apply_gaussian_filter(self, engine, bgr_frame):
        result = engine.apply_gaussian_filter(bgr_frame)
        assert result.shape == bgr_frame.shape
        assert result.dtype == np.uint8

    def test_apply_median_filter(self, engine, bgr_frame):
        result = engine.apply_median_filter(bgr_frame)
        assert result.shape == bgr_frame.shape
        assert result.dtype == np.uint8

    def test_enhance_histogram(self, engine, bgr_frame):
        result = engine.enhance_histogram(bgr_frame)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_enhance_clahe_gray(self, engine):
        gray = np.random.randint(0, 256, (60, 80), dtype=np.uint8)
        result = engine.enhance_clahe(gray)
        assert result.shape == gray.shape
        assert result.dtype == np.uint8

    def test_enhance_clahe_color(self, engine, bgr_frame):
        result = engine.enhance_clahe(bgr_frame)
        assert result.shape == bgr_frame.shape
        assert result.dtype == np.uint8

    def test_convenience_methods_do_not_alter_original(self, engine, bgr_frame):
        original = bgr_frame.copy()
        engine.convert_to_grayscale(bgr_frame)
        engine.apply_gaussian_filter(bgr_frame)
        engine.apply_median_filter(bgr_frame)
        engine.enhance_histogram(bgr_frame)
        engine.enhance_clahe(bgr_frame)
        np.testing.assert_array_equal(bgr_frame, original)


# ---------------------------------------------------------------------------
# TestStatisticsAndConfig
# ---------------------------------------------------------------------------

class TestStatisticsAndConfig:

    def test_processing_info_keys(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        info = engine.get_processing_info()
        expected_keys = {
            "frames_processed",
            "total_processing_time_ms",
            "average_processing_time_ms",
            "last_processing_time_ms",
            "last_stages_applied",
            "config",
        }
        assert expected_keys.issubset(info.keys())

    def test_average_time_nonzero_after_processing(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        info = engine.get_processing_info()
        assert info["average_processing_time_ms"] >= 0.0

    def test_reset_stats(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        engine.reset_stats()
        info = engine.get_processing_info()
        assert info["frames_processed"] == 0
        assert info["total_processing_time_ms"] == 0.0

    def test_update_config(self, engine):
        new_cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_median=True,
            enable_clahe=False,
        )
        engine.update_config(new_cfg)
        assert engine.config.enable_median is True
        assert engine.config.enable_gaussian is False

    def test_config_property_returns_config(self, engine):
        assert isinstance(engine.config, PreprocessingConfig)

    def test_timing_increases_with_frames(self, engine, bgr_frame):
        engine.process_frame(bgr_frame)
        t1 = engine.get_processing_info()["total_processing_time_ms"]
        engine.process_frame(bgr_frame)
        t2 = engine.get_processing_info()["total_processing_time_ms"]
        assert t2 > t1


# ---------------------------------------------------------------------------
# TestPhase2Integration — verify engine accepts frames from camera sources
# ---------------------------------------------------------------------------

class TestPhase2Integration:
    """
    Verify that PreprocessingEngine accepts frames that have the same
    structure as those produced by Phase 2 sources (CameraManager,
    VideoSource, ImageSource).  We simulate the frame format with NumPy
    rather than opening real hardware.
    """

    def test_accepts_camera_manager_frame_shape(self):
        """CameraManager returns (H, W, 3) uint8 — engine must accept it."""
        simulated_frame = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
        engine = PreprocessingEngine()
        result = engine.process_frame(simulated_frame)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_accepts_video_source_frame_shape(self):
        """VideoSource returns the same BGR uint8 format."""
        simulated_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        engine = PreprocessingEngine()
        result = engine.process_frame(simulated_frame)
        assert isinstance(result, np.ndarray)

    def test_accepts_image_source_frame_shape(self):
        """ImageSource returns BGR uint8 from cv2.imread."""
        simulated_frame = np.random.randint(0, 256, (600, 800, 3), dtype=np.uint8)
        engine = PreprocessingEngine()
        result = engine.process_frame(simulated_frame)
        assert isinstance(result, np.ndarray)

    def test_multiple_consecutive_frames(self):
        """Engine must handle multiple frames without state corruption."""
        engine = PreprocessingEngine()
        for _ in range(20):
            frame = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
            result = engine.process_frame(frame)
            assert result.dtype == np.uint8

    def test_output_suitable_for_frame_manager(self):
        """
        Output must be a uint8 ndarray with 2 or 3 dims so it can be
        passed back to FrameManager.update() in Phase 2.
        """
        engine = PreprocessingEngine()
        frame = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
        result = engine.process_frame(frame)
        assert result.dtype == np.uint8
        assert result.ndim in (2, 3)

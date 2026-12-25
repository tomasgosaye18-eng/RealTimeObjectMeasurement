"""
preprocessing subpackage
------------------------
Phase 3: Image Preprocessing and Enhancement Engine.

Provides a configurable pipeline that accepts raw frames from the camera
module (Phase 2) and improves their quality before segmentation and
detection (Phase 4+).

Supported techniques
--------------------
- Color space conversion (BGR ↔ RGB, BGR/RGB → Grayscale, Gray → BGR)
- Gaussian blur (noise reduction)
- Median blur (impulse-noise removal)
- Histogram equalisation (global contrast improvement)
- CLAHE (adaptive contrast enhancement)
- Min-max image normalisation

Public API
----------
The recommended entry point for most callers is ``PreprocessingEngine``,
which coordinates the full pipeline.  The individual processor classes
(``ColorConverter``, ``NoiseReducer``, ``ContrastEnhancer``,
``ImageNormalizer``) are also exported for callers that need fine-grained
control.

Example
-------
    from src.preprocessing import PreprocessingEngine, PreprocessingConfig

    engine = PreprocessingEngine()
    processed = engine.process_frame(bgr_frame)

    # Custom pipeline
    cfg = PreprocessingConfig(
        enable_gaussian=False,
        enable_median=True,
        enable_clahe=True,
        clahe_clip_limit=3.0,
    )
    engine = PreprocessingEngine(config=cfg)
    processed = engine.process_frame(bgr_frame)
"""

from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.exceptions import (
    PreprocessingError,
    InvalidImageError,
    InvalidKernelSizeError,
    InvalidParameterError,
    ColorConversionError,
    NormalizationError,
    PipelineConfigurationError,
)
from src.preprocessing.color_converter import ColorConverter
from src.preprocessing.noise_reduction import NoiseReducer
from src.preprocessing.contrast_enhancement import ContrastEnhancer
from src.preprocessing.image_normalizer import ImageNormalizer
from src.preprocessing.preprocessing_engine import PreprocessingEngine

__all__ = [
    # Configuration
    "PreprocessingConfig",
    # Exceptions
    "PreprocessingError",
    "InvalidImageError",
    "InvalidKernelSizeError",
    "InvalidParameterError",
    "ColorConversionError",
    "NormalizationError",
    "PipelineConfigurationError",
    # Processing components
    "ColorConverter",
    "NoiseReducer",
    "ContrastEnhancer",
    "ImageNormalizer",
    # Engine
    "PreprocessingEngine",
]

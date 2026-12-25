"""
detection.detection_pipeline
-----------------------------
Integration layer wiring Phases 2-5 into one processing flow.

DetectionPipeline owns one instance of each engine (Phase 3
preprocessing, Phase 4 segmentation, Phase 5 detection) and routes a
single BGR frame from acquisition to annotated output:

    Camera / Image / Video Input           (Phase 2 - caller supplies)
        â”‚
        â–¼
    PreprocessingEngine.process_frame      (Phase 3)
        â”‚
        â–¼
    SegmentationEngine.segment_image       (Phase 4)
        â”‚
        â–¼
    ContourDetector.detect(binary_mask)     (Phase 5)
        â”‚
        â–¼
    DetectionVisualizer.draw               (annotated output)

The pipeline never duplicates preprocessing or segmentation logic -
it only coordinates the existing phase engines.  It can also run the
detector on a saved binary mask alone, which is the recommended way
to test Phase 5 independently of Phases 2-4.

Usage
-----
    from src.detection.detection_pipeline import DetectionPipeline

    pipeline = DetectionPipeline()
    det_result, seg_result = pipeline.process_frame(bgr_frame)
    annotated = pipeline.annotate(bgr_frame, det_result)

    # Independent testing on a saved mask:
    det_result = pipeline.process_mask(mask_array)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.detection.contour_detector import ContourDetector
from src.detection.detection_config import DetectionConfig
from src.detection.detection_result import DetectionResult
from src.detection.detection_visualizer import DetectionVisualizer
from src.detection.exceptions import DetectionError, InvalidMaskError
from src.preprocessing import PreprocessingConfig, PreprocessingEngine
from src.segmentation import (
    SegmentationConfig,
    SegmentationEngine,
    SegmentationResult,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Live-preview window title
_WINDOW_TITLE: str = "Phase 5 - Contour Detection (q to quit)"


# ---------------------------------------------------------------------------
# DetectionPipeline
# ---------------------------------------------------------------------------

class DetectionPipeline:
    """
    Coordinate the Phase 3 â†’ Phase 4 â†’ Phase 5 flow on single frames.

    Parameters
    ----------
    detection_config:
        Configuration for the contour-detection stage.
    segmentation_config:
        Configuration for the segmentation stage.  Defaults to a
        configuration with only Otsu + binary thresholding and
        morphological cleanup enabled (adaptive thresholding tends to
        fragment object masks for contour detection).
    preprocessing_config:
        Configuration for the preprocessing stage.

    Attributes
    ----------
    _preprocessing : PreprocessingEngine
        Phase 3 engine.
    _segmentation : SegmentationEngine
        Phase 4 engine.
    _detector : ContourDetector
        Phase 5 engine.
    _visualizer : DetectionVisualizer
        Annotated-output renderer.
    _frames_processed : int
        Total ``process_frame`` calls.
    """

    def __init__(
        self,
        detection_config: Optional[DetectionConfig] = None,
        segmentation_config: Optional[SegmentationConfig] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
    ) -> None:
        # Default segmentation config tuned for contour detection:
        # Otsu + binary, no adaptive (adaptive fragments blobs).
        self._segmentation_config: SegmentationConfig = (
            segmentation_config
            or SegmentationConfig(enable_adaptive=False)
        )
        self._preprocessing: PreprocessingEngine = PreprocessingEngine(
            preprocessing_config
        )
        self._segmentation: SegmentationEngine = SegmentationEngine(
            self._segmentation_config
        )
        self._detector: ContourDetector = ContourDetector(detection_config)
        self._visualizer: DetectionVisualizer = DetectionVisualizer(
            detection_config
        )
        self._frames_processed: int = 0

        logger.info("DetectionPipeline initialised (Phases 3-4-5 wired).")

    # ------------------------------------------------------------------
    # Public API - frame pipeline
    # ------------------------------------------------------------------

    def process_frame(
        self, bgr_frame: np.ndarray
    ) -> Tuple[DetectionResult, SegmentationResult]:
        """
        Run one BGR frame through preprocessing, segmentation, and
        contour detection.

        Parameters
        ----------
        bgr_frame:
            Colour (or grayscale) uint8 frame from any Phase 2 source.

        Returns
        -------
        tuple[DetectionResult, SegmentationResult]
            Detection outcome first, the underlying segmentation
            result second (for mask inspection / debugging).

        Raises
        ------
        DetectionError
            If segmentation produced no binary mask.
        """
        enhanced = self._preprocessing.process_frame(bgr_frame)
        seg_result = self._segmentation.segment_image(enhanced)

        if seg_result.binary_mask is None:
            raise DetectionError(
                "Segmentation produced no binary mask - cannot run "
                "contour detection."
            )

        det_result = self._detector.detect(seg_result.binary_mask)
        self._frames_processed += 1
        return det_result, seg_result

    def process_mask(self, binary_mask: np.ndarray) -> DetectionResult:
        """
        Run the detector directly on a binary mask.

        This is the independent Phase 5 entry point - no preprocessing
        or segmentation is executed.

        Parameters
        ----------
        binary_mask:
            2-D uint8 binary mask (0/255 or 0/1 valued).

        Returns
        -------
        DetectionResult
            Detection outcome.
        """
        normalised = self.normalise_mask(binary_mask)
        return self._detector.detect(normalised)

    @staticmethod
    def normalise_mask(mask: np.ndarray) -> np.ndarray:
        """
        Convert a loosely-binary mask (values 0/1 or 0/255) into a
        strict 0/255 uint8 mask without modifying the input.

        Raises
        ------
        InvalidMaskError
            If the mask is not 2-D uint8 or is empty.
        """
        if mask is None or not isinstance(mask, np.ndarray):
            raise InvalidMaskError(
                f"Mask must be a numpy.ndarray, got "
                f"{type(mask).__name__}."
            )
        if mask.ndim != 2 or mask.size == 0 or mask.dtype != np.uint8:
            raise InvalidMaskError(
                f"Mask must be a non-empty 2-D uint8 array, got "
                f"shape={mask.shape}, dtype={mask.dtype}."
            )

        unique = np.unique(mask)
        if set(int(v) for v in unique) <= {0, 255}:
            return mask
        if set(int(v) for v in unique) <= {0, 1}:
            return (mask.astype(np.uint8) * 255)
        # Any other content: threshold at mid-range
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return binary

    def annotate(
        self,
        frame: np.ndarray,
        det_result: DetectionResult,
    ) -> np.ndarray:
        """
        Render the detection result onto a copy of *frame*.

        Returns a new BGR image; *frame* is never modified.
        """
        return self._visualizer.draw(frame, det_result)

    # ------------------------------------------------------------------
    # Engine access
    # ------------------------------------------------------------------

    @property
    def detector(self) -> ContourDetector:
        """The Phase 5 detection engine."""
        return self._detector

    @property
    def visualizer(self) -> DetectionVisualizer:
        """The detection visualizer."""
        return self._visualizer

    def get_info(self) -> dict:
        """Return combined runtime statistics."""
        return {
            "frames_processed": self._frames_processed,
            "detection": self._detector.get_detection_info(),
        }

    # ------------------------------------------------------------------
    # File-based runners
    # ------------------------------------------------------------------

    def run_image(
        self,
        image_path: str,
        show: bool = True,
        save: bool = True,
    ) -> DetectionResult:
        """
        Run the full pipeline on a saved colour image file.

        Loads the image (Phase 2 ``ImageSource`` conventions), runs
        Phases 3-5, optionally displays and saves the annotated
        output to ``results/images/``.

        Returns
        -------
        DetectionResult
            Detection outcome for the image.
        """
        frame = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if frame is None:
            raise DetectionError(
                f"Could not read image file '{image_path}'."
            )

        det_result, _ = self.process_frame(frame)

        annotated = self.annotate(frame, det_result)
        if save:
            out_name = f"detection_{Path(image_path).stem}.png"
            self._visualizer.save(annotated, out_name)

        if show:
            cv2.imshow(_WINDOW_TITLE, annotated)
            logger.info("Press any key to close the preview window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        self._log_objects(det_result)
        return det_result

    def run_mask(
        self,
        mask_path: str,
        show: bool = True,
        save: bool = True,
    ) -> DetectionResult:
        """
        Run detection on a saved binary mask file.

        This is the independent Phase 5 runner: the mask is loaded,
        normalised to 0/255, and passed straight to
        ``ContourDetector.detect``.

        Returns
        -------
        DetectionResult
            Detection outcome for the mask.
        """
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise DetectionError(
                f"Could not read mask file '{mask_path}'."
            )
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)

        det_result = self.process_mask(mask)

        # Build a BGR rendering of the mask for annotation
        mask_bgr = cv2.cvtColor(
            self.normalise_mask(mask), cv2.COLOR_GRAY2BGR
        )
        annotated = self.annotate(mask_bgr, det_result)
        if save:
            out_name = f"detection_mask_{Path(mask_path).stem}.png"
            self._visualizer.save(annotated, out_name)

        if show:
            cv2.imshow(_WINDOW_TITLE, annotated)
            logger.info("Press any key to close the preview window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        self._log_objects(det_result)
        return det_result

    def run_live(
        self,
        source,
        window_title: str = _WINDOW_TITLE,
    ) -> None:
        """
        Run the pipeline live on any source exposing
        ``read_frame() -> BGR ndarray or None`` (CameraManager,
        VideoSource).

        Press ``q`` or ESC to stop.
        """
        cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
        frame_index = 0
        fps = 30.0
        try:
            while True:
                t0 = time.perf_counter()
                frame = source.read_frame()
                if frame is None:
                    logger.info("Source exhausted - stopping live loop.")
                    break

                try:
                    det_result, _ = self.process_frame(frame)
                except DetectionError as exc:
                    logger.warning("Frame skipped: %s", exc)
                    continue

                annotated = self.annotate(frame, det_result)

                # Rolling FPS indicator (annotation only - not a
                # detection property).
                cv2.putText(
                    annotated,
                    f"{fps:4.1f} FPS",
                    (annotated.shape[1] - 90, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_title, annotated)

                frame_index += 1
                dt = time.perf_counter() - t0
                fps = (0.9 * fps) + (0.1 / max(dt, 1e-6))

                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    logger.info("Live detection stopped by user.")
                    break
        finally:
            cv2.destroyAllWindows()
        logger.info("Live detection finished after %d frames.", frame_index)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _log_objects(self, result: DetectionResult) -> None:
        """Print a per-object property summary to the log/terminal."""
        logger.info("%s", result.status.message)
        for obj in result.objects:
            logger.info(
                "  Object %d: bbox=(%d, %d, %d, %d) px, "
                "contour_area=%.0f px, perimeter=%.0f px, "
                "aspect=%.2f, solidity=%.2f",
                obj.object_id,
                obj.bbox.x, obj.bbox.y, obj.bbox.width, obj.bbox.height,
                obj.contour_area, obj.perimeter,
                obj.aspect_ratio, obj.solidity,
            )

    def __repr__(self) -> str:
        return (
            f"DetectionPipeline(frames_processed={self._frames_processed})"
        )

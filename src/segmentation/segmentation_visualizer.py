"""
segmentation.segmentation_visualizer
--------------------------------------
Development visualization utility for the segmentation pipeline.

SegmentationVisualizer renders side-by-side comparisons of every
segmentation stage so engineers can tune parameters visually and verify
that the pipeline produces sensible results on new image types.

Two visualization back-ends are provided:

1. ``show_comparison``  — Matplotlib figure with clearly labelled subplots.
   Displays up to nine panels:
     - Original image
     - Preprocessed grayscale
     - Binary threshold
     - Adaptive mean threshold
     - Adaptive Gaussian threshold
     - Otsu threshold
     - Canny edge map
     - Morphological opening result
     - Morphological closing result

2. ``live_preview``  — OpenCV window that reads live frames from any
   source exposing a ``read_frame()`` method (CameraManager, VideoSource)
   and cycles through segmentation views with keypresses.

This is a **development and testing utility**, not the final desktop GUI.

Usage
-----
    from src.segmentation.segmentation_visualizer import SegmentationVisualizer
    from src.segmentation.segmentation_engine import SegmentationEngine

    engine = SegmentationEngine()
    viz    = SegmentationVisualizer(engine)

    # Static Matplotlib comparison from a single frame
    viz.show_comparison(gray_frame)

    # Live camera comparison
    from src.camera import CameraManager
    with CameraManager() as cam:
        viz.live_preview(cam)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.segmentation.segmentation_config import SegmentationConfig
from src.segmentation.segmentation_engine import SegmentationEngine, SegmentationResult
from src.segmentation.thresholding import ThresholdingProcessor
from src.segmentation.edge_detector import EdgeDetector
from src.segmentation.morphological_operations import MorphologicalProcessor
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Key codes
_KEY_QUIT: int = ord("q")
_KEY_ESC: int = 27
_KEY_NEXT: int = ord("n")
_KEY_SAVE: int = ord("s")

# Window title
_WINDOW_TITLE: str = "Segmentation Preview — Phase 4"


# ---------------------------------------------------------------------------
# SegmentationVisualizer
# ---------------------------------------------------------------------------

class SegmentationVisualizer:
    """
    Visualize the effect of each segmentation stage.

    Parameters
    ----------
    engine:
        A configured SegmentationEngine.  When omitted, a default
        engine is created.
    save_dir:
        Directory where comparison images are saved.  Defaults to
        ``results/images/``.

    Usage
    -----
        viz = SegmentationVisualizer()
        viz.show_comparison(gray_frame)        # static Matplotlib comparison
        viz.live_preview(camera_manager)       # live OpenCV preview
    """

    def __init__(
        self,
        engine: Optional[SegmentationEngine] = None,
        save_dir: Optional[Path] = None,
    ) -> None:
        self._engine = engine or SegmentationEngine()

        if save_dir is None:
            # Resolve relative to project root two levels above this file
            self._save_dir = (
                Path(__file__).resolve().parent.parent.parent
                / "results" / "images"
            )
        else:
            self._save_dir = Path(save_dir)

        self._save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Static Matplotlib comparison
    # ------------------------------------------------------------------

    def show_comparison(
        self,
        image: np.ndarray,
        *,
        save_path: Optional[Path] = None,
        show: bool = True,
    ) -> None:
        """
        Display a Matplotlib grid comparing all segmentation stages.

        The grid shows up to nine panels (panels that could not be built
        are silently skipped):

        1. Original image (or grayscale if input is already 2-D)
        2. Binary threshold
        3. Adaptive mean threshold
        4. Adaptive Gaussian threshold
        5. Otsu threshold
        6. Canny edges
        7. Morphological opening
        8. Morphological closing

        Parameters
        ----------
        image:
            Input uint8 ndarray (grayscale or BGR).
        save_path:
            If provided, the figure is saved to this path before display.
        show:
            When ``True`` (default), ``plt.show()`` is called.  Set to
            ``False`` to suppress the window (useful in test environments).
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        panels = self._build_panels(image)

        n    = len(panels)
        cols = 3
        rows = max(1, (n + cols - 1) // cols)

        fig = plt.figure(figsize=(5 * cols, 4 * rows))
        fig.suptitle(
            "Segmentation Pipeline — Stage Comparison",
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.45, wspace=0.3)

        for idx, (title, panel_img) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // cols, idx % cols])
            if panel_img.ndim == 2:
                ax.imshow(panel_img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(cv2.cvtColor(panel_img, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9, pad=4)
            ax.axis("off")

        # Hide unused subplots
        for idx in range(n, rows * cols):
            fig.add_subplot(gs[idx // cols, idx % cols]).axis("off")

        if save_path is not None:
            plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
            logger.info("Segmentation comparison saved to %s", save_path)

        if show:
            plt.show()

        plt.close(fig)

    # ------------------------------------------------------------------
    # Live OpenCV preview
    # ------------------------------------------------------------------

    def live_preview(self, source: object) -> None:
        """
        Open an OpenCV window cycling through segmentation views.

        Accepts any source object that exposes a ``read_frame()`` method
        returning ``Optional[np.ndarray]``.  Compatible with:
        - ``CameraManager``
        - ``VideoSource``

        Keyboard controls
        -----------------
        N — Cycle to the next segmentation view.
        S — Save the current display frame to ``results/images/``.
        Q / ESC — Quit.

        Views cycled (in order):
        0. Original (grayscale)
        1. Binary threshold
        2. Adaptive Gaussian threshold
        3. Otsu threshold
        4. Canny edge map
        5. Morphological opening
        6. Morphological closing / clean mask

        Parameters
        ----------
        source:
            Camera or video source with a ``read_frame()`` callable.
        """
        if not hasattr(source, "read_frame") or not callable(source.read_frame):
            raise TypeError(
                "source must expose a read_frame() method "
                "(CameraManager or VideoSource)."
            )

        view_index = 0
        view_names = [
            "ORIGINAL (GRAY)",
            "BINARY THRESHOLD",
            "ADAPTIVE GAUSSIAN",
            "OTSU THRESHOLD",
            "CANNY EDGES",
            "MORPH OPENING",
            "MORPH CLOSING / CLEAN MASK",
        ]

        cv2.namedWindow(_WINDOW_TITLE, cv2.WINDOW_NORMAL)
        logger.info(
            "Live segmentation preview started.  "
            "Keys: N=next view, S=save, Q/ESC=quit"
        )

        try:
            while True:
                frame = source.read_frame()
                if frame is None:
                    logger.debug(
                        "live_preview: read_frame() returned None — stopping."
                    )
                    break

                # Run the full segmentation pipeline on this frame
                try:
                    result: SegmentationResult = self._engine.segment_image(frame)
                except Exception as exc:
                    logger.warning("live_preview: segment_image failed — %s", exc)
                    continue

                display = self._pick_view(result, view_index)
                self._overlay_label(display, view_names[view_index])
                cv2.imshow(_WINDOW_TITLE, display)

                # Check for window close via OS button
                if cv2.getWindowProperty(
                    _WINDOW_TITLE, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (_KEY_QUIT, _KEY_ESC):
                    break
                elif key == _KEY_NEXT:
                    view_index = (view_index + 1) % len(view_names)
                    logger.debug(
                        "live_preview: switched to view %d (%s)",
                        view_index, view_names[view_index],
                    )
                elif key == _KEY_SAVE:
                    self._save_frame(display)

        finally:
            cv2.destroyWindow(_WINDOW_TITLE)
            logger.info("Live segmentation preview closed.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_panels(
        self, image: np.ndarray
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Produce all comparison panels from *image*.

        Each panel is a ``(title, ndarray)`` tuple.  Panels that fail
        to build are skipped so that one error does not abort the entire
        comparison.

        Parameters
        ----------
        image:
            Input uint8 ndarray (grayscale or BGR).

        Returns
        -------
        list of (str, np.ndarray) pairs
        """
        panels: List[Tuple[str, np.ndarray]] = []
        cfg = self._engine.config

        thr   = ThresholdingProcessor(cfg)
        ed    = EdgeDetector(cfg)
        morph = MorphologicalProcessor(cfg)

        # 1. Original
        if image.ndim == 2:
            panels.append(("Original (Grayscale)", image.copy()))
        else:
            panels.append(("Original (BGR)", image.copy()))

        # --- Thresholding panels ------------------------------------------

        # 2. Binary threshold
        try:
            bt = thr.binary_threshold(image)
            panels.append(("Binary Threshold", bt))
        except Exception as exc:
            logger.warning("show_comparison: binary_threshold failed — %s", exc)

        # 3. Adaptive mean
        try:
            am = thr.adaptive_mean_threshold(image)
            panels.append(("Adaptive Mean", am))
        except Exception as exc:
            logger.warning("show_comparison: adaptive_mean failed — %s", exc)

        # 4. Adaptive Gaussian
        try:
            ag = thr.adaptive_gaussian_threshold(image)
            panels.append(("Adaptive Gaussian", ag))
        except Exception as exc:
            logger.warning("show_comparison: adaptive_gaussian failed — %s", exc)

        # 5. Otsu
        otsu_img: Optional[np.ndarray] = None
        try:
            otsu_img, otsu_val = thr.otsu_threshold(image)
            panels.append((f"Otsu (thresh={otsu_val:.0f})", otsu_img))
        except Exception as exc:
            logger.warning("show_comparison: otsu failed — %s", exc)

        # --- Edge detection panel -----------------------------------------

        # 6. Canny edges
        try:
            edges = ed.detect_canny_edges(image)
            panels.append((
                f"Canny ({cfg.canny_lower},{cfg.canny_upper})", edges
            ))
        except Exception as exc:
            logger.warning("show_comparison: canny failed — %s", exc)

        # --- Morphological panels (applied to Otsu mask as primary) -------

        morph_input = otsu_img
        if morph_input is None:
            # Fallback: try binary threshold
            try:
                morph_input = thr.binary_threshold(image)
            except Exception:
                morph_input = None

        # 7. Opening
        if morph_input is not None:
            try:
                opened = morph.opening(morph_input)
                panels.append(("Morph Opening", opened))
            except Exception as exc:
                logger.warning("show_comparison: opening failed — %s", exc)

            # 8. Closing (applied after opening for a clean final mask)
            try:
                closed = morph.closing(morph_input)
                panels.append(("Morph Closing", closed))
            except Exception as exc:
                logger.warning("show_comparison: closing failed — %s", exc)

        return panels

    def _pick_view(
        self, result: SegmentationResult, index: int
    ) -> np.ndarray:
        """
        Select and return the display frame for the given view *index*.

        Always returns a BGR uint8 ndarray suitable for ``cv2.imshow``.
        """
        # Map index → result attribute name (gray2bgr for 2-D outputs)
        views = [
            result.original,
            result.binary_threshold,
            result.adaptive_gaussian_threshold,
            result.otsu_threshold,
            result.edge_map,
            result.opened_mask,
            result.binary_mask,   # closed/final mask
        ]

        frame = views[index] if index < len(views) else None
        if frame is None:
            # Fallback to original when a view was not produced
            frame = result.original

        # Ensure BGR for imshow
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return frame.copy()

    @staticmethod
    def _overlay_label(frame: np.ndarray, label: str) -> None:
        """Draw *label* text in the top-left corner of *frame* (in-place)."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        pos  = (10, 30)
        # Shadow for readability
        cv2.putText(frame, label, pos, font, 0.75, (0, 0, 0),   3, cv2.LINE_AA)
        # Foreground text
        cv2.putText(frame, label, pos, font, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

    def _save_frame(self, frame: np.ndarray) -> None:
        """Save *frame* as a timestamped PNG in the results/images directory."""
        import time as _time
        timestamp = int(_time.time())
        path = self._save_dir / f"segmentation_preview_{timestamp}.png"
        cv2.imwrite(str(path), frame)
        logger.info("Segmentation preview frame saved to %s", path)
        print(f"[Saved] {path}")

    def save_comparison(
        self,
        image: np.ndarray,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Build and save a Matplotlib comparison figure without displaying it.

        Parameters
        ----------
        image:
            Input uint8 ndarray.
        filename:
            Output filename (without directory).  When omitted, a
            timestamp-based name is used.

        Returns
        -------
        Path
            Absolute path to the saved PNG file.
        """
        import time as _time

        if filename is None:
            ts = int(_time.time())
            filename = f"segmentation_comparison_{ts}.png"

        save_path = self._save_dir / filename
        self.show_comparison(image, save_path=save_path, show=False)
        return save_path

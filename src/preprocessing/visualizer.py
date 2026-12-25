"""
preprocessing.visualizer
--------------------------
Before-and-after visualization for the preprocessing pipeline.

This module is a **development and testing utility**, not part of the
production pipeline.  It renders side-by-side comparisons of every
processing stage so engineers can tune parameters visually.

Two visualization back-ends are provided:

1. ``PreprocessingVisualizer.show_comparison`` — Matplotlib figure with
   clearly labelled subplots.  Best for notebook/static analysis use.

2. ``PreprocessingVisualizer.live_preview`` — OpenCV window that reads
   live frames from any source that supports a ``read_frame()`` method
   (CameraManager, VideoSource) and toggles between the original and the
   processed view with a keypress.

Usage
-----
    from src.preprocessing.visualizer import PreprocessingVisualizer
    from src.preprocessing import PreprocessingEngine

    engine = PreprocessingEngine()
    viz    = PreprocessingVisualizer(engine)

    # Static comparison from a single frame
    viz.show_comparison(bgr_frame)

    # Live camera comparison
    from src.camera import CameraManager
    with CameraManager() as cam:
        viz.live_preview(cam)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.preprocessing.color_converter import ColorConverter
from src.preprocessing.contrast_enhancement import ContrastEnhancer
from src.preprocessing.noise_reduction import NoiseReducer
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.preprocessing.preprocessing_engine import PreprocessingEngine
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Key codes
_KEY_QUIT: int = ord("q")
_KEY_ESC: int = 27
_KEY_TOGGLE: int = ord("t")
_KEY_SAVE: int = ord("s")

# Window title
_WINDOW_TITLE: str = "Preprocessing Preview — Phase 3"


# ---------------------------------------------------------------------------
# PreprocessingVisualizer
# ---------------------------------------------------------------------------

class PreprocessingVisualizer:
    """
    Visualize the effect of each preprocessing stage.

    Parameters
    ----------
    engine:
        A configured PreprocessingEngine.  When omitted, a default
        engine is created.
    save_dir:
        Directory where comparison images are saved when the user
        presses 'S' in the live preview.  Defaults to
        ``results/images/``.

    Usage
    -----
        viz = PreprocessingVisualizer()
        viz.show_comparison(frame)        # static Matplotlib comparison
        viz.live_preview(camera_manager)  # live OpenCV preview
    """

    def __init__(
        self,
        engine: Optional[PreprocessingEngine] = None,
        save_dir: Optional[Path] = None,
    ) -> None:
        self._engine = engine or PreprocessingEngine()
        self._converter = ColorConverter()
        self._noise = NoiseReducer()
        self._contrast = ContrastEnhancer()

        if save_dir is None:
            # Resolve relative to project root two levels up from this file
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
        Display a Matplotlib grid comparing all preprocessing stages.

        The grid shows:
        - Original (BGR rendered as RGB)
        - Grayscale
        - Gaussian filtered
        - Median filtered
        - Histogram equalised
        - CLAHE enhanced

        Parameters
        ----------
        image:
            Input BGR uint8 ndarray.
        save_path:
            If provided, the figure is saved to this path before display.
        show:
            When ``True`` (default) ``plt.show()`` is called.  Set to
            ``False`` to suppress the window (useful in test environments).
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        panels = self._build_panels(image)

        n = len(panels)
        cols = 3
        rows = (n + cols - 1) // cols

        fig = plt.figure(figsize=(5 * cols, 4 * rows))
        fig.suptitle(
            "Preprocessing Pipeline — Before & After",
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.4, wspace=0.3)

        for idx, (title, panel_img) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // cols, idx % cols])
            if panel_img.ndim == 2:
                ax.imshow(panel_img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(cv2.cvtColor(panel_img, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=10, pad=4)
            ax.axis("off")

        # Hide unused subplots
        for idx in range(len(panels), rows * cols):
            fig.add_subplot(gs[idx // cols, idx % cols]).axis("off")

        if save_path is not None:
            plt.savefig(save_path, dpi=120, bbox_inches="tight")
            logger.info("Comparison figure saved to %s", save_path)

        if show:
            plt.show()

        plt.close(fig)

    # ------------------------------------------------------------------
    # Live OpenCV preview
    # ------------------------------------------------------------------

    def live_preview(self, source: object) -> None:
        """
        Open an OpenCV window showing the original vs processed frame.

        Accepts any source object that exposes a ``read_frame()`` method
        returning ``Optional[np.ndarray]``.  Compatible with:
        - ``CameraManager``
        - ``VideoSource``

        Keyboard controls
        -----------------
        T — Toggle between original and processed view.
        S — Save the current display frame to ``results/images/``.
        Q / ESC — Quit.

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

        show_processed = True
        cv2.namedWindow(_WINDOW_TITLE, cv2.WINDOW_NORMAL)
        logger.info(
            "Live preprocessing preview started. "
            "Keys: T=toggle, S=save, Q/ESC=quit"
        )

        try:
            while True:
                frame = source.read_frame()
                if frame is None:
                    logger.debug("live_preview: read_frame() returned None — stopping.")
                    break

                if show_processed:
                    display = self._engine.process_frame(frame)
                    # Ensure display is always BGR for OpenCV imshow
                    if display.ndim == 2:
                        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
                    label = "PROCESSED"
                else:
                    display = frame.copy()
                    label = "ORIGINAL"

                self._overlay_label(display, label)
                cv2.imshow(_WINDOW_TITLE, display)

                # Check for window close via OS button
                if cv2.getWindowProperty(
                    _WINDOW_TITLE, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (_KEY_QUIT, _KEY_ESC):
                    break
                elif key == _KEY_TOGGLE:
                    show_processed = not show_processed
                    logger.debug(
                        "live_preview: toggled to %s",
                        "PROCESSED" if show_processed else "ORIGINAL",
                    )
                elif key == _KEY_SAVE:
                    self._save_frame(display)

        finally:
            cv2.destroyWindow(_WINDOW_TITLE)
            logger.info("Live preprocessing preview closed.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_panels(
        self, image: np.ndarray
    ) -> list[tuple[str, np.ndarray]]:
        """
        Produce all comparison panels from *image*.

        Parameters
        ----------
        image:
            Input BGR uint8 ndarray.

        Returns
        -------
        list of (title, ndarray) pairs
            Each entry is one subplot panel.
        """
        panels: list[tuple[str, np.ndarray]] = []

        # 1. Original
        panels.append(("Original (BGR)", image.copy()))

        # 2. Grayscale
        try:
            gray = self._converter.to_grayscale(image)
            panels.append(("Grayscale", gray))
        except Exception as exc:
            logger.warning("show_comparison: grayscale failed — %s", exc)

        # 3. Gaussian filtered (applied to grayscale for clarity)
        try:
            gray_ref = gray if len(panels) > 1 else self._converter.to_grayscale(image)
            gauss = self._noise.gaussian_filter(gray_ref)
            panels.append(("Gaussian Blur (5×5)", gauss))
        except Exception as exc:
            logger.warning("show_comparison: gaussian failed — %s", exc)

        # 4. Median filtered
        try:
            gray_ref = gray if len(panels) > 1 else self._converter.to_grayscale(image)
            median = self._noise.median_filter(gray_ref)
            panels.append(("Median Blur (k=5)", median))
        except Exception as exc:
            logger.warning("show_comparison: median failed — %s", exc)

        # 5. Histogram equalization (on grayscale)
        try:
            gray_ref = gray if len(panels) > 1 else self._converter.to_grayscale(image)
            heq = self._contrast.histogram_equalization(gray_ref)
            panels.append(("Histogram Equalization", heq))
        except Exception as exc:
            logger.warning("show_comparison: hist_eq failed — %s", exc)

        # 6. CLAHE (on grayscale and color)
        try:
            gray_ref = gray if len(panels) > 1 else self._converter.to_grayscale(image)
            clahe_gray = self._contrast.apply_clahe(gray_ref)
            panels.append(("CLAHE (Grayscale)", clahe_gray))
        except Exception as exc:
            logger.warning("show_comparison: clahe_gray failed — %s", exc)

        try:
            clahe_color = self._contrast.apply_clahe(image)
            panels.append(("CLAHE (Color via LAB)", clahe_color))
        except Exception as exc:
            logger.warning("show_comparison: clahe_color failed — %s", exc)

        return panels

    @staticmethod
    def _overlay_label(frame: np.ndarray, label: str) -> None:
        """Draw *label* text in the top-left corner of *frame* (in-place)."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        pos = (10, 30)
        # Shadow
        cv2.putText(frame, label, pos, font, 0.9, (0, 0, 0), 3, cv2.LINE_AA)
        # Foreground
        cv2.putText(frame, label, pos, font, 0.9, (255, 255, 0), 2, cv2.LINE_AA)

    def _save_frame(self, frame: np.ndarray) -> None:
        """Save *frame* as a PNG in the results/images directory."""
        import time as _time
        timestamp = int(_time.time())
        path = self._save_dir / f"preprocessing_preview_{timestamp}.png"
        cv2.imwrite(str(path), frame)
        logger.info("Preview frame saved to %s", path)
        print(f"[Saved] {path}")

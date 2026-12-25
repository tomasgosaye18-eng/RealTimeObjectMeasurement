"""
calibration_worker.py
======================
Background QThread worker for the Calibration workspace.

All calls to CalibrationEngine run here — never on the GUI thread.
The worker receives a parameter dict from the page, executes the
appropriate engine method, then emits the result or an error back
to the GUI thread via Qt signals.

Supported operations (driven by ``params["operation"]``):
    - ``"scale"``       — calls engine.calibrate_scale()
    - ``"perspective"`` — calls engine.calibrate_perspective() +
                          engine.correct_image()
    - ``"save"``        — calls engine.save_and_activate()
    - ``"activate"``    — calls manager.load() + manager.activate()

Coordinate convention reminder
--------------------------------
image_points  : list of (x, y) tuples in original image pixel space.
real_world_pts: list of (x, y) tuples in physical units on the plane.

For scale:   pixel_length is computed by the page from the two selected
             image points (Euclidean distance).
For perspective: image_points are the 4 corners the user clicked;
             real_world_pts are the 4 corners of the known rectangle
             (TL, TR, BR, BL) in physical units.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

from src.calibration.calibration_engine import CalibrationEngine
from src.calibration.calibration_profile import CalibrationProfile
from src.calibration.exceptions import CalibrationError, ProfileError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class CalibrationWorker(QObject):
    """
    Off-GUI-thread calibration worker.

    Signals
    -------
    result_ready : (CalibrationProfile, dict)
        Emitted on success.  The dict carries extra data:
        ``corrected_image`` (np.ndarray | None).
    error_occurred : str
        Human-readable error message on failure.
    progress : str
        Status text updates during long operations.
    finished :
        Always emitted when ``run()`` returns.
    """

    result_ready = Signal(object, dict)
    error_occurred = Signal(str)
    progress = Signal(str)
    finished = Signal()

    def __init__(
        self,
        engine: CalibrationEngine,
        params: Dict[str, Any],
        image: Optional[np.ndarray] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        """
        Parameters
        ----------
        engine : CalibrationEngine
            Shared engine instance (already initialised).
        params : dict
            Operation parameters.  Must contain key ``"operation"``.
        image : np.ndarray, optional
            The source image (needed for correct_image in perspective mode).
        """
        super().__init__(parent)
        self._engine = engine
        self._params = dict(params)
        self._image = image

    # ------------------------------------------------------------------
    # Entry point (called by QThread.started)
    # ------------------------------------------------------------------

    @Slot()
    def run(self) -> None:
        operation = self._params.get("operation", "")
        try:
            if operation == "scale":
                self._run_scale()
            elif operation == "perspective":
                self._run_perspective()
            elif operation == "save":
                self._run_save()
            elif operation == "activate":
                self._run_activate()
            else:
                raise CalibrationError(f"Unknown operation: {operation!r}")
        except (CalibrationError, ProfileError) as exc:
            logger.error("CalibrationWorker error (%s): %s", operation, exc)
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            logger.exception("CalibrationWorker unexpected error: %s", exc)
            self.error_occurred.emit(f"Unexpected error: {exc}")
        finally:
            self.finished.emit()

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def _run_scale(self) -> None:
        """Execute scale calibration."""
        p = self._params
        known_length: float = float(p["known_length"])
        unit: str = str(p.get("unit", "cm"))
        name: Optional[str] = p.get("name") or None
        image_points: List[Tuple[float, float]] = p["image_points"]

        if len(image_points) < 2:
            raise CalibrationError(
                "Scale calibration requires exactly 2 points."
            )

        # Compute pixel distance from the two selected image points
        p1, p2 = image_points[0], image_points[1]
        pixel_length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

        if pixel_length < 1e-6:
            raise CalibrationError(
                "The two selected points are too close together "
                "(pixel distance ≈ 0). Select two distinct points."
            )
        if known_length <= 0:
            raise CalibrationError(
                f"Reference length must be positive, got {known_length}."
            )

        self.progress.emit(
            f"Computing scale: {pixel_length:.1f} px → {known_length} {unit} …"
        )

        # Determine source image size from the loaded image
        source_size: Optional[Tuple[int, int]] = None
        if self._image is not None:
            h, w = self._image.shape[:2]
            source_size = (w, h)

        profile = self._engine.calibrate_scale(
            known_length=known_length,
            pixel_length=pixel_length,
            unit=unit,
            name=name,
            source_image_size=source_size,
        )

        self.progress.emit(
            f"Scale calibration complete: "
            f"{profile.pixels_per_unit:.4f} px/{unit}"
        )
        self.result_ready.emit(profile, {"corrected_image": None})

    def _run_perspective(self) -> None:
        """Execute perspective calibration and produce corrected image."""
        p = self._params
        ref_width: float = float(p["ref_width"])
        ref_height: float = float(p["ref_height"])
        unit: str = str(p.get("unit", "cm"))
        name: Optional[str] = p.get("name") or None
        output_w: int = int(p.get("output_width", 800))
        output_h: int = int(p.get("output_height", 600))
        image_points: List[Tuple[float, float]] = p["image_points"]

        if len(image_points) < 4:
            raise CalibrationError(
                "Perspective calibration requires exactly 4 corner points."
            )
        if ref_width <= 0 or ref_height <= 0:
            raise CalibrationError(
                "Reference surface width and height must both be positive."
            )

        # Build real-world corner points in the order:
        # TL (0,0), TR (W,0), BR (W,H), BL (0,H)
        rw_pts = np.array(
            [
                [0.0, 0.0],
                [ref_width, 0.0],
                [ref_width, ref_height],
                [0.0, ref_height],
            ],
            dtype=np.float64,
        )
        img_pts = np.array(image_points[:4], dtype=np.float64)

        self.progress.emit("Computing homography …")

        source_size: Optional[Tuple[int, int]] = None
        if self._image is not None:
            h, w = self._image.shape[:2]
            source_size = (w, h)

        profile = self._engine.calibrate_perspective(
            image_points=img_pts,
            real_world_points=rw_pts,
            unit=unit,
            output_size=(output_w, output_h),
            name=name,
            source_image_size=source_size,
        )

        # Generate corrected image for preview
        corrected: Optional[np.ndarray] = None
        if self._image is not None and profile.is_usable:
            self.progress.emit("Applying perspective correction …")
            try:
                corrected = self._engine.correct_image(
                    self._image,
                    output_size=(output_w, output_h),
                    profile=profile,
                )
            except CalibrationError as exc:
                logger.warning("Could not generate corrected image: %s", exc)

        self.progress.emit("Perspective calibration complete.")
        self.result_ready.emit(profile, {"corrected_image": corrected})

    def _run_save(self) -> None:
        """Save a pending profile to disk and activate it."""
        profile: Optional[CalibrationProfile] = self._params.get("profile")
        if profile is None:
            raise CalibrationError("No profile provided for save operation.")

        name_override: Optional[str] = self._params.get("name") or None
        if name_override:
            profile.name = name_override

        self.progress.emit(f"Saving profile «{profile.name}» …")
        path = self._engine.save_and_activate(profile)
        self.progress.emit(f"Profile saved: {path.name}")
        self.result_ready.emit(profile, {"saved_path": str(path)})

    def _run_activate(self) -> None:
        """Load a saved profile by ID and activate it."""
        profile_id: str = self._params["profile_id"]
        self.progress.emit(f"Loading profile {profile_id} …")
        profile = self._engine.load_and_activate(profile_id)
        self.progress.emit(f"Profile «{profile.name}» activated.")
        self.result_ready.emit(profile, {"activated": True})


# ---------------------------------------------------------------------------
# Convenience launcher
# ---------------------------------------------------------------------------

class CalibrationTask:
    """
    One-shot helper: creates a QThread + CalibrationWorker, wires them
    up, and starts the thread.  The caller keeps a reference to the
    returned (thread, worker) to prevent premature garbage collection.

    Usage
    -----
        thread, worker = CalibrationTask.run(
            engine=engine,
            params={"operation": "scale", ...},
            image=cv_image,
            on_result=my_slot,
            on_error=my_error_slot,
            on_progress=my_progress_slot,
        )
        # Keep (thread, worker) alive until worker.finished fires.
    """

    @staticmethod
    def run(
        engine: CalibrationEngine,
        params: Dict[str, Any],
        image: Optional[np.ndarray] = None,
        on_result=None,
        on_error=None,
        on_progress=None,
        on_finished=None,
    ):
        thread = QThread()
        worker = CalibrationWorker(engine=engine, params=params, image=image)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)

        if on_result:
            worker.result_ready.connect(on_result)
        if on_error:
            worker.error_occurred.connect(on_error)
        if on_progress:
            worker.progress.connect(on_progress)
        if on_finished:
            worker.finished.connect(on_finished)

        # Auto-cleanup
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return thread, worker

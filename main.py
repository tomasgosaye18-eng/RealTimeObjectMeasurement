"""
main.py
=======
Application entry point for the Real-Time Object Detection and Measurement
system.

Phase 1 responsibilities
------------------------
1. Load application settings.
2. Initialise the logging system.
3. Verify that required runtime directories exist.
4. Check availability of all Phase 1 dependencies.
5. Display a formatted startup banner with check results.
6. Exit with a non-zero code if any critical check fails.

Phase 2 additions
-----------------
Adds an optional ``--preview`` CLI mode for manual verification of the
camera and media acquisition module.  All Phase 1 behaviour is preserved
unchanged.

Preview modes
~~~~~~~~~~~~~
* ``--preview camera``             — live webcam feed (default index 0).
* ``--preview camera --index N``   — live webcam feed on device N.
* ``--preview video <path>``       — recorded video file playback.
* ``--preview image <path>``       — static image display.

Phase 5 additions
-----------------
Adds an optional ``--detect`` CLI mode that runs the full
Phase 3 → Phase 4 → Phase 5 pipeline, or the Phase 5 detector alone
on a saved binary mask.

Detection modes
~~~~~~~~~~~~~~~
* ``--detect camera``              — live contour detection on webcam.
* ``--detect camera --index N``    — live detection on device N.
* ``--detect image <path>``        — detect objects in a colour image.
* ``--detect mask <path>``         — detect objects in a saved binary
                                       mask (Phase 5 tested alone).
* ``--detect video <path>``        — detect objects through a video.

Add ``--no-show`` to skip the preview window; annotated images are
still saved to ``results/images/``.

Phase 6 additions
-----------------
Adds an optional ``--calibrate`` CLI mode that runs a demonstration
of both calibration approaches (scale and perspective) on synthetic
data, saves the resulting profiles, and prints calibration status.

Calibration modes
~~~~~~~~~~~~~~~~~
* ``--calibrate scale``            — demonstrate scale calibration.
* ``--calibrate perspective``      — demonstrate perspective calibration.

Run
---
    python main.py                              # Phase 1 environment check
    python main.py --preview camera             # webcam preview
    python main.py --preview camera --index 1   # webcam on device 1
    python main.py --preview video clip.mp4     # video preview
    python main.py --preview image photo.jpg    # image preview
    python main.py --detect image objects.jpg   # full-pipeline detection
    python main.py --detect mask mask.png       # mask-only detection
    python main.py --calibrate scale            # Phase 6 scale demo
    python main.py --calibrate perspective      # Phase 6 perspective demo
"""

import sys
import logging
import argparse

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that absolute imports work
# regardless of the working directory from which main.py is invoked.
# ---------------------------------------------------------------------------
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Project imports  (after sys.path is patched)
# ---------------------------------------------------------------------------
from config.settings import settings
from src.utils.logger import configure_logging, get_logger
from src.utils.environment import run_all_checks, EnvironmentReport

# ---------------------------------------------------------------------------
# Module-level logger (created after configure_logging is called in main())
# ---------------------------------------------------------------------------
logger: logging.Logger  # assigned inside main()

# ---------------------------------------------------------------------------
# Banner helpers
# ---------------------------------------------------------------------------

_BANNER_WIDTH = 50
_DIVIDER = "=" * _BANNER_WIDTH


def _print_banner_top() -> None:
    """Print the application startup banner header."""
    title = settings.APP_NAME.upper()
    print()
    print(_DIVIDER)
    # Centre the title; wrap to two lines if wider than the banner
    words = title.split()
    line1 = " ".join(words[:4])   # "REAL-TIME OBJECT DETECTION AND"
    line2 = " ".join(words[4:])   # "MEASUREMENT"
    print(f" {line1}".center(_BANNER_WIDTH))
    if line2:
        print(f" {line2}".center(_BANNER_WIDTH))
    print(_DIVIDER)
    print()
    print(f"  Application Version : {settings.APP_VERSION}")
    print(f"  Environment         : {settings.APP_ENV}")
    print(f"  Organisation        : {settings.ORGANIZATION}")
    print()


def _print_check_results(report: EnvironmentReport) -> None:
    """Print each check result in the [OK] / [FAIL] format."""
    for check in report.checks:
        status = "OK  " if check.passed else "FAIL"
        detail = f"  ({check.message})" if check.message else ""
        print(f"  [{status}] {check.name}{detail}")
    print()


def _print_banner_bottom(success: bool) -> None:
    """Print the closing banner line."""
    if success:
        print("  PHASE 1 ENVIRONMENT INITIALIZED SUCCESSFULLY.")
    else:
        print("  PHASE 1 INITIALIZATION FAILED — see details above.")
    print()
    print(_DIVIDER)
    print()


# ---------------------------------------------------------------------------
# Logging check helper
# ---------------------------------------------------------------------------

def _check_logging_system() -> bool:
    """
    Confirm that the logging system is operational by emitting a test record.

    Returns
    -------
    bool
        True when the root logger has at least one active handler.
    """
    root = logging.getLogger()
    return len(root.handlers) > 0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    """
    Initialise and verify the Phase 1 environment.

    Returns
    -------
    int
        0 on success, 1 when one or more checks fail.
    """
    # ------------------------------------------------------------------
    # Step 1 — Load settings (singleton already constructed at import time)
    # ------------------------------------------------------------------
    # settings is imported at the top of this module; nothing more to do.

    # ------------------------------------------------------------------
    # Step 2 — Initialise logging
    # ------------------------------------------------------------------
    configure_logging(
        log_level=settings.LOG_LEVEL,
        log_format=settings.LOG_FORMAT,
        date_format=settings.LOG_DATE_FORMAT,
        log_file_path=settings.LOG_FILE_PATH,
    )

    global logger
    logger = get_logger(__name__)
    logger.info("Logging system initialised.")
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)

    # ------------------------------------------------------------------
    # Step 3 — Ensure required directories exist
    # ------------------------------------------------------------------
    settings.ensure_directories()
    logger.info("Runtime directories verified.")

    # ------------------------------------------------------------------
    # Step 4 — Run environment checks
    # ------------------------------------------------------------------
    logger.info("Running environment checks...")
    report = run_all_checks(required_dirs=settings.REQUIRED_DIRS)

    # Logging system check is handled separately (not an importable package)
    logging_ok = _check_logging_system()

    # ------------------------------------------------------------------
    # Step 5 — Print startup banner
    # ------------------------------------------------------------------
    _print_banner_top()
    _print_check_results(report)

    log_status = "OK  " if logging_ok else "FAIL"
    print(f"  [{log_status}] Logging System")
    print()

    overall_success = report.all_passed and logging_ok

    _print_banner_bottom(overall_success)

    # ------------------------------------------------------------------
    # Step 6 — Log summary and return exit code
    # ------------------------------------------------------------------
    if overall_success:
        logger.info("Phase 1 environment initialised successfully.")
        return 0
    else:
        for failed in report.failed_checks:
            logger.error("Check failed: %s — %s", failed.name, failed.message)
        if not logging_ok:
            logger.error("Check failed: Logging System — no active handlers.")
        logger.critical("Phase 1 initialisation failed. Resolve errors before continuing.")
        return 1


# ---------------------------------------------------------------------------
# Phase 2 — Preview entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """
    Parse Phase 2 / Phase 5 optional CLI arguments.

    Returns
    -------
    argparse.Namespace
        ``mode``  — None (env-check only) or one of "camera", "video",
                    "image" (preview) via ``--preview``.
        ``detect`` — None (default) or one of "camera", "video",
                    "image", "mask" via ``--detect``.
        ``source`` — file path string for video/image/mask modes.
        ``index``  — camera device index for camera modes.
        ``no_show`` — skip preview windows for detection modes.
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Real-Time Object Detection and Measurement — "
            "environment check, media preview, and contour detection."
        ),
        add_help=True,
    )
    parser.add_argument(
        "--preview",
        metavar="MODE",
        choices=["camera", "video", "image"],
        default=None,
        help="Preview mode: 'camera', 'video <path>', or 'image <path>'.",
    )
    parser.add_argument(
        "--detect",
        metavar="MODE",
        choices=["camera", "video", "image", "mask"],
        default=None,
        help=(
            "Detection mode: 'camera', 'video <path>', 'image <path>', "
            "or 'mask <path>' (Phase 5 on a saved binary mask)."
        ),
    )
    parser.add_argument(
        "--calibrate",
        metavar="MODE",
        choices=["scale", "perspective"],
        default=None,
        help=(
            "Phase 6 calibration demo: 'scale' (reference-object scale "
            "calibration) or 'perspective' (homography-based perspective "
            "calibration)."
        ),
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Path to a video, image, or mask file (as required by the mode).",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        metavar="N",
        help="Camera device index for camera modes (default: 0).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open a preview window for detection modes "
             "(annotated images are still saved).",
    )
    return parser.parse_args()


def run_preview(args: argparse.Namespace) -> int:
    """
    Dispatch to the appropriate Phase 2 preview function.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    int
        0 on success, 1 on error.
    """
    # Import here — preview module is only needed when --preview is used
    from src.camera.preview import (
        run_camera_preview,
        run_video_preview,
        run_image_preview,
    )
    from src.camera.exceptions import CameraModuleError

    mode = args.preview

    try:
        if mode == "camera":
            run_camera_preview(camera_index=args.index)

        elif mode == "video":
            if not args.source:
                print(
                    "\n  [ERROR] --preview video requires a file path.\n"
                    "  Example: python main.py --preview video clip.mp4\n"
                )
                return 1
            run_video_preview(args.source)

        elif mode == "image":
            if not args.source:
                print(
                    "\n  [ERROR] --preview image requires a file path.\n"
                    "  Example: python main.py --preview image photo.jpg\n"
                )
                return 1
            run_image_preview(args.source)

    except CameraModuleError as exc:
        logger.error("Preview failed: %s", exc)
        return 1

    return 0


# ---------------------------------------------------------------------------
# Phase 5 — Detection entry point
# ---------------------------------------------------------------------------

def run_detection(args: argparse.Namespace) -> int:
    """
    Dispatch to the appropriate Phase 5 detection mode.

    Modes
    -----
    camera — live contour detection on the webcam (index N).
    video  — detection through a recorded video file.
    image  — full Phase 3 → 4 → 5 pipeline on a colour image.
    mask   — Phase 5 detector alone on a saved binary mask.

    Returns
    -------
    int
        0 on success, 1 on error.
    """
    from src.detection import DetectionPipeline
    from src.detection.exceptions import DetectionError
    from src.camera.exceptions import CameraModuleError

    mode = args.detect
    pipeline = DetectionPipeline()
    show = not args.no_show

    try:
        if mode == "camera":
            from src.camera import CameraManager

            with CameraManager(camera_index=args.index) as cam:
                cam.open_camera()
                pipeline.run_live(
                    cam, window_title="Live Contour Detection — q to quit"
                )

        elif mode == "video":
            if not args.source:
                print(
                    "\n  [ERROR] --detect video requires a file path.\n"
                    "  Example: python main.py --detect video clip.mp4\n"
                )
                return 1
            from src.camera import VideoSource

            with VideoSource() as vid:
                vid.open_video(args.source)
                pipeline.run_live(vid, window_title="Video Contour Detection — q to quit")

        elif mode == "image":
            if not args.source:
                print(
                    "\n  [ERROR] --detect image requires a file path.\n"
                    "  Example: python main.py --detect image photo.jpg\n"
                )
                return 1
            pipeline.run_image(args.source, show=show)

        elif mode == "mask":
            if not args.source:
                print(
                    "\n  [ERROR] --detect mask requires a file path.\n"
                    "  Example: python main.py --detect mask mask.png\n"
                )
                return 1
            pipeline.run_mask(args.source, show=show)

    except (DetectionError, CameraModuleError) as exc:
        logger.error("Detection failed: %s", exc)
        return 1

    return 0


# ---------------------------------------------------------------------------
# Phase 6 — Calibration entry point
# ---------------------------------------------------------------------------

def run_calibration(args: argparse.Namespace) -> int:
    """
    Run a Phase 6 calibration demonstration.

    Modes
    -----
    scale       — calibrate from a synthetic reference object
                  (10 cm known, 500 px measured) and activate.
    perspective — calibrate from a synthetic 10x10 cm planar region
                  (4 correspondences), transform sample points, and
                  activate.

    Returns
    -------
    int
        0 on success, 1 on error.
    """
    import numpy as np

    from src.calibration import (
        CalibrationEngine,
        CalibrationError,
        ProfileError,
    )

    engine = CalibrationEngine()

    try:
        if args.calibrate == "scale":
            profile = engine.calibrate_scale(
                known_length=10.0,
                pixel_length=500.0,
                unit="cm",
                name="demo_scale_reference",
            )
            path = engine.save_and_activate(profile)
            print(f"\n  Scale calibration complete: {profile.pixels_per_unit:.4f} px/cm")
            print(f"  Profile saved to: {path}")
            print(f"  System calibrated: {engine.is_calibrated}\n")
            return 0

        if args.calibrate == "perspective":
            # Synthetic correspondences: image square → 10x10 cm plane
            image_points = np.array(
                [
                    [132.0, 87.0],
                    [512.0, 61.0],
                    [548.0, 447.0],
                    [104.0, 381.0],
                ],
                dtype=np.float64,
            )
            real_world_points = np.array(
                [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [10.0, 10.0],
                    [0.0, 10.0],
                ],
                dtype=np.float64,
            )
            profile = engine.calibrate_perspective(
                image_points=image_points,
                real_world_points=real_world_points,
                unit="cm",
                name="demo_perspective_plane",
            )
            path = engine.save_and_activate(profile)

            # Demonstrate the forward coordinate transformation
            sample = np.array([[132.0, 87.0], [548.0, 447.0]])
            plane_coords = engine.transform_to_plane(sample)

            error = profile.validation.metrics.get("reprojection_error", "n/a")
            print(
                f"\n  Perspective calibration complete "
                f"(reprojection error: {error})"
            )
            print(f"  Sample image points: {sample.tolist()}")
            print(f"  Mapped plane coords (cm): {plane_coords.tolist()}")
            print(f"  Profile saved to: {path}")
            print(f"  System calibrated: {engine.is_calibrated}\n")
            return 0

    except (CalibrationError, ProfileError) as exc:
        logger.error("Calibration failed: %s", exc)
        return 1

    return 1


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _args = _parse_args()

    if _args.calibrate is not None:
        # Phase 6 calibration mode — initialise logging first
        from config.settings import settings
        from src.utils.logger import configure_logging, get_logger

        configure_logging(
            log_level=settings.LOG_LEVEL,
            log_format=settings.LOG_FORMAT,
            date_format=settings.LOG_DATE_FORMAT,
            log_file_path=settings.LOG_FILE_PATH,
        )
        logger = get_logger(__name__)
        settings.ensure_directories()
        sys.exit(run_calibration(_args))
    elif _args.detect is not None:
        # Phase 5 detection mode — initialise logging first
        from config.settings import settings
        from src.utils.logger import configure_logging, get_logger

        configure_logging(
            log_level=settings.LOG_LEVEL,
            log_format=settings.LOG_FORMAT,
            date_format=settings.LOG_DATE_FORMAT,
            log_file_path=settings.LOG_FILE_PATH,
        )
        logger = get_logger(__name__)
        settings.ensure_directories()
        sys.exit(run_detection(_args))
    elif _args.preview is not None:
        # Phase 2 preview mode — still initialise logging first
        from config.settings import settings
        from src.utils.logger import configure_logging, get_logger

        configure_logging(
            log_level=settings.LOG_LEVEL,
            log_format=settings.LOG_FORMAT,
            date_format=settings.LOG_DATE_FORMAT,
            log_file_path=settings.LOG_FILE_PATH,
        )
        logger = get_logger(__name__)
        settings.ensure_directories()
        sys.exit(run_preview(_args))
    else:
        # Default Phase 1 environment check
        sys.exit(main())

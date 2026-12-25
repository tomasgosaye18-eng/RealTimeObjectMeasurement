"""
scripts/demo_calibration.py
-----------------------------
Demonstrates Phase 6 camera calibration on three synthetic scenarios:

  1. Scale calibration (Approach A) — reference object on a flat surface.
  2. Perspective calibration (Approach B) — four planar correspondences.
  3. Coordinate transformation and round-trip verification.

For each scenario the script:
  - Runs the calibration engine.
  - Saves the resulting CalibrationProfile to results/calibration_profiles/.
  - Renders a visualization overlay with the calibration visualizer.
  - Saves the annotated output to results/images/.
  - Prints a summary with key metrics.

Run from the project root with the virtual environment active:
    python scripts/demo_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from config.settings import settings
from src.calibration import (
    CalibrationEngine,
    CalibrationVisualizer,
    CalibrationConfig,
)
from src.utils.logger import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
configure_logging(log_level=settings.LOG_LEVEL)
logger = get_logger(__name__)
settings.ensure_directories()

# Output directories
RESULTS_DIR: Path = settings.RESULTS_IMAGES_DIR


def _make_test_image(width: int = 640, height: int = 480) -> np.ndarray:
    """
    Synthetic BGR scene: a white A4-sized paper on a dark wooden desk.
    Four red corner dots mark the reference plane boundary.
    """
    img = np.full((height, width, 3), (40, 25, 15), dtype=np.uint8)
    # Paper area
    cv2.rectangle(img, (100, 60), (540, 420), (220, 220, 215), -1)
    # Reference corner dots
    for x, y in [(100, 60), (540, 60), (540, 420), (100, 420)]:
        cv2.circle(img, (x, y), 8, (0, 0, 200), -1)
    # A blue reference object on the paper
    cv2.rectangle(img, (170, 180), (470, 220), (180, 60, 10), -1)
    cv2.putText(
        img, "Reference: 10 cm",
        (175, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
    )
    return img


# ---------------------------------------------------------------------------
# Scenario 1 — Scale calibration
# ---------------------------------------------------------------------------

def demo_scale_calibration() -> None:
    """
    A reference bar of known length (10 cm) spans 300 pixels in the image.
    Computed scale = 300 / 10 = 30 px/cm.
    """
    print("\n--- Scenario 1: Scale Calibration ---")

    engine = CalibrationEngine()
    profile = engine.calibrate_scale(
        known_length=10.0,
        pixel_length=300.0,
        unit="cm",
        source_image_size=(640, 480),
        name="demo_scale",
    )
    path = engine.save_and_activate(profile)

    # Visualize
    image = _make_test_image()
    viz = CalibrationVisualizer()
    # Draw the reference line
    annotated = viz.draw_reference_line(
        image,
        start=(170, 200),
        end=(470, 200),
        label="10 cm reference",
    )
    annotated = viz.draw_status(annotated, profile, copy=False)

    out_path = RESULTS_DIR / "demo_calibration_scale.png"
    cv2.imwrite(str(out_path), annotated)

    print(f"  pixels_per_unit = {profile.pixels_per_unit:.2f} px/cm")
    print(f"  Profile id:  {profile.profile_id}")
    print(f"  Profile file: {path}")
    print(f"  Visualization: {out_path}")
    print(f"  10 cm in pixels: {profile.pixels_per_unit * 10.0:.1f}")


# ---------------------------------------------------------------------------
# Scenario 2 — Perspective calibration
# ---------------------------------------------------------------------------

def demo_perspective_calibration() -> None:
    """
    Four known corners of an A4 paper on a desk, slightly tilted.
    Real-world corners are at (0,0), (21,0), (21,29.7), (0,29.7) in cm.
    Image corners were noted by clicking the frame.
    """
    print("\n--- Scenario 2: Perspective Calibration ---")

    # Synthetic image corners (pixels) of an A4 sheet viewed at an angle
    image_points = np.array(
        [
            [100.0,  60.0],   # top-left
            [540.0,  60.0],   # top-right
            [540.0, 420.0],   # bottom-right
            [100.0, 420.0],   # bottom-left
        ],
        dtype=np.float64,
    )
    # Real-world corners of the A4 sheet (centimetres)
    real_world_points = np.array(
        [
            [ 0.0,  0.0],
            [21.0,  0.0],
            [21.0, 29.7],
            [ 0.0, 29.7],
        ],
        dtype=np.float64,
    )

    engine = CalibrationEngine()
    profile = engine.calibrate_perspective(
        image_points=image_points,
        real_world_points=real_world_points,
        unit="cm",
        output_size=(420, 594),   # roughly A4 at 20px/cm
        source_image_size=(640, 480),
        name="demo_perspective_A4",
    )
    path = engine.save_and_activate(profile)

    # Visualize — draw points and planar region
    image = _make_test_image()
    viz = CalibrationVisualizer()
    point_labels = [f"P{i+1} ({int(p[0])},{int(p[1])})" for i, p in enumerate(image_points)]
    annotated = viz.draw_points(image, image_points, labels=point_labels)
    annotated = viz.draw_region(annotated, image_points, copy=False)
    annotated = viz.draw_status(annotated, profile, copy=False)

    out_path = RESULTS_DIR / "demo_calibration_perspective.png"
    cv2.imwrite(str(out_path), annotated)

    # Demonstrate coordinate transform
    sample_px = np.array([[100.0, 60.0], [540.0, 420.0]])
    plane_coords = engine.transform_to_plane(sample_px)

    print(f"  Reprojection error: {profile.validation.metrics.get('reprojection_error', 'n/a')}")
    print(f"  Profile id:         {profile.profile_id}")
    print(f"  Profile file:       {path}")
    print(f"  Visualization:      {out_path}")
    print(f"  Image (100,60) → plane {plane_coords[0].tolist()} cm")
    print(f"  Image (540,420) → plane {plane_coords[1].tolist()} cm")


# ---------------------------------------------------------------------------
# Scenario 3 — Round-trip coordinate transform
# ---------------------------------------------------------------------------

def demo_round_trip() -> None:
    """
    Confirm that image → plane → image round-trip is lossless within
    numerical tolerance.
    """
    print("\n--- Scenario 3: Coordinate Round-Trip ---")

    image_points = np.array(
        [[100.0, 60.0], [540.0, 60.0], [540.0, 420.0], [100.0, 420.0]]
    )
    real_world_points = np.array(
        [[0.0, 0.0], [21.0, 0.0], [21.0, 29.7], [0.0, 29.7]]
    )

    engine = CalibrationEngine()
    profile = engine.calibrate_perspective(image_points, real_world_points, unit="cm")
    engine.save_and_activate(profile)

    test_pixels = np.array([[320.0, 240.0], [200.0, 150.0], [480.0, 380.0]])
    plane_coords = engine.transform_to_plane(test_pixels)
    recovered_pixels = engine.transform_to_image(plane_coords)

    max_error = float(np.max(np.abs(recovered_pixels - test_pixels)))
    print(f"  Test pixel points: {test_pixels.tolist()}")
    print(f"  Recovered pixels:  {recovered_pixels.tolist()}")
    print(f"  Max round-trip error: {max_error:.2e} px")
    assert max_error < 1e-8, "Round-trip error exceeds tolerance!"
    print("  Round-trip verified within 1e-8 px tolerance.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo_scale_calibration()
    demo_perspective_calibration()
    demo_round_trip()
    print("\nAll calibration scenarios completed successfully.\n")

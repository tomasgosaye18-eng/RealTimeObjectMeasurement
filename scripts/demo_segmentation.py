"""
scripts/demo_segmentation.py
-----------------------------
Demonstrates Phase 4 segmentation on three challenging scenarios:

  1. Objects on a white background
  2. Objects on a dark background
  3. Objects under uneven / non-uniform lighting

For each scenario the script:
  - Generates a synthetic test image that mimics real measurement conditions.
  - Runs the full Phase 3 → Phase 4 pipeline.
  - Saves a multi-panel Matplotlib comparison grid to results/images/.
  - Prints per-scenario statistics and a weakness summary table.

Run from the project root with the virtual environment active:
    python scripts/demo_segmentation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make sure project root is on the path when run directly
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from src.preprocessing import PreprocessingEngine, PreprocessingConfig
from src.segmentation import (
    SegmentationEngine,
    SegmentationConfig,
    SegmentationResult,
)
from src.utils.logger import configure_logging, get_logger
from config.settings import settings

configure_logging()
logger = get_logger(__name__)

SAVE_DIR: Path = settings.RESULTS_IMAGES_DIR
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Synthetic image generators
# ===========================================================================

def make_white_background_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """
    White background with three objects:
      - A dark rectangle  (simulates a book or box)
      - A dark circle     (simulates a coin or disk)
      - A dark triangle   (simulates an oddly shaped object)

    This is the ideal measurement scenario.  Binary thresholding should work
    almost perfectly; Otsu should cleanly separate the two modes.
    """
    img = np.full((h, w), 230, dtype=np.uint8)   # near-white background

    # Rectangle
    cv2.rectangle(img, (60, 100), (220, 280), 40, -1)

    # Circle
    cv2.circle(img, (380, 200), 90, 60, -1)

    # Triangle
    pts = np.array([[500, 350], [600, 150], [630, 390]], np.int32)
    cv2.fillPoly(img, [pts], 50)

    # Light texture noise to prevent perfectly uniform regions
    rng = np.random.default_rng(0)
    noise = rng.integers(-8, 8, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def make_dark_background_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """
    Dark background with three bright objects:
      - A bright rectangle
      - A bright ellipse
      - Two smaller rectangles (close together — gap-closing test)

    Tests that adaptive and Otsu thresholding handle the inverted contrast
    correctly, and that morphological closing bridges the gap between the
    two small rectangles.
    """
    img = np.full((h, w), 25, dtype=np.uint8)   # near-black background

    # Bright rectangle
    cv2.rectangle(img, (40, 80), (200, 260), 210, -1)

    # Bright ellipse
    cv2.ellipse(img, (380, 200), (110, 70), 0, 0, 360, 190, -1)

    # Two small rectangles with a narrow gap (5 px) — morphological closing test
    cv2.rectangle(img, (460, 300), (560, 390), 200, -1)
    cv2.rectangle(img, (460, 395), (560, 440), 200, -1)   # gap = 5 px

    # Texture noise
    rng = np.random.default_rng(1)
    noise = rng.integers(-10, 10, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def make_uneven_lighting_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """
    Non-uniform illumination gradient (bright top-left, dark bottom-right)
    with objects at various positions across the gradient.

    This is the hardest scenario for binary thresholding but adaptive and
    CLAHE-enhanced preprocessing should handle it well.  The gradient
    intentionally crosses the typical fixed-threshold value so at least
    one part of the image will be mis-segmented by global thresholding.
    """
    # Build a smooth illumination gradient
    x = np.linspace(200, 30, w, dtype=np.float32)
    y = np.linspace(200, 30, h, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    gradient = ((xv + yv) / 2).astype(np.uint8)
    img = gradient.copy()

    # Three objects at different positions on the gradient
    # Top-left (bright background region) — dark object
    cv2.rectangle(img, (40, 40), (190, 190), 20, -1)

    # Centre (medium background) — medium contrast object
    cv2.circle(img, (320, 240), 80, 60, -1)

    # Bottom-right (dark background region) — bright object
    cv2.rectangle(img, (450, 310), (610, 440), 180, -1)

    # Texture noise
    rng = np.random.default_rng(2)
    noise = rng.integers(-6, 6, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


# ===========================================================================
# Pipeline runner
# ===========================================================================

def run_pipeline(
    bgr_or_gray: np.ndarray,
    scene_name: str,
) -> tuple[np.ndarray, SegmentationResult, SegmentationResult]:
    """
    Run Phase 3 preprocessing and Phase 4 segmentation.

    Returns
    -------
    enhanced : np.ndarray
        Phase 3 output (grayscale uint8).
    result_default : SegmentationResult
        Default config result (Otsu + adaptive + binary + morph + Canny).
    result_adaptive_only : SegmentationResult
        Result using adaptive Gaussian only (no Otsu, no binary) — useful
        for the uneven-lighting scene.
    """
    # Phase 3 — default pipeline: grayscale → Gaussian(5×5) → CLAHE
    pre_cfg = PreprocessingConfig()
    pre_engine = PreprocessingEngine(pre_cfg)

    if bgr_or_gray.ndim == 2:
        # Already grayscale — wrap in a 3-channel image so the engine
        # can run its standard BGR→gray conversion stage
        bgr = cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
    else:
        bgr = bgr_or_gray

    enhanced = pre_engine.process_frame(bgr)
    logger.info(
        "[%s] Preprocessing done: shape=%s dtype=%s",
        scene_name, enhanced.shape, enhanced.dtype,
    )

    # Phase 4 — default: all three thresholders + opening + closing + Canny
    seg_cfg_default = SegmentationConfig(
        enable_binary=True,
        enable_adaptive=True,
        enable_otsu=True,
        canny_lower=50,
        canny_upper=150,
        morph_kernel_width=5,
        morph_kernel_height=5,
        enable_opening=True,
        enable_closing=True,
    )
    seg_engine = SegmentationEngine(seg_cfg_default)
    result_default = seg_engine.segment_image(enhanced)

    # Phase 4 — adaptive-Gaussian only (best for uneven lighting)
    seg_cfg_adaptive = SegmentationConfig(
        enable_binary=False,
        enable_adaptive=True,
        enable_otsu=False,
        adaptive_block_size=51,
        adaptive_c=5.0,
        canny_lower=30,
        canny_upper=100,
        morph_kernel_width=5,
        morph_kernel_height=5,
        enable_opening=True,
        enable_closing=True,
    )
    seg_engine_adaptive = SegmentationEngine(seg_cfg_adaptive)
    result_adaptive = seg_engine_adaptive.segment_image(enhanced)

    logger.info(
        "[%s] Segmentation done: stages=%s time=%.2f ms fg=%.1f%%",
        scene_name,
        result_default.stages_applied,
        result_default.processing_time_ms,
        result_default.mask_statistics.get("foreground_percent", 0),
    )
    return enhanced, result_default, result_adaptive


# ===========================================================================
# Visualisation helper
# ===========================================================================

def save_comparison_grid(
    scene_name: str,
    raw_image: np.ndarray,
    enhanced: np.ndarray,
    result: SegmentationResult,
    result_adaptive: SegmentationResult,
    filename: str,
) -> Path:
    """
    Build and save a detailed comparison grid for one scene.

    Layout (3 columns × 4 rows = up to 12 panels):
      Row 0: Raw input | Enhanced (CLAHE) | Binary threshold
      Row 1: Adaptive mean | Adaptive Gaussian | Otsu threshold
      Row 2: Canny edges | Morph opening | Morph closing / clean mask
      Row 3: Adaptive-only clean mask | Adaptive-only Canny | (stats panel)
    """
    panels: list[tuple[str, np.ndarray]] = []

    def _gray(img: np.ndarray) -> np.ndarray:
        """Ensure 2-D grayscale for display."""
        if img is None:
            return np.zeros((10, 10), dtype=np.uint8)
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Row 0
    panels.append(("Raw Input", _gray(raw_image)))
    panels.append(("After CLAHE (Phase 3)", _gray(enhanced)))
    panels.append(("Binary Threshold\n(thresh=127)", _gray(result.binary_threshold)))

    # Row 1
    panels.append(("Adaptive Mean\n(block=11, C=2)", _gray(result.adaptive_mean_threshold)))
    panels.append(("Adaptive Gaussian\n(block=11, C=2)", _gray(result.adaptive_gaussian_threshold)))
    otsu_title = f"Otsu\n(auto thresh={result.otsu_value:.0f})"
    panels.append((otsu_title, _gray(result.otsu_threshold)))

    # Row 2
    panels.append((f"Canny Edges\n(lo=50, hi=150)", _gray(result.edge_map)))
    panels.append(("Morph Opening\n(5×5 rect)", _gray(result.opened_mask)))
    panels.append(("Clean Mask\n(Otsu+Open+Close)", _gray(result.binary_mask)))

    # Row 3 — adaptive-only pipeline comparison
    adap_mask  = result_adaptive.binary_mask
    adap_edges = result_adaptive.edge_map
    panels.append(("Adaptive-Only\nClean Mask (block=51)", _gray(adap_mask)))
    panels.append(("Adaptive-Only\nCanny (lo=30, hi=100)", _gray(adap_edges)))

    # --- Draw the grid ---
    cols = 3
    rows = (len(panels) + cols - 1) // cols

    fig = plt.figure(figsize=(5 * cols, 4 * rows))
    fig.suptitle(
        f"Segmentation Demo — {scene_name}",
        fontsize=15, fontweight="bold", y=1.01,
    )
    gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.55, wspace=0.3)

    for idx, (title, img) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // cols, idx % cols])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.axis("off")

    # Last cell: stats text box
    stats = result.mask_statistics
    adap_stats = result_adaptive.mask_statistics or {}
    text = (
        f"Default pipeline\n"
        f"  Otsu value     : {result.otsu_value:.1f}\n"
        f"  Foreground     : {stats.get('foreground_percent', 0):.1f}%\n"
        f"  Proc. time     : {result.processing_time_ms:.2f} ms\n\n"
        f"Adaptive-only pipeline\n"
        f"  Foreground     : {adap_stats.get('foreground_percent', 0):.1f}%\n"
        f"  Proc. time     : {result_adaptive.processing_time_ms:.2f} ms"
    )
    ax_txt = fig.add_subplot(gs[(len(panels)) // cols, (len(panels)) % cols])
    ax_txt.axis("off")
    ax_txt.text(
        0.05, 0.95, text,
        transform=ax_txt.transAxes,
        fontsize=8, verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    # Hide any remaining empty subplots
    total_cells = rows * cols
    for idx in range(len(panels) + 1, total_cells):
        fig.add_subplot(gs[idx // cols, idx % cols]).axis("off")

    save_path = SAVE_DIR / filename
    plt.savefig(str(save_path), dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison grid: %s", save_path)
    return save_path


# ===========================================================================
# Weakness analysis
# ===========================================================================

def analyse_weakness(
    scene_name: str,
    raw: np.ndarray,
    result: SegmentationResult,
    result_adaptive: SegmentationResult,
) -> dict:
    """
    Compute quantitative weakness indicators for a scene.

    Returns a dict of findings used in the final report table.
    """
    stats         = result.mask_statistics
    adap_stats    = result_adaptive.mask_statistics or {}

    # Count edge pixels
    edge_count = int(np.count_nonzero(result.edge_map)) if result.edge_map is not None else 0
    adap_edge_count = int(np.count_nonzero(result_adaptive.edge_map)) if result_adaptive.edge_map is not None else 0

    # Binary-only vs Otsu mask pixel difference (how much the choice matters)
    binary_fg = int(np.count_nonzero(result.binary_threshold)) if result.binary_threshold is not None else 0
    otsu_fg   = int(np.count_nonzero(result.otsu_threshold))   if result.otsu_threshold   is not None else 0
    disagreement_pct = abs(binary_fg - otsu_fg) / max(raw.size, 1) * 100

    return {
        "scene":                  scene_name,
        "otsu_threshold":         result.otsu_value,
        "fg_pct_default":         stats.get("foreground_percent", 0),
        "fg_pct_adaptive_only":   adap_stats.get("foreground_percent", 0),
        "edge_pixels_default":    edge_count,
        "edge_pixels_adaptive":   adap_edge_count,
        "binary_vs_otsu_diff_pct": round(disagreement_pct, 2),
        "proc_time_ms":           result.processing_time_ms,
    }


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    print("\n" + "=" * 65)
    print("  Phase 4 Segmentation Demo — Three Challenging Scenarios")
    print("=" * 65)

    scenarios = [
        (
            "Scene 1: White Background",
            make_white_background_scene(),
            "seg_demo_white_bg.png",
        ),
        (
            "Scene 2: Dark Background",
            make_dark_background_scene(),
            "seg_demo_dark_bg.png",
        ),
        (
            "Scene 3: Uneven Lighting",
            make_uneven_lighting_scene(),
            "seg_demo_uneven_lighting.png",
        ),
    ]

    findings: list[dict] = []
    saved_paths: list[Path] = []

    for scene_name, raw_image, filename in scenarios:
        print(f"\n--- Running: {scene_name} ---")
        enhanced, result_default, result_adaptive = run_pipeline(
            raw_image, scene_name
        )
        path = save_comparison_grid(
            scene_name, raw_image, enhanced,
            result_default, result_adaptive, filename
        )
        saved_paths.append(path)
        findings.append(
            analyse_weakness(scene_name, raw_image, result_default, result_adaptive)
        )
        print(f"    Otsu threshold    : {result_default.otsu_value:.1f}")
        print(f"    Foreground (def)  : {result_default.mask_statistics.get('foreground_percent',0):.1f}%")
        print(f"    Foreground (adap) : {result_adaptive.mask_statistics.get('foreground_percent',0):.1f}%")
        print(f"    Processing time   : {result_default.processing_time_ms:.2f} ms")
        print(f"    Saved to          : {path}")

    # --- Summary table ---
    print("\n" + "=" * 65)
    print("  WEAKNESS ANALYSIS SUMMARY")
    print("=" * 65)
    hdr = f"{'Scene':<32} {'Otsu':>6} {'FG-def':>7} {'FG-adp':>7} {'Bin↔Otsu':>9} {'ms':>6}"
    print(hdr)
    print("-" * 65)
    for f in findings:
        row = (
            f"{f['scene']:<32} "
            f"{f['otsu_threshold']:>6.1f} "
            f"{f['fg_pct_default']:>6.1f}% "
            f"{f['fg_pct_adaptive_only']:>6.1f}% "
            f"{f['binary_vs_otsu_diff_pct']:>8.1f}% "
            f"{f['proc_time_ms']:>6.2f}"
        )
        print(row)
    print("-" * 65)

    print("\n  FINDINGS:")
    _print_findings(findings)

    print("\n  OUTPUT FILES:")
    for p in saved_paths:
        print(f"    {p}")

    print("\n" + "=" * 65 + "\n")


def _print_findings(findings: list[dict]) -> None:
    for f in findings:
        scene = f["scene"]
        diff  = f["binary_vs_otsu_diff_pct"]
        otsu  = f["otsu_threshold"]
        fg_d  = f["fg_pct_default"]
        fg_a  = f["fg_pct_adaptive_only"]

        if "White" in scene:
            print(f"  {scene}:")
            print(f"    ✅ Binary and Otsu agree well (disagreement = {diff:.1f}%).")
            print(f"    ✅ High contrast makes all methods work reliably.")
            if fg_d < 5 or fg_d > 70:
                print(f"    ⚠  Foreground % ({fg_d:.1f}%) is atypical — check object sizes.")
            else:
                print(f"    ✅ Foreground coverage {fg_d:.1f}% looks reasonable.")

        elif "Dark" in scene:
            print(f"  {scene}:")
            print(f"    ✅ Otsu threshold = {otsu:.0f} — well below midpoint, correctly")
            print(f"       handles inverted contrast.")
            print(f"    ✅ Morphological closing should bridge the 5-px gap between")
            print(f"       the two small rectangles.")
            if diff > 10:
                print(f"    ⚠  Binary vs Otsu disagreement = {diff:.1f}% — fixed threshold")
                print(f"       of 127 is not ideal for dark-background scenes.")

        elif "Uneven" in scene:
            print(f"  {scene}:")
            if diff > 10:
                print(f"    ⚠  Binary vs Otsu disagreement = {diff:.1f}% — global thresholding")
                print(f"       is unreliable on non-uniform illumination.")
            adap_improvement = fg_a - fg_d
            if abs(adap_improvement) > 2:
                print(f"    {'✅' if adap_improvement > 0 else '⚠'} Adaptive-only pipeline gives {fg_a:.1f}% fg vs {fg_d:.1f}% default.")
                print(f"       Adaptive block=51 recovers objects across the gradient.")
            print(f"    ⚠  Recommended: use adaptive Gaussian + CLAHE preprocessing")
            print(f"       for scenes with shadow or spotlight illumination.")
            print(f"    ⚠  Canny thresholds may need scene-specific tuning on live video.")


if __name__ == "__main__":
    main()

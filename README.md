# Real-Time Object Detection and Measurement

> **Academic Computer Vision Project**
> Haramaya University — Computer Science Department

---

## Table of Contents

1. [Project Description](#1-project-description)
2. [Project Objectives](#2-project-objectives)
3. [Technology Stack](#3-technology-stack)
4. [Project Architecture](#4-project-architecture)
5. [Installation Requirements](#5-installation-requirements)
6. [Virtual Environment Setup](#6-virtual-environment-setup)
7. [Dependency Installation](#7-dependency-installation)
8. [Running the Application](#8-running-the-application)
9. [Running Tests](#9-running-tests)
10. [Development Roadmap](#10-development-roadmap)
11. [Phase 2: Camera and Video Acquisition](#phase-2-camera-and-video-acquisition)
12. [Phase 3: Image Preprocessing and Enhancement](#phase-3-image-preprocessing-and-enhancement)
13. [Phase 4: Image Segmentation and Edge Detection](#phase-4-image-segmentation-and-edge-detection)
14. [Phase 5: Object Detection Using Contours](#phase-5-object-detection-using-contours)
15. [Phase 6: Camera Calibration and Perspective Correction](#phase-6-camera-calibration-and-perspective-correction)
16. [Contributing](#13-contributing)
17. [License](#14-license)

---

## 1. Project Description

This project implements a **Real-Time Object Detection and Measurement System** using classical image processing techniques and deep learning. The system captures live video from a calibrated camera, detects objects in each frame, and computes their physical dimensions (width, height, area) in real-world units (centimetres, millimetres, or inches).

The project is developed as an academic capstone in Computer Vision and Image Processing, following a structured twelve-phase development roadmap.

---

## 2. Project Objectives

- Acquire and process live video streams from a USB or built-in webcam.
- Apply image preprocessing and enhancement pipelines (noise reduction, thresholding, edge detection).
- Segment objects from the background and detect them using contour analysis.
- Calibrate the camera to correct lens distortion and establish a pixel-to-real-world scale.
- Compute accurate physical measurements for detected objects.
- Integrate a YOLO deep learning model for robust object detection and classification.
- Present results through a clean desktop GUI built with PySide6.
- Log all measurements and export results in structured formats (CSV / JSON).

---

## 3. Technology Stack

### Phase 1 — Active Dependencies

| Library | Version | Purpose |
|---|---|---|
| Python | 3.11+ | Core language runtime |
| OpenCV (`opencv-python`) | ≥ 4.9 | Image processing and computer vision |
| NumPy | ≥ 1.26 | Numerical array operations |
| Matplotlib | ≥ 3.8 | Visualization and image analysis |
| PySide6 | ≥ 6.6 | Desktop GUI framework (Qt 6) |
| python-dotenv | ≥ 1.0 | Environment variable management |
| pytest | ≥ 8.0 | Unit testing framework |
| pytest-cov | ≥ 4.1 | Test coverage reporting |

### Future Phases — Planned Dependencies

| Library | Phase | Purpose |
|---|---|---|
| Ultralytics YOLO | Phase 8 | Deep learning object detection |
| PyTorch + TorchVision | Phase 8 | Deep learning backend |
| Pandas | Phase 10 | Measurement data management |
| OpenPyXL | Phase 10 | Excel report export |
| ReportLab | Phase 10 | PDF report generation |

---

## 4. Project Architecture

```
RealTimeObjectMeasurement/
│
├── main.py                     # Application entry point
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git exclusion rules
├── .env.example                # Environment variable template
├── README.md                   # This document
│
├── config/
│   ├── __init__.py
│   └── settings.py             # Centralised application configuration
│
├── src/
│   ├── __init__.py
│   │
│   ├── camera/                 # Phase 2 — Video acquisition ✅
│   │   ├── __init__.py         # Public API
│   │   ├── camera_config.py    # Centralised constants
│   │   ├── exceptions.py       # Custom exception hierarchy
│   │   ├── camera_manager.py   # Live webcam capture
│   │   ├── video_source.py     # Recorded video file playback
│   │   ├── image_source.py     # Static image loading
│   │   ├── frame_manager.py    # Frame validation and metadata
│   │   └── preview.py          # Development OpenCV preview
│   │
│   ├── preprocessing/          # Phase 3 — Image enhancement ✅
│   │   ├── __init__.py         # Public API (15 exported names)
│   │   ├── exceptions.py       # PreprocessingError hierarchy
│   │   ├── preprocessing_config.py  # Validated pipeline configuration
│   │   ├── color_converter.py  # ColorConverter — color space conversions
│   │   ├── noise_reduction.py  # NoiseReducer — Gaussian & median blur
│   │   ├── contrast_enhancement.py  # ContrastEnhancer — HEQ & CLAHE
│   │   ├── image_normalizer.py # ImageNormalizer — min-max normalisation
│   │   ├── preprocessing_engine.py  # PreprocessingEngine — pipeline coordinator
│   │   └── visualizer.py       # PreprocessingVisualizer — dev comparison tool
│   │
│   ├── segmentation/           # Phase 4 — Edge detection & segmentation ✅
│   │   ├── __init__.py         # Public API (17 exported names)
│   │   ├── exceptions.py       # SegmentationError hierarchy
│   │   ├── segmentation_config.py  # Validated pipeline configuration
│   │   ├── thresholding.py     # ThresholdingProcessor — binary, adaptive, Otsu
│   │   ├── edge_detector.py    # EdgeDetector — Canny + optional Sobel
│   │   ├── morphological_operations.py  # MorphologicalProcessor — erode/dilate/open/close
│   │   ├── mask_processor.py   # MaskProcessor — validate, normalise, statistics
│   │   ├── segmentation_engine.py  # SegmentationEngine — pipeline coordinator
│   │   └── segmentation_visualizer.py  # SegmentationVisualizer — dev comparison tool
│   │
│   ├── detection/              # Phase 5 — Contour-based object detection ✅
│   │   ├── __init__.py         # Public API (21 exported names)
│   │   ├── exceptions.py        # DetectionError hierarchy
│   │   ├── detection_config.py  # Validated pipeline configuration
│   │   ├── detection_result.py  # BoundingBox, DetectedObject, DetectionResult
│   │   ├── contour_extractor.py  # ContourExtractor — findContours wrapper
│   │   ├── contour_filter.py     # ContourFilter — noise/size/aspect filtering
│   │   ├── bounding_box.py       # BoundingBoxCalculator — boundingRect wrapper
│   │   ├── object_properties.py  # ObjectPropertyCalculator — property set
│   │   ├── contour_detector.py   # ContourDetector — engine coordinator
│   │   ├── detection_visualizer.py  # DetectionVisualizer — annotated output
│   │   └── detection_pipeline.py  # DetectionPipeline — Phases 3-4-5 wiring
│   │
│   ├── calibration/            # Phase 6 — Camera calibration ✅
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   ├── calibration_config.py
│   │   ├── scale_calibrator.py
│   │   ├── homography_calculator.py
│   │   ├── perspective_corrector.py
│   │   ├── coordinate_transformer.py
│   │   ├── calibration_validator.py
│   │   ├── calibration_profile.py
│   │   ├── calibration_manager.py
│   │   ├── calibration_engine.py
│   │   └── calibration_visualizer.py
│   │
│   ├── measurement/            # Phase 7 — Object measurement engine ✅
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   ├── measurement_config.py
│   │   ├── measurement_result.py
│   │   ├── measurement_converter.py
│   │   ├── measurement_validator.py
│   │   ├── coordinate_measurement.py
│   │   ├── dimension_calculator.py
│   │   ├── area_calculator.py
│   │   ├── perimeter_calculator.py
│   │   ├── measurement_engine.py
│   │   └── measurement_visualizer.py
│   │
│   ├── yolo/                   # Phase 8 — YOLO deep learning integration
│   │   └── __init__.py
│   │
│   ├── interface/              # Phase 9 — PySide6 desktop GUI
│   │   └── __init__.py
│   │
│   └── utils/                  # Shared utilities (logging, env checks)
│       ├── __init__.py
│       ├── logger.py           # Logging configuration
│       └── environment.py      # Dependency and directory verification
│
├── models/                     # YOLO weights and model files (not committed)
│   └── .gitkeep
│
├── datasets/                   # Training and test datasets (not committed)
│   └── .gitkeep
│
├── results/
│   ├── measurements/           # CSV / JSON measurement exports
│   │   └── .gitkeep
│   └── images/                 # Annotated output images
│       └── .gitkeep
│
├── logs/                       # Runtime log files (not committed)
│   └── .gitkeep
│
└── tests/
    ├── __init__.py
    ├── test_environment.py          # Phase 1 environment test suite
    ├── test_camera_manager.py       # Phase 2 — CameraManager unit tests
    ├── test_video_source.py         # Phase 2 — VideoSource unit tests
    ├── test_image_source.py         # Phase 2 — ImageSource unit tests
    ├── test_frame_manager.py        # Phase 2 — FrameManager unit tests
    ├── test_color_converter.py      # Phase 3 — ColorConverter unit tests
    ├── test_noise_reduction.py      # Phase 3 — NoiseReducer unit tests
    ├── test_contrast_enhancement.py # Phase 3 — ContrastEnhancer unit tests
    ├── test_image_normalizer.py     # Phase 3 — ImageNormalizer unit tests
    ├── test_preprocessing_engine.py # Phase 3 — PreprocessingEngine unit tests
    ├── test_thresholding.py         # Phase 4 — ThresholdingProcessor unit tests
    ├── test_edge_detector.py        # Phase 4 — EdgeDetector unit tests
    ├── test_morphological_operations.py  # Phase 4 — MorphologicalProcessor unit tests
    ├── test_mask_processor.py       # Phase 4 — MaskProcessor unit tests
    └── test_segmentation_engine.py  # Phase 4 — SegmentationEngine unit tests
```

### Design Principles

- **Modular architecture** — each subpackage owns a single responsibility.
- **Separation of concerns** — configuration, logic, and I/O are strictly separated.
- **Relative paths via pathlib** — no hardcoded absolute paths anywhere in the codebase.
- **Single configuration source** — `config/settings.py` is the only place where paths, constants, and tunable parameters are defined.
- **Idempotent logging** — `configure_logging()` is safe to call multiple times; handlers are never duplicated.
- **Type hints and docstrings** — every public function and class is documented.

---

## 5. Installation Requirements

Before starting, ensure the following are available on your system:

| Requirement | Minimum Version | Check Command |
|---|---|---|
| Python | 3.11 | `python --version` |
| pip | 23.0 | `pip --version` |
| Git | 2.40 | `git --version` |

> **Windows users:** Python can be installed from [python.org](https://www.python.org/downloads/). Ensure **"Add Python to PATH"** is checked during installation.

---

## 6. Virtual Environment Setup

A virtual environment isolates project dependencies from your system Python installation. Always work inside `.venv`.

### Windows (PowerShell)

```powershell
# Navigate to the project root
cd RealTimeObjectMeasurement

# Create the virtual environment
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Your prompt will change to: (.venv) PS C:\...
```

> **Tip:** If PowerShell blocks script execution, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### Linux / macOS (bash / zsh)

```bash
# Navigate to the project root
cd RealTimeObjectMeasurement

# Create the virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate

# Your prompt will change to: (.venv) user@machine:...
```

### Deactivate (all platforms)

```bash
deactivate
```

---

## 7. Dependency Installation

With the virtual environment **active**, install all Phase 1 dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Verify the installation:

```bash
pip list
```

Expected packages (among others): `opencv-python`, `numpy`, `matplotlib`, `PySide6`, `python-dotenv`, `pytest`.

### Environment Variable Configuration (optional)

```bash
# Copy the example file and edit values as needed
cp .env.example .env
```

The application works correctly without a `.env` file — all settings have sensible defaults.

---

## 8. Running the Application

With the virtual environment active and dependencies installed:

```bash
python main.py
```

Expected output:

```
==================================================
   REAL-TIME OBJECT DETECTION AND
              MEASUREMENT
==================================================

  Application Version : 1.0.0
  Environment         : development
  Organisation        : Haramaya University — Computer Science Department

  [OK  ] Python Environment  (Python 3.11.x)
  [OK  ] OpenCV              (v4.x.x)
  [OK  ] NumPy               (v1.x.x)
  [OK  ] Matplotlib          (v3.x.x)
  [OK  ] PySide6             (v6.x.x)
  [OK  ] Project Directories (All directories present)
  [OK  ] Logging System

  PHASE 1 ENVIRONMENT INITIALIZED SUCCESSFULLY.

==================================================
```

A log file is also written to `logs/application.log`.

---

## 9. Running Tests

With the virtual environment active:

```bash
# Run the full test suite with verbose output
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov=config --cov-report=term-missing

# Run only Phase 1 tests
pytest tests/test_environment.py -v

# Run only Phase 2 tests
pytest tests/test_camera_manager.py tests/test_video_source.py \
       tests/test_image_source.py   tests/test_frame_manager.py -v

# Run a single test class
pytest tests/test_environment.py::TestDependencyImports -v

# Run a single test
pytest tests/test_environment.py::TestLoggingSystem::test_configure_logging_idempotent -v
```

### Expected Test Results (Phase 1 + Phase 2 + Phase 3 + Phase 4)

```
tests/test_environment.py                 49 passed
tests/test_camera_manager.py             ~30 passed
tests/test_video_source.py               ~35 passed
tests/test_image_source.py               ~30 passed
tests/test_frame_manager.py              ~43 passed
tests/test_color_converter.py            ~71 passed
tests/test_noise_reduction.py            ~55 passed
tests/test_contrast_enhancement.py       ~56 passed
tests/test_image_normalizer.py           ~21 passed
tests/test_preprocessing_engine.py       ~81 passed
tests/test_thresholding.py               ~56 passed
tests/test_edge_detector.py              ~37 passed
tests/test_morphological_operations.py   ~44 passed
tests/test_mask_processor.py             ~40 passed
tests/test_segmentation_engine.py        ~63 passed
─────────────────────────────────────────────────────
611 passed in ~8s
```

---

## 10. Development Roadmap

| Phase | Title | Status |
|---|---|---|
| **Phase 1** | Project Setup and Environment Configuration | ✅ **Complete** |
| **Phase 2** | Camera and Video Acquisition | ✅ **Complete** |
| **Phase 3** | Image Preprocessing and Enhancement | ✅ **Complete** |
| **Phase 4** | Image Segmentation and Edge Detection | ✅ **Complete** |
| **Phase 5** | Object Detection Using Contours | ✅ **Complete** |
| **Phase 6** | Camera Calibration and Perspective Correction | ✅ **Complete** |
| **Phase 7** | Object Measurement Engine | ✅ **Complete** |
| **Phase 8** | YOLO Deep Learning Integration | ✅ **Complete** |
| **Phase 9** | Desktop Application Development | ✅ **Complete** |
| **Phase 10** | Data Management and Reporting | ✅ **Complete** |
| **Phase 11** | System Integration and Performance Optimization | ✅ **Complete** |
| Phase 12 | Testing, Evaluation, and Documentation | 🔲 Planned |

---

## Phase 2: Camera and Video Acquisition

Phase 2 delivers a fully modular, hardware-independent acquisition layer that
all future phases consume. It supports live webcam capture, recorded video
playback, and static image loading through a consistent NumPy array interface.

---

### Camera Module Architecture

```
src/camera/
│
├── __init__.py          # Public API — re-exports all classes and exceptions
├── camera_config.py     # Centralised constants (resolution, extensions, keys)
├── exceptions.py        # Custom exception hierarchy
├── camera_manager.py    # CameraManager   — live webcam via cv2.VideoCapture
├── video_source.py      # VideoSource     — recorded video file playback
├── image_source.py      # ImageSource     — static image loading
├── frame_manager.py     # FrameManager    — frame validation and metadata
└── preview.py           # Development preview (OpenCV window, not production GUI)
```

#### Class responsibilities

| Class | File | Responsibility |
|---|---|---|
| `CameraConfig` | `camera_config.py` | Single source of truth for all constants |
| `CameraInitializationError` … | `exceptions.py` | Typed, catchable error hierarchy |
| `CameraManager` | `camera_manager.py` | Open / read / release a webcam device |
| `VideoSource` | `video_source.py` | Open / seek / read a video file |
| `ImageSource` | `image_source.py` | Load / inspect a static image |
| `FrameManager` | `frame_manager.py` | Validate, store, and annotate any frame |
| `FrameMetadata` | `frame_manager.py` | Dataclass carrying per-frame metadata |

#### Exception hierarchy

```
CameraModuleError                  ← catch all Phase 2 errors with this
├── CameraInitializationError      ← device cannot be opened
├── CameraReadError                ← frame retrieval failed
├── VideoSourceError               ← video file error (path / format / EOF)
├── ImageSourceError               ← image file error (path / format / corrupt)
└── FrameAcquisitionError          ← frame validation failed
```

---

### Webcam Requirements

| Requirement | Detail |
|---|---|
| Connection | USB or built-in webcam recognised by the OS |
| Default index | `0` (override via `CAMERA_INDEX` in `.env`) |
| Requested resolution | 1280 × 720 |
| Fallback resolution | 640 × 480 (applied automatically if driver rejects 1280 × 720) |
| Format | BGR uint8 — the native OpenCV format |

---

### Camera Initialisation

```python
from src.camera import CameraManager, CameraInitializationError

manager = CameraManager(camera_index=0, width=1280, height=720)

try:
    manager.open_camera()
except CameraInitializationError as e:
    print(f"Camera unavailable: {e}")
    # fall back to a video file or image

frame = manager.read_frame()   # numpy ndarray, BGR uint8
info  = manager.get_camera_info()
manager.release()

# Preferred — context manager guarantees release
with CameraManager() as cam:
    frame = cam.read_frame()
```

`get_camera_info()` returns:

```python
{
    "camera_index": 0,
    "is_opened": True,
    "width": 1280,
    "height": 720,
    "fps": 30.0,
    "backend": "MSMF",          # Windows Media Foundation
    "requested_width": 1280,
    "requested_height": 720,
}
```

---

### Live Preview Instructions

Start a live webcam preview from the project root with the virtual
environment active:

#### Windows (PowerShell)

```powershell
# Default camera (index 0)
python main.py --preview camera

# Specific camera device
python main.py --preview camera --index 1
```

#### Linux / macOS

```bash
python main.py --preview camera
python main.py --preview camera --index 1
```

**Keyboard controls inside the preview window:**

| Key | Action |
|---|---|
| `Q` or `ESC` | Close the preview and release the camera |
| `S` | Save the current frame to `results/images/` as a PNG |

---

### Recorded Video Loading

```python
from src.camera import VideoSource, VideoSourceError

source = VideoSource()

try:
    source.open_video("path/to/clip.mp4")
except VideoSourceError as e:
    print(f"Cannot open video: {e}")

info = source.get_video_info()
# info keys: filename, width, height, fps, total_frames,
#            duration_seconds, is_opened, is_eof, current_frame

while True:
    frame = source.read_frame()   # None at end-of-file
    if frame is None:
        break

source.release()

# Seek to frame 100
source.open_video("clip.mp4")
source.seek_frame(100)
```

#### Supported video formats

`.mp4` `.avi` `.mov` `.mkv` `.wmv` `.flv` `.webm` `.m4v`

#### Video preview from the command line

```powershell
# Windows
python main.py --preview video path\to\clip.mp4

# Linux / macOS
python main.py --preview video path/to/clip.mp4
```

**Keyboard controls:**

| Key | Action |
|---|---|
| `Q` or `ESC` | Stop playback |
| `S` | Save the current frame to `results/images/` |
| `P` | Pause / resume playback |

---

### Static Image Loading

```python
from src.camera import ImageSource, ImageSourceError

source = ImageSource()

try:
    source.load_image("photo.jpg")
except ImageSourceError as e:
    print(f"Cannot load image: {e}")

image = source.get_image()          # numpy ndarray, BGR uint8
info  = source.get_image_info()
# info keys: filename, width, height, channels, dtype,
#            file_size_bytes, is_loaded

source.release()

# Context manager
with ImageSource() as src:
    src.load_image("photo.png")
    image = src.get_image()
```

#### Supported image formats

`.jpg` `.jpeg` `.png` `.bmp` `.tiff` `.tif`

#### Image preview from the command line

```powershell
# Windows
python main.py --preview image path\to\photo.jpg

# Linux / macOS
python main.py --preview image path/to/photo.jpg
```

**Keyboard controls:**

| Key | Action |
|---|---|
| `Q` or `ESC` | Close the preview |
| `S` | Save a copy to `results/images/` |

---

### Frame Manager

`FrameManager` validates every frame before it enters the processing pipeline
and attaches structured metadata.

```python
from src.camera import CameraManager, FrameManager, FrameAcquisitionError

fm = FrameManager()

with CameraManager() as cam:
    raw = cam.read_frame()
    fm.update(raw)                   # validates and stores

frame = fm.get_frame()               # the stored ndarray
meta  = fm.get_metadata()            # dict

# meta keys: width, height, channels, dtype, timestamp, frame_index
# e.g. {"width": 1280, "height": 720, "channels": 3,
#        "dtype": "uint8", "timestamp": 1700000000.0, "frame_index": 1}

w, h = fm.get_dimensions()           # (1280, 720)
ch   = fm.get_channels()             # 3
idx  = fm.get_frame_index()          # monotonically increasing
fm.reset()                           # clear stored frame and counter
```

`update()` rejects frames that are `None`, not a NumPy array, have zero size,
are not 2-D or 3-D, or have a dtype other than `uint8`.

---

### Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CameraInitializationError: Camera index 0 could not be opened` | No webcam connected, or in use by another application | Connect camera; close other apps (Teams, Zoom, etc.) |
| Preview window opens but shows black frames | Driver initialising | Wait 1–2 seconds; first few frames may be black |
| Requested 1280×720 but driver set 640×480 | Camera does not support 1280×720 | Normal — the fallback resolution is used automatically |
| `VideoSourceError: Unsupported video format '.xyz'` | Unsupported extension | Convert to `.mp4` or `.avi` |
| `ImageSourceError: OpenCV could not read image` | Corrupt file or wrong extension | Verify the file opens in an image viewer |
| `ModuleNotFoundError: No module named 'cv2'` | Virtual environment not active | Run `.\.venv\Scripts\Activate.ps1` (Windows) |

---

### Phase 2 Test Commands

```powershell
# Windows — activate virtual environment first
.\.venv\Scripts\Activate.ps1

# Run only Phase 2 tests
pytest tests/test_camera_manager.py tests/test_video_source.py `
       tests/test_image_source.py   tests/test_frame_manager.py -v

# Run all tests (Phase 1 + Phase 2)
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov=config --cov-report=term-missing

# Run a single test class
pytest tests/test_frame_manager.py::TestFrameManagerUpdate -v
```

```bash
# Linux / macOS
source .venv/bin/activate

pytest tests/test_camera_manager.py tests/test_video_source.py \
       tests/test_image_source.py   tests/test_frame_manager.py -v

pytest tests/ -v
```

**Expected Phase 2 result:**

```
130 passed   (Phase 2 tests)
 49 passed   (Phase 1 tests)
───────────────────────────
179 passed in ~90s
```

---

---

## Phase 3: Image Preprocessing and Enhancement

Phase 3 adds a fully modular, configurable image preprocessing engine that
sits between the Phase 2 acquisition layer and the segmentation stage (Phase 4).
Frames acquired from any Phase 2 source are enhanced before object detection
to improve signal quality, reduce noise, and boost local contrast.

---

### Preprocessing Module Architecture

```
src/preprocessing/
│
├── __init__.py              # Public API — 15 exported names
├── exceptions.py            # PreprocessingError hierarchy
├── preprocessing_config.py  # Validated pipeline configuration dataclass
├── color_converter.py       # ColorConverter — color space conversions
├── noise_reduction.py       # NoiseReducer   — Gaussian & median blur
├── contrast_enhancement.py  # ContrastEnhancer — HEQ & CLAHE
├── image_normalizer.py      # ImageNormalizer  — min-max normalisation
├── preprocessing_engine.py  # PreprocessingEngine — pipeline coordinator
└── visualizer.py            # PreprocessingVisualizer — dev comparison tool
```

#### Class responsibilities

| Class | File | Responsibility |
|---|---|---|
| `PreprocessingConfig` | `preprocessing_config.py` | Validated dataclass; all pipeline toggles and parameters |
| `PreprocessingError` … | `exceptions.py` | Typed exception hierarchy for the preprocessing package |
| `ColorConverter` | `color_converter.py` | BGR↔RGB, BGR/RGB→Gray, Gray→BGR |
| `NoiseReducer` | `noise_reduction.py` | Gaussian blur and median blur |
| `ContrastEnhancer` | `contrast_enhancement.py` | Histogram equalisation and CLAHE |
| `ImageNormalizer` | `image_normalizer.py` | Min-max pixel value normalisation |
| `PreprocessingEngine` | `preprocessing_engine.py` | Coordinates the full pipeline; collects timing stats |
| `PreprocessingVisualizer` | `visualizer.py` | Side-by-side Matplotlib comparison; live OpenCV toggle |

#### Exception hierarchy

```
PreprocessingError                 ← catch all Phase 3 errors with this
├── InvalidImageError              ← None, wrong dtype, bad shape
├── InvalidKernelSizeError         ← even, negative, or oversized kernel
├── InvalidParameterError          ← sigma < 0, clip_limit ≤ 0, bad tile size
├── ColorConversionError           ← wrong channel count, conversion failure
├── NormalizationError             ← degenerate alpha/beta range
└── PipelineConfigurationError     ← incompatible stage combination
```

---

### Implemented Techniques

#### 1. Color Space Conversion

Converts between the color spaces used in the pipeline.  All OpenCV
images are natively BGR; Matplotlib and some ML libraries expect RGB.

| Method | Input → Output | OpenCV call |
|---|---|---|
| `to_grayscale(image)` | BGR → Gray (default) | `COLOR_BGR2GRAY` |
| `to_grayscale(image, source_is_rgb=True)` | RGB → Gray | `COLOR_RGB2GRAY` |
| `bgr_to_rgb(image)` | BGR → RGB | `COLOR_BGR2RGB` |
| `rgb_to_bgr(image)` | RGB → BGR | `COLOR_RGB2BGR` |
| `grayscale_to_bgr(image)` | Gray → BGR | `COLOR_GRAY2BGR` |

**Why:** Object detectors and measurement algorithms often work on
grayscale.  Converting early in the pipeline reduces downstream
computation by one-third (one channel instead of three).

---

#### 2. Gaussian Filtering

Smooths the image by convolving it with a Gaussian kernel.  Reduces
Gaussian noise (sensor noise, slight motion blur) while preserving
large-scale structures.

```python
from src.preprocessing import NoiseReducer

reducer = NoiseReducer()
result  = reducer.gaussian_filter(frame, kernel_size=(5, 5), sigma_x=0.0)
```

**Key parameters:**

| Parameter | Default | Notes |
|---|---|---|
| `kernel_size` | `(5, 5)` | Odd integer tuple; larger → more blur |
| `sigma_x` | `0.0` | `0` → OpenCV derives from kernel size |
| `sigma_y` | `0.0` | `0` → copies `sigma_x` |

**Why:** Gaussian noise from camera sensors degrades edge detection.
Gaussian filtering attenuates this noise with minimal boundary smearing.

---

#### 3. Median Filtering

Replaces each pixel with the median value of its neighbourhood.
Particularly effective against salt-and-pepper (impulse) noise because
it discards extreme outliers entirely.

```python
result = reducer.median_filter(frame, kernel_size=5)
```

**Key parameters:**

| Parameter | Default | Notes |
|---|---|---|
| `kernel_size` | `5` | Odd integer; must meet OpenCV requirements |

**Why:** Lighting irregularities and sensor dead pixels produce
salt-and-pepper noise. Median filtering removes these without blurring
edges as heavily as Gaussian.

---

#### 4. Histogram Equalisation

Redistributes pixel intensities to cover the full 0-255 range, boosting
global contrast.

```python
from src.preprocessing import ContrastEnhancer

enhancer = ContrastEnhancer()
eq       = enhancer.histogram_equalization(gray_frame)   # or BGR input
```

**Behaviour:** Works on grayscale images.  BGR input is automatically
converted to grayscale before equalisation.  Returns a 2-D grayscale array.

**Why:** Images captured in poor lighting have narrow histograms.
Global equalisation redistributes them to maximise visible detail.

**Limitation:** Can over-amplify background noise in already well-lit
images.  Prefer CLAHE for those cases.

---

#### 5. CLAHE (Contrast Limited Adaptive Histogram Equalisation)

Divides the image into small tiles and equalises each tile independently,
with a clip limit to cap the amplification and suppress noise.

```python
# Grayscale
result = enhancer.apply_clahe(gray_frame, clip_limit=2.0, tile_grid_size=(8, 8))

# BGR color — CLAHE is applied to the L channel in CIELAB space;
# hue and saturation are fully preserved
result = enhancer.apply_clahe(bgr_frame)
```

**Key parameters:**

| Parameter | Default | Notes |
|---|---|---|
| `clip_limit` | `2.0` | Higher → more contrast, more noise risk |
| `tile_grid_size` | `(8, 8)` | Smaller tiles → stronger local enhancement |

**Performance:** CLAHE objects are **cached** by `(clip_limit, tile_w, tile_h)`
so the same OpenCV object is reused across frames.

**Why:** Real-world measurement scenes often have simultaneously dark and
bright regions.  Global equalisation cannot handle both; CLAHE adapts to
each local region.

---

#### 6. Image Normalisation

Scales pixel values to a target range using min-max normalisation.
Useful as a final step to ensure consistent input ranges for downstream
stages.

```python
from src.preprocessing import ImageNormalizer

normalizer = ImageNormalizer()
result     = normalizer.normalize(image, alpha=0.0, beta=255.0)
```

**Key parameters:**

| Parameter | Default | Notes |
|---|---|---|
| `alpha` | `0.0` | Lower bound of output range |
| `beta` | `255.0` | Upper bound; must be > `alpha` |

**Why:** Preprocessing stages can shift the effective intensity range.
Normalisation re-anchors the range to [0, 255] before the frame reaches
the segmentation stage.

---

### Processing Pipeline

Stages execute in this fixed order.  Each stage is independently
toggled; unused stages are skipped with zero overhead.

```
Input Frame (BGR uint8)
       │
       ▼
① Grayscale Conversion      enable_grayscale=True/False
       │
       ▼
② Noise Reduction           enable_gaussian=True  ← one filter, not both
                             enable_median=False
       │
       ▼
③ Contrast Enhancement      enable_histogram_eq=False  ← one enhancer, not both
                             enable_clahe=True
       │
       ▼
④ Min-Max Normalisation     enable_normalization=False
       │
       ▼
Enhanced Output (uint8)
```

**Default pipeline:** Grayscale → Gaussian(5×5) → CLAHE(clip=2.0, tile=8×8)

---

### Quick Start

```python
from src.preprocessing import PreprocessingEngine, PreprocessingConfig

# Default pipeline — grayscale → Gaussian → CLAHE
engine = PreprocessingEngine()
result = engine.process_frame(bgr_frame)

# Custom pipeline — grayscale + median + CLAHE at clip=3
cfg = PreprocessingConfig(
    enable_gaussian=False,
    enable_median=True,
    median_kernel_size=5,
    enable_clahe=True,
    clahe_clip_limit=3.0,
    clahe_tile_grid_size=(16, 16),
)
engine = PreprocessingEngine(config=cfg)
result = engine.process_frame(bgr_frame)

# Pipeline statistics
info = engine.get_processing_info()
# info["average_processing_time_ms"]  → e.g. 1.3
# info["last_stages_applied"]         → ["grayscale", "median(5)", "clahe(...)"]
```

---

### Integrating with Phase 2 Camera Sources

The preprocessing engine accepts frames from any Phase 2 source.  The
two modules are fully independent — no camera logic inside the engine.

```python
from src.camera import CameraManager, FrameManager
from src.preprocessing import PreprocessingEngine

engine = PreprocessingEngine()
fm     = FrameManager()

with CameraManager() as cam:
    while True:
        raw   = cam.read_frame()
        if raw is None:
            break
        fm.update(raw)                       # Phase 2: validate & store
        processed = engine.process_frame(raw)  # Phase 3: enhance
        # pass `processed` to Phase 4 segmentation
```

**VideoSource and ImageSource work identically:**

```python
from src.camera import VideoSource
from src.preprocessing import PreprocessingEngine

engine = PreprocessingEngine()
source = VideoSource()
source.open_video("clip.mp4")

while True:
    frame = source.read_frame()
    if frame is None:
        break
    enhanced = engine.process_frame(frame)
```

---

### Before-and-After Comparison (Matplotlib)

```python
from src.preprocessing.visualizer import PreprocessingVisualizer

viz = PreprocessingVisualizer()
viz.show_comparison(bgr_frame)                    # opens Matplotlib window

# Save to file without displaying
from pathlib import Path
viz.show_comparison(bgr_frame, save_path=Path("results/images/comparison.png"), show=False)
```

The comparison grid shows seven panels:
1. Original (BGR)
2. Grayscale
3. Gaussian Blur (5×5)
4. Median Blur (k=5)
5. Histogram Equalisation
6. CLAHE (Grayscale)
7. CLAHE (Color via LAB)

---

### Live Camera Preprocessing Preview

```python
from src.camera import CameraManager
from src.preprocessing.visualizer import PreprocessingVisualizer
from src.preprocessing import PreprocessingEngine

engine = PreprocessingEngine()
viz    = PreprocessingVisualizer(engine=engine)

with CameraManager() as cam:
    viz.live_preview(cam)        # opens OpenCV window
```

**Keyboard controls:**

| Key | Action |
|---|---|
| `T` | Toggle between original and processed view |
| `S` | Save the current display frame to `results/images/` |
| `Q` or `ESC` | Close the preview |

---

### Phase 3 Test Commands

```powershell
# Windows — activate virtual environment first
.\.venv\Scripts\Activate.ps1

# Run only Phase 3 tests
pytest tests/test_color_converter.py `
       tests/test_noise_reduction.py `
       tests/test_contrast_enhancement.py `
       tests/test_image_normalizer.py `
       tests/test_preprocessing_engine.py -v

# Run all tests (Phase 1 + Phase 2 + Phase 3)
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov=config --cov-report=term-missing

# Run a specific test class
pytest tests/test_preprocessing_engine.py::TestProcessFrame -v
pytest tests/test_contrast_enhancement.py::TestApplyClahe -v
```

```bash
# Linux / macOS
source .venv/bin/activate

pytest tests/test_color_converter.py \
       tests/test_noise_reduction.py \
       tests/test_contrast_enhancement.py \
       tests/test_image_normalizer.py \
       tests/test_preprocessing_engine.py -v

pytest tests/ -v
```

**Expected Phase 3 result:**

```
tests/test_color_converter.py          71 passed
tests/test_noise_reduction.py          55 passed
tests/test_contrast_enhancement.py     56 passed
tests/test_image_normalizer.py         21 passed
tests/test_preprocessing_engine.py     81 passed
─────────────────────────────────────────────────
284 passed   (Phase 3 tests alone)
371 passed   (all phases combined)
```

---

## 13. Contributing

This is an academic project developed by Computer Science students at Haramaya University. Contributions follow the phase-by-phase development plan above.

**Branch naming convention:**

```
phase-2/camera-acquisition
phase-3/preprocessing
feature/<short-description>
fix/<short-description>
```

**Before committing:**

```bash
pytest tests/ -v          # All tests must pass
python main.py            # Entry point must exit 0
```

---

## 14. License

This project is developed for academic purposes at Haramaya University.
All rights reserved © 2024–2025 — Computer Science Department, Haramaya University.

---

## Phase 4: Image Segmentation and Edge Detection

Phase 4 adds a fully modular, configurable segmentation engine that sits
between the Phase 3 preprocessing layer and the Phase 5 contour-based
object detection layer.  Frames from any Phase 2 acquisition source, once
enhanced by Phase 3, are segmented into foreground and background and their
boundaries are located as edge maps.

---

### What Is Image Segmentation?

Image segmentation is the process of partitioning an image into meaningful
regions so that subsequent algorithms can reason about individual objects
rather than the entire scene.  For object measurement the most important
output is a **binary mask** — a single-channel image where every pixel is
either 0 (background) or 255 (foreground).

Segmentation precedes measurement: before you can measure an object's width
you must first know which pixels belong to it.

---

### Segmentation Module Architecture

```
src/segmentation/
│
├── __init__.py                 # Public API — 17 exported names
├── exceptions.py               # SegmentationError hierarchy
├── segmentation_config.py      # Validated pipeline configuration dataclass
├── thresholding.py             # ThresholdingProcessor — binary, adaptive, Otsu
├── edge_detector.py            # EdgeDetector — Canny + optional Sobel
├── morphological_operations.py # MorphologicalProcessor — erode, dilate, open, close
├── mask_processor.py           # MaskProcessor — validate, normalise, statistics
├── segmentation_engine.py      # SegmentationEngine — pipeline coordinator
└── segmentation_visualizer.py  # SegmentationVisualizer — dev comparison tool
```

#### Class responsibilities

| Class | File | Responsibility |
|---|---|---|
| `SegmentationConfig` | `segmentation_config.py` | Validated dataclass; all pipeline toggles and parameters |
| `SegmentationError` … | `exceptions.py` | Typed exception hierarchy for the segmentation package |
| `ThresholdingProcessor` | `thresholding.py` | Binary, adaptive mean/Gaussian, and Otsu thresholding |
| `EdgeDetector` | `edge_detector.py` | Canny edge detection (primary) and Sobel (optional) |
| `MorphologicalProcessor` | `morphological_operations.py` | Erosion, dilation, opening, closing with kernel cache |
| `MaskProcessor` | `mask_processor.py` | Mask validation, normalisation, and foreground statistics |
| `SegmentationEngine` | `segmentation_engine.py` | Coordinates the full pipeline; collects timing stats |
| `SegmentationResult` | `segmentation_engine.py` | Dataclass carrying all stage outputs and diagnostics |
| `SegmentationVisualizer` | `segmentation_visualizer.py` | Side-by-side Matplotlib comparison; live OpenCV preview |

#### Exception hierarchy

```
SegmentationError                  ← catch all Phase 4 errors with this
├── InvalidImageError              ← None, wrong dtype, bad shape
├── InvalidThresholdError          ← bad threshold values, invalid block sizes
├── InvalidKernelError             ← kernel size ≤ 0, invalid shape, bad iterations
├── InvalidMaskError               ← non-binary values, dimension mismatch
├── EdgeDetectionError             ← OpenCV Canny returned unexpected output
└── SegmentationConfigError        ← incompatible configuration values
```

---

### Implemented Techniques

#### 1. Binary Thresholding

Converts a grayscale image to binary by comparing each pixel against a
fixed threshold value.  Pixels above the threshold become 255 (foreground);
pixels at or below become 0 (background).

```python
from src.segmentation import ThresholdingProcessor, SegmentationConfig
import cv2

cfg = SegmentationConfig(threshold_value=127)
tp  = ThresholdingProcessor(cfg)

binary = tp.binary_threshold(gray_image)
```

Five threshold type variants are supported via the `threshold_type`
parameter:

| Constant | Behaviour |
|---|---|
| `cv2.THRESH_BINARY` | Above → max_value, below → 0 |
| `cv2.THRESH_BINARY_INV` | Inverted binary |
| `cv2.THRESH_TRUNC` | Above → threshold value, below unchanged |
| `cv2.THRESH_TOZERO` | Below → 0, above unchanged |
| `cv2.THRESH_TOZERO_INV` | Inverted to-zero |

**Why:** Binary thresholding is the simplest and fastest segmentation
method.  It works well on images with consistent, controlled lighting
where foreground and background have distinct and stable intensity ranges.

**Limitation:** Sensitive to lighting variation.  On images with uneven
illumination it tends to misclassify pixels in shadowed regions.

---

#### 2. Adaptive Thresholding

Computes a threshold for each pixel individually by analysing its local
neighbourhood, making it robust against uneven illumination.

```python
# Adaptive mean — neighbourhood mean minus constant C
result = tp.adaptive_mean_threshold(gray_image, block_size=11, c=2.0)

# Adaptive Gaussian — Gaussian-weighted mean minus constant C
result = tp.adaptive_gaussian_threshold(gray_image, block_size=11, c=2.0)
```

**Parameters:**

| Parameter | Description | Default |
|---|---|---|
| `block_size` | Neighbourhood size (must be odd and > 1) | `11` |
| `c` | Constant subtracted from the mean | `2.0` |
| `adaptive_method` | `ADAPTIVE_THRESH_MEAN_C` or `ADAPTIVE_THRESH_GAUSSIAN_C` | Gaussian |

**Why:** Object measurement scenes often include non-uniform lighting
(shadows, reflections).  Adaptive thresholding correctly segments regions
that global thresholding would mis-classify.

---

#### 3. Otsu Thresholding

Automatically determines the optimal threshold value by analysing the full
image histogram and maximising inter-class variance between foreground and
background.  No manual threshold value is required.

```python
binary_mask, threshold_value = tp.otsu_threshold(gray_image)
print(f"Computed threshold: {threshold_value:.1f}")
```

**Why:** Otsu is the preferred default for real-time operation because it
adapts to the actual pixel distribution of each frame without requiring
manual calibration.  It performs best on images with bimodal histograms
(clear foreground/background separation).

---

#### 4. Canny Edge Detection

Locates object boundaries by finding transitions in pixel intensity using
the Canny multi-stage algorithm:
1. Gaussian smoothing (via the Sobel aperture) to suppress noise.
2. Sobel gradient computation in X and Y.
3. Non-maximum suppression to thin edge lines to one pixel.
4. Hysteresis thresholding to extend strong edges through weak ones.

```python
from src.segmentation import EdgeDetector, SegmentationConfig

cfg = SegmentationConfig(canny_lower=50, canny_upper=150)
ed  = EdgeDetector(cfg)

edge_map = ed.detect_canny_edges(gray_image)
```

**Parameters:**

| Parameter | Description | Default |
|---|---|---|
| `canny_lower` | Lower hysteresis threshold | `50` |
| `canny_upper` | Upper hysteresis threshold (must be > lower) | `150` |
| `canny_aperture` | Sobel kernel aperture: 3, 5, or 7 | `3` |
| `canny_l2_gradient` | Use L2 norm (more accurate, slightly slower) | `False` |

**Why:** Canny is the standard edge detector in object measurement
pipelines.  It produces thin, well-localised edges and is significantly
more accurate than simpler gradient operators.

A Sobel edge detector is also provided for comparison via
`EdgeDetector.detect_sobel_edges()`, but it is not part of the main
pipeline.

---

#### 5. Morphological Erosion

Shrinks foreground regions by sliding a structuring element over the image
and replacing each pixel with the minimum value in the neighbourhood.

```python
from src.segmentation import MorphologicalProcessor

mp = MorphologicalProcessor()
eroded = mp.erode(binary_mask, kernel_width=5, kernel_height=5)
```

**Effect:** Removes small isolated noise blobs (smaller than the kernel)
and separates objects that are touching at a narrow bridge.

---

#### 6. Morphological Dilation

Expands foreground regions by replacing each pixel with the maximum value
in the structuring element neighbourhood.

```python
dilated = mp.dilate(binary_mask, kernel_width=5, kernel_height=5)
```

**Effect:** Bridges small gaps between nearby components and fills thin
holes inside foreground regions.

---

#### 7. Morphological Opening

Opening = erosion followed by dilation with the same structuring element.

```python
opened = mp.opening(binary_mask)
```

**Effect:** Removes small foreground noise while preserving the shape and
area of larger objects.  Applied *before* closing in the standard cleanup
sequence.

**Uses** `cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)`.

---

#### 8. Morphological Closing

Closing = dilation followed by erosion with the same structuring element.

```python
closed = mp.closing(binary_mask)
```

**Effect:** Fills small holes and narrow gaps inside foreground regions
without significantly changing the outer boundary.  Applied *after*
opening in the standard cleanup sequence.

**Uses** `cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)`.

**Supported kernel shapes** for all morphological operations:

| Constant | Description |
|---|---|
| `cv2.MORPH_RECT` | Filled rectangle (default) |
| `cv2.MORPH_ELLIPSE` | Filled ellipse — rounder boundaries |
| `cv2.MORPH_CROSS` | Cross / plus shape |

---

### Segmentation Processing Pipeline

Two workflows operate **independently** and can be used together or apart.

#### Binary Mask Workflow

```
Enhanced Grayscale Image (from PreprocessingEngine)
        │
        ▼
  ┌─────────────────────────────────────┐
  │  Thresholding (choose one or more)  │
  │  • Binary (fixed threshold)         │
  │  • Adaptive Mean                    │
  │  • Adaptive Gaussian                │
  │  • Otsu (auto threshold) ◄ default  │
  └─────────────────────────────────────┘
        │   primary mask (Otsu if enabled)
        ▼
  Morphological Opening     (enable_opening=True)
        │
        ▼
  Morphological Closing     (enable_closing=True)
        │
        ▼
  Clean Binary Mask  →  result.binary_mask
```

#### Edge Detection Workflow (independent)

```
Enhanced Grayscale Image
        │
        ▼
  Canny Edge Detection
        │
        ▼
  Edge Map  →  result.edge_map
```

Both workflows are executed by a single call to `segment_image()`.  All
intermediate outputs (each thresholding method's result, the opened mask,
the closed mask) are retained in the `SegmentationResult` for inspection
and visualisation.

---

### Quick Start

```python
from src.preprocessing import PreprocessingEngine
from src.segmentation  import SegmentationEngine, SegmentationConfig

# Default pipeline — all thresholding methods + Canny + opening + closing
pre_engine = PreprocessingEngine()
seg_engine = SegmentationEngine()

# --- Static image ---
import cv2
bgr_frame = cv2.imread("photo.jpg")

enhanced = pre_engine.process_frame(bgr_frame)   # → 2-D grayscale uint8
result   = seg_engine.segment_image(enhanced)

mask  = result.binary_mask     # clean binary mask (uint8, values 0/255)
edges = result.edge_map        # Canny edge map   (uint8, values 0/255)
stats = result.mask_statistics
print(f"Foreground: {stats['foreground_percent']:.1f}%")
print(f"Stages: {result.stages_applied}")
print(f"Time:   {result.processing_time_ms:.2f} ms")
```

Custom configuration example:

```python
cfg = SegmentationConfig(
    enable_binary=False,
    enable_adaptive=False,
    enable_otsu=True,
    canny_lower=30,
    canny_upper=90,
    morph_kernel_width=7,
    morph_kernel_height=7,
    morph_kernel_shape=cv2.MORPH_ELLIPSE,
    morph_iterations=2,
)
seg_engine = SegmentationEngine(cfg)
result = seg_engine.segment_image(enhanced)
```

---

### How to Run Phase 4 Tests

```powershell
# Windows — activate virtual environment first
.\.venv\Scripts\Activate.ps1

# Run only Phase 4 tests
pytest tests/test_thresholding.py `
       tests/test_edge_detector.py `
       tests/test_morphological_operations.py `
       tests/test_mask_processor.py `
       tests/test_segmentation_engine.py -v

# Run all tests (Phase 1 through Phase 4)
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov=config --cov-report=term-missing

# Run a single test class
pytest tests/test_thresholding.py::TestOtsuThreshold -v
pytest tests/test_segmentation_engine.py::TestBinaryThresholdingPipeline -v
```

```bash
# Linux / macOS
source .venv/bin/activate

pytest tests/test_thresholding.py \
       tests/test_edge_detector.py \
       tests/test_morphological_operations.py \
       tests/test_mask_processor.py \
       tests/test_segmentation_engine.py -v
```

**Expected Phase 4 results:**

```
tests/test_thresholding.py                 ~56 passed
tests/test_edge_detector.py                ~37 passed
tests/test_morphological_operations.py     ~44 passed
tests/test_mask_processor.py               ~40 passed
tests/test_segmentation_engine.py          ~63 passed
─────────────────────────────────────────────────────
~240 passed   (Phase 4 tests alone)
 611 passed   (all phases combined, 7.98 s)
```

---

### How to Visualize Segmentation Results

#### Static Matplotlib Comparison

```python
from src.segmentation import SegmentationVisualizer, SegmentationEngine
import cv2

engine = SegmentationEngine()
viz    = SegmentationVisualizer(engine)

gray_frame = cv2.imread("photo.jpg", cv2.IMREAD_GRAYSCALE)

# Display eight-panel comparison in a Matplotlib window
viz.show_comparison(gray_frame)

# Save to file without displaying
from pathlib import Path
viz.show_comparison(
    gray_frame,
    save_path=Path("results/images/seg_comparison.png"),
    show=False,
)

# Or use the convenience method
saved_path = viz.save_comparison(gray_frame)
print(f"Saved to: {saved_path}")
```

The comparison grid displays eight panels:
1. Original image
2. Binary threshold
3. Adaptive mean threshold
4. Adaptive Gaussian threshold
5. Otsu threshold (with computed threshold value shown in title)
6. Canny edge map
7. Morphological opening
8. Morphological closing

#### Live Camera Preview

```python
from src.camera import CameraManager
from src.segmentation import SegmentationVisualizer, SegmentationEngine

engine = SegmentationEngine()
viz    = SegmentationVisualizer(engine)

with CameraManager() as cam:
    viz.live_preview(cam)
```

**Keyboard controls in live preview:**

| Key | Action |
|---|---|
| `N` | Cycle to the next segmentation view |
| `S` | Save the current display frame to `results/images/` |
| `Q` or `ESC` | Close the preview |

Views cycle through: Original → Binary Threshold → Adaptive Gaussian →
Otsu → Canny Edges → Morphological Opening → Clean Mask.

---

### How to Integrate with Phase 3

The segmentation engine accepts the output of `PreprocessingEngine.process_frame()`
directly with no adaptation required.  The two modules are fully independent —
no camera logic inside the segmentation engine and no segmentation logic
inside the preprocessing engine.

```python
from src.camera       import CameraManager
from src.preprocessing import PreprocessingEngine
from src.segmentation  import SegmentationEngine

pre_engine = PreprocessingEngine()   # Phase 3
seg_engine = SegmentationEngine()    # Phase 4

with CameraManager() as cam:
    while True:
        raw      = cam.read_frame()          # Phase 2: acquire
        if raw is None:
            break
        enhanced = pre_engine.process_frame(raw)   # Phase 3: enhance
        result   = seg_engine.segment_image(enhanced)  # Phase 4: segment

        mask  = result.binary_mask
        edges = result.edge_map
        # pass mask and edges to Phase 5: contour detection
```

**VideoSource and ImageSource work identically:**

```python
from src.camera import ImageSource
from src.preprocessing import PreprocessingEngine
from src.segmentation  import SegmentationEngine

pre_engine = PreprocessingEngine()
seg_engine = SegmentationEngine()

with ImageSource() as src:
    src.load_image("object.jpg")
    raw      = src.get_image()
    enhanced = pre_engine.process_frame(raw)
    result   = seg_engine.segment_image(enhanced)
```

---

### Phase 4 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `InvalidThresholdError: block_size must be > 1` | Adaptive block size is 0 or 1 | Use an odd integer ≥ 3 |
| `InvalidThresholdError: upper_threshold must be strictly greater` | Canny thresholds equal or inverted | Ensure `canny_upper > canny_lower` |
| `InvalidKernelError: kernel width must be >= 1` | Kernel dimension set to 0 | Use a positive integer |
| `InvalidMaskError: mask contains non-binary pixel values` | Raw threshold output passed without normalising | Call `MaskProcessor.normalize_mask()` first |
| Binary mask all zeros | Threshold value too high for image content | Lower `threshold_value` or use Otsu |
| No edges detected | Canny thresholds too high for the image gradient | Lower `canny_lower` and `canny_upper` |
| Noise in mask not removed | Opening kernel too small | Increase `morph_kernel_width` / `morph_kernel_height` |
| Object boundaries lost after morphology | Kernel too large | Reduce kernel size or `morph_iterations` |

---

### Phase 4 Test Commands Summary

```powershell
# Full test suite — all four phases
pytest tests/ -v

# Phase 4 tests only
pytest tests/test_thresholding.py tests/test_edge_detector.py `
       tests/test_morphological_operations.py tests/test_mask_processor.py `
       tests/test_segmentation_engine.py -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing -q
```

---


---

## Phase 5: Object Detection Using Contours

Phase 5 adds a fully modular, configurable contour-based object detection
engine that consumes the binary mask produced by Phase 4 and produces
structured, pixel-based object records for the future measurement layer
(Phase 7).  Every detected object receives a bounding box, a unique
within-frame ID, and a full set of geometric properties — all expressed
in pixels.  No physical units (cm, mm, inches) are produced in this phase;
pixel-to-real-world conversion happens in Phases 6–7 after camera
calibration.

---

### What Is Contour Detection?

A **contour** is the closed curve that traces the boundary of a
connected foreground region in a binary image.  After Phase 4 has
separated objects (foreground = 255) from the background (= 0), contour
detection finds the outline of every object.  Each closed contour is
one candidate object: its area, perimeter, and bounding rectangle can
then be measured directly from the pixel coordinates.

Contours are extracted with `cv2.findContours`, validated and filtered
to remove noise, and converted into bounding boxes and property records.

---

### How Binary Masks Are Used

The Phase 5 engine accepts exactly one input: the 2-D uint8 binary mask
from `SegmentationEngine.segment_image()` (`SegmentationResult.binary_mask`).

1. The mask is validated (2-D, uint8, non-empty).
2. `cv2.findContours` walks the foreground boundaries.  Any non-zero
   pixel is treated as foreground, so both 0/255 and 0/1 valued masks
   work.
3. The **external** contours (`cv2.RETR_EXTERNAL`) are extracted by
   default, so each object yields exactly one contour regardless of
   internal holes.
4. The original mask is never modified.

---

### How Contours Are Extracted

| Parameter | Default | Description |
|---|---|---|
| `retrieval_mode` | `cv2.RETR_EXTERNAL` | External contours only (configurable: `RETR_LIST`, `RETR_CCOMP`, `RETR_TREE`) |
| `approx_method` | `cv2.CHAIN_APPROX_SIMPLE` | Compresses horizontal/vertical/diagonal runs (configurable) |

The `ContourExtractor` component normalises the OpenCV 3.x vs 4.x
return-value difference (3.x returns `(image, contours, hierarchy)`;
4.x returns `(contours, hierarchy)`), so the result is a predictable
`list` of `(N, 1, 2)` int32 arrays on every supported OpenCV version.
An empty mask simply returns an empty list — it is not an error.

---

### How Noise Filtering Works

Small specks in the mask (sensor noise, thresholding artefacts) would
each produce a contour.  The `ContourFilter` component discards any
contour that fails **any** of these checks:

| Criterion | Configuration keys | Default limits |
|---|---|---|
| Contour area | `min_contour_area`, `max_contour_area` | 100 – 250 000 px |
| Bounding-box width | `min_bbox_width`, `max_bbox_width` | 5 – 4096 px |
| Bounding-box height | `min_bbox_height`, `max_bbox_height` | 5 – 4096 px |
| Aspect ratio (w/h) | `min_aspect_ratio`, `max_aspect_ratio` | 0.05 – 20.0 |

A contour must pass **every** criterion to be accepted.  The limits are
configuration values — they can be changed at runtime without touching
any source code.  No shape assumption is baked in: square, wide, flat,
and tall objects are all supported as long as they fit the configured
limits.

---

### How Bounding Boxes Are Generated

For every accepted contour, `cv2.boundingRect` computes the axis-aligned
rectangle that tightly encloses all contour points:

```
x, y, w, h = cv2.boundingRect(contour)
```

The `BoundingBox` dataclass stores `(x, y, width, height)` plus derived
properties: centre coordinates (`center_x`, `center_y`), corner
coordinates, and the bounding-box pixel area (`width * height`).
Coordinates follow OpenCV conventions: the origin is the image top-left
corner, and the rectangle spans columns `x .. x+w-1` and rows
`y .. y+h-1`.

---

### Object Properties Calculated

Every accepted object is described by a `DetectedObject` record:

| Property | Field | How it is computed |
|---|---|---|
| Object ID | `object_id` | Sequential (0, 1, 2, …) within the current frame |
| Contour area | `contour_area` | `cv2.contourArea(contour)` — pixels inside the boundary |
| Bounding-box width | `bbox_width` | `bbox.width` |
| Bounding-box height | `bbox_height` | `bbox.height` |
| Bounding-box area | `bbox_area` | `width * height` (always ≥ contour area) |
| Perimeter | `perimeter` | `cv2.arcLength(contour, True)` |
| Centre X | `center_x` | `bbox.x + width / 2` |
| Centre Y | `center_y` | `bbox.y + height / 2` |
| Aspect ratio | `aspect_ratio` | bounding-box width / height |
| Solidity | `solidity` | `cv2.contourArea(contour) / cv2.contourArea(cv2.convexHull(contour))` |

Contour area and bounding-box area are deliberately kept as separate
fields: the first measures the actual object pixels, the second the
enclosing rectangle.  Degenerate contours (1–2 points, zero-height
boxes) are handled without any division-by-zero errors.

These are image-based measurements only — physical dimensions require
the Phase 6 camera calibration.

---

### Detection Module Architecture

```
src/detection/
│
├── __init__.py            # Public API — 21 exported names
├── exceptions.py          # DetectionError hierarchy
├── detection_config.py    # Validated configuration dataclass
├── detection_result.py    # BoundingBox, DetectedObject, DetectionResult
├── contour_extractor.py   # ContourExtractor — findContours wrapper
├── contour_filter.py      # ContourFilter — area/size/aspect filtering
├── bounding_box.py        # BoundingBoxCalculator — boundingRect wrapper
├── object_properties.py   # ObjectPropertyCalculator — full property set
├── contour_detector.py    # ContourDetector — engine coordinator
├── detection_visualizer.py# DetectionVisualizer — annotated output
└── detection_pipeline.py  # DetectionPipeline — Phases 3-4-5 wiring
```

#### Class responsibilities

| Class | File | Responsibility |
|---|---|---|
| `DetectionConfig` | `detection_config.py` | Validated dataclass; extraction modes, filter limits, drawing options |
| `DetectionError` … | `exceptions.py` | Typed exception hierarchy for the detection package |
| `BoundingBox` | `detection_result.py` | Axis-aligned rectangle with centre/area properties |
| `DetectedObject` | `detection_result.py` | One object: ID, bbox, contour, all properties |
| `DetectionResult` | `detection_result.py` | Frame-level outcome: objects, counts, timing, status |
| `ContourExtractor` | `contour_extractor.py` | Extract contours from a binary mask |
| `ContourFilter` | `contour_filter.py` | Accept/reject contours by configured limits |
| `BoundingBoxCalculator` | `bounding_box.py` | Contour → BoundingBox conversion |
| `ObjectPropertyCalculator` | `object_properties.py` | Contour → full property record |
| `ContourDetector` | `contour_detector.py` | Coordinates validation → extraction → filtering → properties |
| `DetectionVisualizer` | `detection_visualizer.py` | Annotated BGR image (contours, boxes, labels, count) |
| `DetectionPipeline` | `detection_pipeline.py` | Wires Phases 3–4–5; image/mask/live runners |

#### Exception hierarchy

```
DetectionError                     ← catch all Phase 5 errors with this
├── InvalidMaskError               ← None, wrong dtype, wrong dimensions
├── ContourExtractionError        ← findContours returned unexpected output
├── ContourFilterError             ← malformed contour input
├── BoundingBoxError               ← degenerate contour, boundingRect failure
├── ObjectPropertyError            ← property calculation failure
├── DetectionConfigError           ← incompatible configuration values
└── DetectionVisualizationError     ← bad frame, dimension mismatch, draw failure
```

---

### Passing a Binary Mask to ContourDetector

Minimal example — the detector runs on a mask alone (independent of
Phases 2–4):

```python
import cv2
from src.detection import ContourDetector, DetectionConfig

# Load or build a binary mask (Phase 4 output)
binary_mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)

# Optional: configure the minimum contour area in pixels
config = DetectionConfig(
    min_contour_area=200.0,        # reject blobs smaller than 200 px
    max_contour_area=250000.0,     # reject frame-sized blobs
    min_bbox_width=10,             # minimum object width in px
    min_bbox_height=10,            # minimum object height in px
    min_aspect_ratio=0.05,         # very tall objects still accepted
    max_aspect_ratio=20.0,         # very flat lines rejected
)

detector = ContourDetector(config)
result = detector.detect(binary_mask)

print(result.status.message)       # e.g. "3 object(s) detected ..."

for obj in result.objects:
    print(
        f"ID {obj.object_id}: "
        f"bbox=({obj.bbox.x}, {obj.bbox.y}, "
        f"{obj.bbox.width}, {obj.bbox.height}) px, "
        f"contour_area={obj.contour_area:.0f} px, "
        f"aspect_ratio={obj.aspect_ratio:.2f}, "
        f"solidity={obj.solidity:.2f}"
    )
```

Full pipeline example — from a live frame to an annotated image:

```python
from src.detection import DetectionPipeline

pipeline = DetectionPipeline()
det_result, seg_result = pipeline.process_frame(bgr_frame)
annotated = pipeline.annotate(bgr_frame, det_result)   # new BGR image
```

---

### Running the Detection Module

The `main.py` CLI gains a `--detect` mode:

```bash
# Full Phase 3 → 4 → 5 pipeline on a colour image
python main.py --detect image photo.jpg

# Phase 5 alone on a saved binary mask (independent testing)
python main.py --detect mask mask.png

# Live contour detection on the webcam (press q to quit)
python main.py --detect camera

# Live detection on another device / a video file
python main.py --detect camera --index 1
python main.py --detect video clip.mp4

# Run without opening a window (annotated image still saved)
python main.py --detect image photo.jpg --no-show
```

Annotated outputs are written to `results/images/`
(e.g. `detection_mask_mask.png`).

#### Configuring minimum and maximum contour area

The area limits are constructor arguments of `DetectionConfig` (shown
above) or environment-independent runtime values:

```python
from src.detection import ContourDetector, DetectionConfig

# Per-call override — no source-code change required
result = detector.detect(
    mask,
    config=DetectionConfig(min_contour_area=500.0, max_contour_area=100000.0),
)
```

Or change the active configuration of a running detector:

```python
detector.update_config(DetectionConfig(min_contour_area=500.0))
```

---

### Visualization

`DetectionVisualizer.draw(frame, result)` returns a **new** annotated
BGR image and never modifies the input frame.  Each element can be
toggled through `DetectionConfig`:

| Option | Default | Draws |
|---|---|---|
| `show_contours` | `True` | Accepted contour outlines (blue) |
| `show_bboxes` | `True` | Bounding rectangles (green) |
| `show_object_labels` | `True` | Object IDs above each box (yellow) |
| `show_dimension_labels` | `True` | `width x height` in pixels (yellow) |
| `show_count` | `True` | Total object count banner (orange) |

Only pixel dimensions are ever displayed — no physical units appear in
any label, by design of this phase.

---

### Running the Phase 5 Tests

All detection tests live in `tests/detection/`:

```bash
# Detection tests only
python -m pytest tests/detection -v

# Full suite (all phases)
python -m pytest tests -v
```

Coverage highlights:

- One-rectangle, multi-rectangle, empty, and noisy masks.
- Large objects and extreme aspect ratios.
- Invalid dimensions, invalid dtypes, and degenerate contours.
- Bounding boxes verified against exact expected coordinates
  (OpenCV pixel conventions).
- Filtering removes objects below the configured minimum area.
- Object IDs assigned consistently per frame; count matches accepted
  objects.
- Visualization never modifies the original image.
- Full Phase 4 → Phase 5 integration via
  `detect_from_segmentation_result`.

---

## Phase 6: Camera Calibration and Perspective Correction

Phase 6 establishes the relationship between **image coordinates
(pixels)** and **real-world coordinates (physical units)**, producing
calibration data that Phase 7 will use to turn pixel geometry into
physical measurements.  Calibration can be performed independently of
object detection — contour detection is **not** a prerequisite.

---

### What Camera Calibration Means in This Project

In this project, calibration means determining a transformation that
lets us convert measurements taken in the image (pixels) into physical
units (millimetres, centimetres, metres, inches).  It does **not**
perform full intrinsic camera calibration (lens distortion
coefficients); it establishes the image-to-plane mapping needed for
planar measurement.

Two distinct, complementary approaches are provided.  They are **not
interchangeable**:

| | Approach A — Scale Calibration | Approach B — Perspective Calibration |
|---|---|---|
| What it computes | A single `pixels_per_unit` factor | A 3x3 homography (image → plane) |
| Inputs | Known reference length + its pixel distance | ≥ 4 planar point correspondences |
| Corrects perspective distortion? | No | Yes (on the calibrated plane) |
| When to use | Camera roughly perpendicular to a flat surface, all objects on that surface | Camera tilted relative to the plane, or per-region accuracy needed |
| Accuracy off-plane | Poor (objects at different depths break the single factor) | Poor (a homography only maps one plane) |

---

### The Role of a Known Reference Object

To calibrate scale you place an object of **known physical size** in
the camera's field of view — on the same surface as the objects you
will measure.  A credit card (8.56 cm wide), a ruler, or a printed
checkerboard square are typical references.  The reference must:

- Lie flat on the measurement surface.
- Be measured accurately in the image (its pixel extent).
- Be at the same distance from the camera as the target objects.

---

### The Pixels-Per-Unit Formula

```
pixels_per_unit = measured_reference_pixels / known_reference_length
real_world_length = pixel_length / pixels_per_unit
```

Example: a reference object is 10 cm wide and spans 500 pixels in the
image, so the scale is `500 / 10 = 50` pixels per centimetre.  An
object spanning 750 pixels is therefore `750 / 50 = 15` cm wide.

> A single scale factor is reliable **only** under suitable planar
> and camera-alignment conditions.  It does not hold for objects at
> different depths or across an image with significant perspective
> distortion.

---

### What a Homography Matrix Does

A homography is a 3x3 projective transformation that maps points of
one **plane** onto another.  Here it maps image pixel coordinates to
coordinates on the physical measurement plane (in the chosen unit).

**Why four planar point correspondences are needed:** a homography has
8 degrees of freedom (the ninth matrix element is an arbitrary scale).
Each point correspondence supplies two equations, so at least
`4 × 2 = 8` equations — four non-collinear point correspondences —
are required to determine it uniquely.  More correspondences improve
robustness, especially with RANSAC outlier rejection.

> A homography corrects distortion only for geometry lying **on the
> calibrated plane**.  It cannot remove depth-dependent distortion of
> objects above or below that plane.

---

### How Perspective Correction Works

`cv2.warpPerspective` re-samples the input image through the
homography onto a rectangular "top-down" view of the selected planar
surface, producing the perspective-corrected image.  The original
image is never modified — correction always returns a new array.

---

### Calibration Profiles

Every successful calibration produces a `CalibrationProfile` — a
JSON-serializable dataclass containing the profile ID, method,
timestamp, unit, scale and/or homography data, image and plane
dimensions, validation results, and status.  Profiles are saved as
individual JSON files in `results/calibration_profiles/` (the
directory is configurable via `CalibrationManager(profiles_dir=...)`;
no absolute machine-specific paths are hardcoded).  The
`CalibrationManager` lists, loads, validates, deletes, and activates
profiles; invalid profiles can never become the active calibration.

---

### Usage — Approach A (Scale Calibration)

```python
from src.calibration import CalibrationEngine

engine = CalibrationEngine()

profile = engine.calibrate_scale(
    known_length=10.0,     # reference object is 10 cm wide
    pixel_length=500.0,    # it spans 500 px in the image
    unit="cm",
)
print(profile.pixels_per_unit)    # 50.0

engine.save_and_activate(profile)  # persist + set as active
print(engine.is_calibrated)       # True
```

---

### Usage — Approach B (Perspective Calibration)

```python
import numpy as np
from src.calibration import CalibrationEngine

engine = CalibrationEngine()

# Four corners of a 10x10 cm reference plane, in pixel order
image_points = np.array([
    [132., 87.], [512., 61.], [548., 447.], [104., 381.],
])
# The same corners in real-world centimetres on the plane
real_world_points = np.array([
    [0., 0.], [10., 0.], [10., 10.], [0., 10.],
])

profile = engine.calibrate_perspective(
    image_points=image_points,
    real_world_points=real_world_points,
    unit="cm",
)
engine.save_and_activate(profile)

# Image pixel coordinates → plane centimetre coordinates
plane_xy = engine.transform_to_plane(np.array([[320., 240.]]))

# Plane centimetre coordinates → back to image pixels
image_xy = engine.transform_to_image(plane_xy)

# Perspective-corrected top-down view (new image; original untouched)
corrected = engine.correct_image(bgr_frame, output_size=(800, 600))
```

---

### Calibration Module Architecture

```
src/calibration/
│
├── __init__.py                # Public API
├── exceptions.py              # CalibrationError hierarchy
├── calibration_config.py     # Validated configuration dataclass
├── scale_calibrator.py       # Approach A — pixels-per-unit
├── homography_calculator.py  # Approach B — findHomography + RANSAC
├── perspective_corrector.py  # warpPerspective top-down view
├── coordinate_transformer.py # image ⇄ plane point mapping
├── calibration_validator.py  # point/matrix/scale validation
├── calibration_profile.py    # JSON-serializable profile model
├── calibration_manager.py   # save/load/list/delete/activate
├── calibration_engine.py     # unified coordination API
└── calibration_visualizer.py# overlay rendering (never modifies input)
```

---

### How to Run the Calibration Tests

```powershell
# Phase 6 tests only
python -m pytest tests/calibration -v

# Full suite (Phases 1-6)
python -m pytest tests -v
```

Tests cover valid/invalid scale calibration, homography computation
and rejection of insufficient/duplicate/collinear points, perspective
correction, forward and inverse coordinate transformation,
reprojection error, profile persistence, invalid-profile rejection,
activation of valid profiles, and preservation of original images.

---

### Limitations of Planar Calibration

- A homography maps **one plane**.  Objects at different heights than
  the calibrated plane are still geometrically distorted.
- Scale calibration assumes a flat, perpendicular viewing setup; a
  tilted camera invalidates the single scale factor.
- Full intrinsic calibration (lens distortion) is out of scope; the
  project assumes the stock camera/lens distortion is acceptable.
- Calibration accuracy depends entirely on the accuracy of the
  reference measurements supplied by the user.



---

## Phase 7: Object Measurement Engine

Phase 7 integrates the calibration profiles from Phase 6 and the detected objects from Phase 5 to compute physical measurements — real-world **width**, **height**, **area**, and **perimeter** in calibrated units (mm, cm, m, or inches).

The measurement engine is modular, fully testable, and supports both calibration methods from Phase 6:

- **Scale calibration** (pixels-per-unit factor)
- **Perspective calibration** (planar homography)

---

### Measurement Module Architecture

```
src/measurement/
│
├── __init__.py               # Public API — 24 exported names
├── exceptions.py             # MeasurementError hierarchy
├── measurement_config.py     # Validated configuration dataclass
├── measurement_result.py     # ObjectMeasurement and MeasurementResult models
├── measurement_converter.py  # UnitConverter — length & area conversion
├── measurement_validator.py  # MeasurementValidator — input/output validation
├── coordinate_measurement.py # CoordinateMeasurer — position queries
├── dimension_calculator.py   # DimensionCalculator — width & height
├── area_calculator.py        # AreaCalculator — physical area
├── perimeter_calculator.py   # PerimeterCalculator — physical perimeter
├── measurement_engine.py     # MeasurementEngine — main coordinator
└── measurement_visualizer.py # MeasurementVisualizer — annotated overlay
```

#### Class responsibilities

| Class | File | Responsibility |
|---|---|---|
| `MeasurementConfig` | `measurement_config.py` | Validated configuration; units, precision, toggles |
| `MeasurementError` … | `exceptions.py` | Typed exception hierarchy |
| `ObjectMeasurement` | `measurement_result.py` | Per-object measurement result (width/height/area/perimeter) |
| `MeasurementResult` | `measurement_result.py` | Aggregate batch result with counts and timing |
| `UnitConverter` | `measurement_converter.py` | Stateless length & area conversion |
| `MeasurementValidator` | `measurement_validator.py` | Pre- and post-calculation validation |
| `CoordinateMeasurer` | `coordinate_measurement.py` | Pixel & plane position queries |
| `DimensionCalculator` | `dimension_calculator.py` | Real-world width & height from contours/bboxes |
| `AreaCalculator` | `area_calculator.py` | Real-world area from contours |
| `PerimeterCalculator` | `perimeter_calculator.py` | Real-world perimeter from contours |
| `MeasurementEngine` | `measurement_engine.py` | Main API — coordinates all calculators |
| `MeasurementVisualizer` | `measurement_visualizer.py` | Draws measurement labels on images |

#### Exception hierarchy

```
MeasurementError                     ← catch all Phase 7 errors with this
├── MeasurementConfigError           ← invalid configuration values
├── CalibrationRequiredError         ← no calibration profile available
├── InvalidCalibrationError          ← profile is present but unusable
├── DimensionCalculationError        ← width/height calculation failure
├── AreaCalculationError             ← area calculation failure
├── PerimeterCalculationError        ← perimeter calculation failure
├── CoordinateMeasurementError       ← position measurement failure
├── UnitConversionError              ← unsupported unit or non-finite value
├── MeasurementValidationError       ← validation failure (strict mode)
└── MeasurementVisualizationError    ← overlay drawing failure
```

---

### Supported Units

| Dimension | Units |
|---|---|
| **Length** (width, height, perimeter) | `mm`, `cm`, `m`, `in` |
| **Area** | `mm2`, `cm2`, `m2`, `in2` |

All conversions route through the Phase 6 `UNIT_TO_MM` base.  Area conversions **square** the length factor:

```python
convert_area(50.0, "cm2", "mm2")  # → 5000.0
```

---

### Measurement Methods

#### Method A: Simple Scale Calibration

When the calibration profile is **scale-based** (`pixels_per_unit` available):

```python
real_width  = pixel_width / pixels_per_unit
real_height = pixel_height / pixels_per_unit
real_area   = pixel_area / (pixels_per_unit ** 2)
real_perim  = pixel_perimeter / pixels_per_unit
```

**Width and height:**
- Computed from the **minimum-area rectangle** of the object contour (via `cv2.minAreaRect`), which accounts for object rotation.
- Falls back to the axis-aligned bounding box when the contour has fewer than 3 points.

**Area:**
- Uses the Phase 5 `cv2.contourArea` result directly, divided by `pixels_per_unit²`.

**Perimeter:**
- Uses the Phase 5 `cv2.arcLength(..., True)` result directly, divided by `pixels_per_unit`.

**When appropriate:**
- Objects lie flat on the calibrated plane.
- Camera and plane are perpendicular or nearly so.
- Perspective distortion is negligible.

---

#### Method B: Perspective-Corrected Planar Measurement

When the calibration profile is **perspective-based** (homography available):

1. The object's contour (or bounding-box corners) is **projected** from image pixels into calibrated-plane coordinates using the Phase 6 `CoordinateTransformer`.
2. Physical dimensions, area, and perimeter are calculated **in the plane coordinate system**:
   - **Width & height:** Minimum-area rectangle of the transformed contour in plane space.
   - **Area:** `cv2.contourArea` of the transformed contour.
   - **Perimeter:** Sum of Euclidean distances between consecutive transformed points (closed polygon).

**When appropriate:**
- Objects lie on the same calibrated plane.
- A valid planar homography was established with 4+ reference points.

**Assumptions & Limitations:**
- Objects **not** on the calibrated plane produce incorrect measurements.
- A single homography cannot correct arbitrary 3D geometry.
- Occluded or incomplete contours yield inaccurate results.
- Measurement accuracy depends on:
  - Segmentation quality (Phase 4)
  - Contour extraction (Phase 5)
  - Calibration reference-point accuracy (Phase 6)
  - Image resolution

---

### Quick Start

```python
from src.calibration import CalibrationEngine
from src.detection import ContourDetector
from src.measurement import MeasurementEngine, MeasurementConfig

# 1. Calibrate (once per session)
cal_engine = CalibrationEngine()
profile = cal_engine.calibrate_scale(
    known_length=10.0, pixel_length=500.0, unit="cm"
)

# 2. Detect objects
detector = ContourDetector()
detection_result = detector.detect(binary_mask)

# 3. Measure objects
engine = MeasurementEngine()
measurement_result = engine.measure(detection_result, profile)

# 4. Access measurements
for m in measurement_result.measurements:
    print(f"Object {m.object_id}: "
          f"W={m.width:.2f} {m.length_unit}, "
          f"H={m.height:.2f} {m.length_unit}, "
          f"A={m.area:.2f} {m.area_unit}")
```

**Example output:**

```
Object 0: W=10.00 cm, H=5.00 cm, A=50.00 cm2
Object 1: W=2.50 cm, H=1.20 cm, A=3.00 cm2
```

---

### Measurement Configuration

```python
from src.measurement import MeasurementConfig

cfg = MeasurementConfig(
    default_length_unit="mm",           # mm, cm, m, in
    default_area_unit="mm2",            # mm2, cm2, m2, in2
    method="auto",                      # auto / scale / perspective
    precision=2,                        # decimal places in results
    min_object_size=0.5,                # reject objects < 0.5 mm on both dims
    include_failed_measurements=True,   # include failed objects in result
    validation_enabled=True,            # run pre/post validation
    show_object_id=True,                # visualizer toggles
    show_dimensions=True,
    show_area=True,
    show_perimeter=False,
)

engine = MeasurementEngine(config=cfg)
```

---

### Measurement Result Models

#### `ObjectMeasurement`

One measurement per detected object:

```python
@dataclass
class ObjectMeasurement:
    object_id: int
    width: Optional[float]              # None on failure
    height: Optional[float]
    area: Optional[float]
    perimeter: Optional[float]
    length_unit: str                    # "cm"
    area_unit: str                      # "cm2"
    center_x_px: float                  # pixel space
    center_y_px: float
    center_x_plane: Optional[float]     # plane space (perspective only)
    center_y_plane: Optional[float]
    calibration_profile_id: Optional[str]
    measurement_method: str             # "scale" or "perspective"
    status: MeasurementStatus           # SUCCESS / PARTIAL / FAILED / CALIBRATION_REQUIRED
    validation_messages: List[str]
    timestamp: str
```

**Status values:**

| Status | Meaning |
|---|---|
| `SUCCESS` | All 4 measurements computed and validated |
| `PARTIAL` | At least one measurement succeeded, others failed |
| `FAILED` | No measurements could be computed |
| `CALIBRATION_REQUIRED` | No calibration profile available |

**JSON serialization:**

```python
obj_dict = measurement.as_dict()
json_str = measurement.to_json(indent=2)
loaded = ObjectMeasurement.from_dict(obj_dict)
```

---

#### `MeasurementResult`

Aggregate result for a batch of objects:

```python
@dataclass
class MeasurementResult:
    measurements: List[ObjectMeasurement]
    total_objects: int
    successful_count: int
    failed_count: int
    calibration_profile_id: Optional[str]
    processing_time_ms: float
    timestamp: str
```

**Convenience methods:**

```python
result.has_measurements()                # any successful?
result.get_measurement(object_id)        # retrieve by ID
result.successful_measurements()         # filter SUCCESS/PARTIAL only
```

---

### Unit Conversion

```python
from src.measurement import UnitConverter

# Length
mm_val = UnitConverter.convert_length(10.0, "cm", "mm")  # → 100.0

# Area (conversion factor is squared!)
mm2_val = UnitConverter.convert_area(50.0, "cm2", "mm2")  # → 5000.0

# Format for display
UnitConverter.format_length(10.5, "cm", precision=2)   # → "10.50 cm"
UnitConverter.format_area(54.6, "cm2", precision=2)    # → "54.60 cm²"
```

**Cross-dimension helpers:**

```python
UnitConverter.length_to_area_unit("cm")    # → "cm2"
UnitConverter.area_to_length_unit("mm2")   # → "mm"
```

---

### Validation

The `MeasurementValidator` performs **pre-calculation** and **post-calculation** checks:

#### Pre-calculation

- Calibration profile exists and is usable
- Bounding box has positive width and height
- Contour has sufficient points for polygon measurement (≥3 for area/perimeter)
- Object's contour area and perimeter are non-negative

#### Post-calculation

- Width, height, area, perimeter are all finite and positive
- Area does not exceed the bounding-rectangle upper bound (`width × height + 5% tolerance`)

**Validation result:**

```python
from src.measurement import MeasurementValidator

validator = MeasurementValidator()
result = validator.check_calibration(profile)

if result.is_valid:
    print("Profile is usable.")
else:
    print("Errors:", result.errors)
    print("Warnings:", result.warnings)
```

**Strict mode:**

```python
validator.raise_if_invalid(result, context="Dimension calculation")
```

Raises `MeasurementValidationError` when `result.is_valid` is False.

---

### Coordinate Measurement

The `CoordinateMeasurer` translates object positions between pixel space and calibrated-plane space:

```python
from src.measurement import CoordinateMeasurer

measurer = CoordinateMeasurer(calibration_profile)

# Pixel-space centre (always available)
cx_px, cy_px = CoordinateMeasurer.center_pixels(bbox)

# Plane-space centre (scale or perspective)
cx_plane, cy_plane = measurer.center_plane(bbox)

# Contour projection to plane (perspective only)
plane_points = measurer.contour_to_plane(contour)  # shape (N, 2)

# Bounding-box corners to plane (perspective only)
corners = measurer.bbox_corners_to_plane(bbox)     # shape (4, 2): TL, TR, BR, BL
```

---

### Measurement Visualizer

The `MeasurementVisualizer` draws measurement labels on images:

```python
from src.measurement import MeasurementVisualizer

viz = MeasurementVisualizer()
annotated = viz.draw(original_image, detection_result, measurement_result)
```

**Features:**

- **Never modifies the original image** — a copy is returned.
- **Bounding box** drawn for each object (green for success, red for failures).
- **Multi-line label** placed above (or below if clipped) the bbox:
  - Object ID
  - Width & height with unit
  - Area with unit
  - Perimeter (optional)
  - Status message for failed measurements
- **Semi-transparent background** behind each label for readability.

**Failed objects:**

Objects with status `CALIBRATION_REQUIRED` or `FAILED` show a red bounding box and display the failure reason (e.g., `"Status: calibration_required"`) instead of physical values.

**Configuration:**

```python
from src.measurement import MeasurementConfig, MeasurementVisualizer

cfg = MeasurementConfig(
    show_object_id=True,
    show_dimensions=True,
    show_area=True,
    show_perimeter=False,   # toggle individual fields
    show_units=True,
    precision=2,
)
viz = MeasurementVisualizer(config=cfg)
```

---

### Integrating Phases 5, 6, and 7

The full pipeline from acquisition to measurement:

```python
from src.camera import CameraManager
from src.preprocessing import PreprocessingEngine
from src.segmentation import SegmentationEngine
from src.detection import ContourDetector
from src.calibration import CalibrationEngine
from src.measurement import MeasurementEngine, MeasurementVisualizer

# Step 1: Calibrate once per session
cal_engine = CalibrationEngine()
profile = cal_engine.calibrate_scale(
    known_length=10.0, pixel_length=500.0, unit="cm"
)

# Step 2: Initialise pipeline components
preprocessor = PreprocessingEngine()
segmenter = SegmentationEngine()
detector = ContourDetector()
measurer = MeasurementEngine()
visualizer = MeasurementVisualizer()

# Step 3: Process frames
with CameraManager() as cam:
    while True:
        raw_frame = cam.read_frame()
        if raw_frame is None:
            break
        
        # Phase 3: Preprocessing
        enhanced = preprocessor.process_frame(raw_frame)
        
        # Phase 4: Segmentation
        seg_result = segmenter.segment_image(enhanced)
        
        # Phase 5: Object detection
        det_result = detector.detect(seg_result.binary_mask)
        
        # Phase 7: Measurement
        meas_result = measurer.measure(det_result, profile)
        
        # Visualize
        annotated = visualizer.draw(raw_frame, det_result, meas_result)
        
        # Display or save annotated frame
        # cv2.imshow("Measurements", annotated)
```

---

### No-Calibration Behavior

If `calibration_profile` is `None` or invalid:

1. **All measurements fail** with status `CALIBRATION_REQUIRED`.
2. **Physical values are `None`** — the engine never fabricates zero as a physical measurement.
3. **Pixel-space centres are preserved** for visualization.
4. **Counts reflect the failure** — `successful_count=0`, `failed_count=total_objects`.

```python
measurement_result = engine.measure(detection_result, None)
# All measurements have status CALIBRATION_REQUIRED
```

**Why:** A missing calibration is not an error in the detection result — it is a system state that must be signaled clearly. Returning zeros would be silently incorrect and misleading.

---

### Canonical Numerical Test

**Setup:**

- Rectangle: 500 px wide × 250 px tall
- Scale: 50 px/cm (from `calibrate_scale(known_length=10.0, pixel_length=500.0, unit="cm")`)

**Expected results:**

| Measurement | Calculation | Expected Value |
|---|---|---|
| **Width** | 500 px / 50 px/cm | 10.0 cm |
| **Height** | 250 px / 50 px/cm | 5.0 cm |
| **Area** | 125 000 px² / 50² | 50.0 cm² |
| **Perimeter** | 1500 px / 50 px/cm | 30.0 cm |

**Test verification:**

```python
result = engine.measure(detection_result, scale_profile)
m = result.measurements[0]

assert m.width == pytest.approx(10.0, abs=0.2)
assert m.height == pytest.approx(5.0, abs=0.2)
assert m.area == pytest.approx(50.0, abs=1.0)
assert m.perimeter == pytest.approx(30.0, abs=0.5)
```

This test passes in the Phase 7 suite.

---

### How to Run the Measurement Tests

```powershell
# Phase 7 tests only (102 tests)
python -m pytest tests/measurement/ -v

# Full suite (Phases 1-7, 1037 tests)
python -m pytest tests/ -v

# With timing breakdown
python -m pytest tests/measurement/ -v --durations=10
```

**Phase 7 test breakdown:**

| Test File | Tests | Coverage |
|---|---|---|
| `test_measurement_converter.py` | 20 | Length/area unit conversion, edge cases |
| `test_measurement_validator.py` | 25 | Calibration, bbox, contour, measurement value checks |
| `test_dimension_calculator.py` | 7 | Scale & perspective width/height, edge cases |
| `test_area_calculator.py` | 6 | Scale & perspective area, degenerate contours |
| `test_perimeter_calculator.py` | 8 | Scale & perspective perimeter, 0/1/2/N points |
| `test_coordinate_measurement.py` | 8 | Pixel/plane centres, contour/bbox projection |
| `test_measurement_result.py` | 13 | Serialization, JSON round-trip |
| `test_measurement_engine.py` | 12 | Canonical test, no-calibration, multiple objects, perspective |
| `test_measurement_visualizer.py` | 8 | Never modifies original, failed objects, label contents |
| **Total** | **102** | **Comprehensive numerical verification** |

---

### Measurement Assumptions & Limitations

#### Geometric Assumptions

- **Planar objects:** All measurement methods assume objects lie on a flat plane.
- **Rotated objects:** The minimum-area rectangle accounts for rotation in the image or plane, but assumes the rectangle approximates the object's true extent.
- **Perspective distortion:** A single homography corrects one plane only. Objects elevated above or below the calibration plane are geometrically distorted.

#### Measurement Accuracy Factors

| Factor | Impact |
|---|---|
| **Segmentation quality** | Incomplete or noisy masks yield incomplete contours |
| **Contour approximation** | `CHAIN_APPROX_SIMPLE` reduces contour points; edge smoothness matters |
| **Calibration accuracy** | Reference measurements must be precise |
| **Image resolution** | Low resolution limits spatial precision |
| **Camera stability** | Motion blur degrades edge detection |

#### Scale Calibration Assumptions

- Uniform scale across the image region
- Approximately perpendicular camera-to-plane alignment
- Negligible lens distortion (or acceptable distortion level)

#### Perspective Calibration Assumptions

- Reference points accurately placed on the calibration plane
- Reference points form a non-degenerate quadrilateral
- Object lies on the same plane as the reference points

---

### Error Handling

The measurement engine **does not crash on individual object failures**. Per-object exceptions are caught, logged, and recorded in `validation_messages`:

```python
result = engine.measure(detection_result, profile)

for m in result.measurements:
    if m.status == MeasurementStatus.FAILED:
        print(f"Object {m.object_id} failed: {m.validation_messages}")
```

**Batch-level failures** (no calibration, all objects invalid) are handled via the no-calibration path, which returns a complete `MeasurementResult` with status `CALIBRATION_REQUIRED` for every object.

---

### Phase 7 Summary

**Deliverables:**

- 12 source files (`src/measurement/`)
- 102 passing tests (`tests/measurement/`)
- 24 exported names in `src.measurement.__init__`
- JSON-serializable result models for Phase 10 data logging
- Full numerical verification (500×250 px → 10×5 cm test passes)
- Integration-ready for Phase 9 GUI

**Next steps:**

- **Phase 8:** YOLO deep learning integration for robust detection ✅ **Complete**
- **Phase 9:** PySide6 desktop GUI with live preview and measurement display
- **Phase 10:** Data logging (CSV/JSON export, measurement history)

---

## Phase 8: YOLO Deep Learning Integration

Phase 8 integrates the Ultralytics YOLO framework to provide deep-learning-based
object detection as an alternative to the Phase 5 contour-based approach.  YOLO
adds semantic class recognition (person, car, bicycle, etc.) that classical computer
vision cannot provide, while contour detection excels at precise boundary extraction
for measurement.

Both detection methods remain available and can be compared side-by-side.

---

### YOLO Module Architecture

```
src/yolo/
│
├── __init__.py                   # Public API — 17 exported names
├── exceptions.py                 # YOLOError hierarchy (6 exception types)
├── yolo_config.py                # YOLOConfig dataclass with validation
├── yolo_result.py                # YOLODetection + YOLOResult structures
├── device_manager.py             # CPU/CUDA/MPS device selection
├── model_loader.py               # Loads and validates YOLO model files
├── yolo_model.py                 # Framework abstraction wrapper
├── class_filter.py               # Filters detections by class ID/name
├── yolo_detector.py              # Main detection engine
├── inference_engine.py           # Image/video/webcam coordinator
├── yolo_visualizer.py            # OpenCV-based bbox annotation
├── measurement_adapter.py        # Phase 7 integration (approximate measurements)
└── detection_comparator.py       # YOLO vs contour comparison (IoU analysis)
```

#### Class Responsibilities

| Class | File | Responsibility |
|---|---|---|
| `YOLOConfig` | `yolo_config.py` | Validated configuration: model path, thresholds, device, class filter |
| `YOLODetection` | `yolo_result.py` | Single detected object: class, confidence, bounding box |
| `YOLOResult` | `yolo_result.py` | Full inference outcome with timing and metadata |
| `DeviceManager` | `device_manager.py` | Detects CUDA/MPS, resolves "auto" device selection |
| `ModelLoader` | `model_loader.py` | Validates and loads YOLO `.pt` weight files |
| `YOLOModel` | `yolo_model.py` | Framework wrapper isolating Ultralytics API |
| `ClassFilter` | `class_filter.py` | Filters detections to allowed class IDs/names |
| `YOLODetector` | `yolo_detector.py` | Main engine: load model → inference → parse results |
| `InferenceEngine` | `inference_engine.py` | High-level image/video/webcam inference workflows |
| `YOLOVisualizer` | `yolo_visualizer.py` | Draws bounding boxes, labels, and summary overlay |
| `YOLOMeasurementAdapter` | `measurement_adapter.py` | Integrates YOLO results with Phase 7 measurement |
| `DetectionComparator` | `detection_comparator.py` | Compares YOLO vs contour with IoU analysis |

#### Exception Hierarchy

```
YOLOError                        ← catch all Phase 8 errors
├── ModelLoadError               ← model file missing/corrupted
├── InferenceError               ← inference failed
├── InvalidInputError            ← input validation failed
├── DeviceError                  ← requested device unavailable
└── ConfigurationError           ← invalid configuration parameter
```

---

### Installation

#### 1. Install Ultralytics YOLO

With the virtual environment active:

```powershell
# Windows
pip install ultralytics>=8.1.0

# Linux / macOS
pip install ultralytics>=8.1.0
```

This installs:
- `ultralytics` (YOLO framework)
- `torch` and `torchvision` (deep learning backend, automatically included)
- Additional dependencies (Pillow, PyYAML, etc.)

#### 2. Download a Pretrained Model

YOLO requires pretrained weights.  Download from the [Ultralytics releases](https://github.com/ultralytics/assets/releases):

```powershell
# Navigate to the models directory
cd models

# Download YOLOv8 Nano (smallest, fastest)
# Windows PowerShell:
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt" -OutFile "yolov8n.pt"

# Linux / macOS:
# wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
```

**Available models:**
- `yolov8n.pt` — Nano (3.2M params, fastest)
- `yolov8s.pt` — Small (11.2M params)
- `yolov8m.pt` — Medium (25.9M params)
- `yolov8l.pt` — Large (43.7M params)
- `yolov8x.pt` — Extra Large (68.2M params, most accurate)

Place the `.pt` file in the `models/` directory.

Alternatively, set `allow_download=True` in `YOLOConfig` to let Ultralytics
download weights automatically on first use.

---

### Basic Usage

#### Single Image Detection

```python
from pathlib import Path
import cv2
from src.yolo import YOLOConfig, YOLODetector, YOLOVisualizer

# Configure
cfg = YOLOConfig(
    model_path=Path("models/yolov8n.pt"),
    confidence_threshold=0.5,
    device="auto",  # auto-selects GPU if available
)

# Detect
detector = YOLODetector(cfg)
image = cv2.imread("datasets/sample_scene.png")
result = detector.detect(image)

# Visualize
vis = YOLOVisualizer()
annotated = vis.draw(image, result)
cv2.imshow("YOLO Detections", annotated)
cv2.waitKey(0)

# Print results
print(f"Detected {result.detection_count} objects in {result.inference_time_ms:.1f}ms")
for det in result.detections:
    print(f"  {det.class_name}: {det.confidence:.2f} @ "
          f"({det.x}, {det.y}, {det.width}×{det.height})")
```

#### Video Inference

```python
from src.yolo import InferenceEngine

engine = InferenceEngine(cfg)

for frame_num, result, frame in engine.infer_video("datasets/traffic.mp4"):
    annotated = vis.draw(frame, result)
    cv2.imshow("Video", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
```

#### Webcam Inference

```python
for frame_num, result, frame in engine.infer_webcam(camera_index=0):
    annotated = vis.draw(frame, result)
    cv2.imshow("Webcam", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
```

#### Class Filtering

```python
# Detect only specific classes
cfg = YOLOConfig(
    model_path=Path("models/yolov8n.pt"),
    allowed_classes=["person", "car", "bicycle"],  # filter by name
)

# Or by class ID (COCO dataset)
cfg = YOLOConfig(
    model_path=Path("models/yolov8n.pt"),
    allowed_classes=[0, 2, 1],  # 0=person, 2=car, 1=bicycle
)
```

---

### Device Selection

#### Automatic (Recommended)

```python
cfg = YOLOConfig(device="auto")  # Selects GPU if available, else CPU
```

#### Explicit CPU

```python
cfg = YOLOConfig(device="cpu")  # Always use CPU
```

#### Explicit CUDA (NVIDIA GPU)

```python
cfg = YOLOConfig(device="cuda")  # Requires CUDA-enabled PyTorch

# Check CUDA availability:
from src.yolo import DeviceManager
dm = DeviceManager()
info = dm.get_device_info()
print(f"CUDA available: {info['cuda_available']}")
print(f"GPU: {info['cuda_device_names']}")
```

**To install CUDA-enabled PyTorch** (after `pip install ultralytics`):

```powershell
# Windows / Linux with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# macOS (Apple Silicon) — MPS backend
pip install torch torchvision
# Then use device="mps" in YOLOConfig
```

---

### Measurement Integration

YOLO bounding boxes can be used for **approximate** physical measurements
when a Phase 6 calibration profile is active:

```python
from src.yolo import YOLOMeasurementAdapter
from src.calibration import CalibrationManager

# Run YOLO detection
result = detector.detect(image)

# Load calibration
cal_mgr = CalibrationManager()
profile = cal_mgr.active_profile

# Measure
adapter = YOLOMeasurementAdapter(default_unit="cm", precision=2)
measurements = adapter.measure(result, profile)

# Print
for m in measurements.measurements:
    if m.is_successful:
        print(f"Object {m.object_id} ({m.measurement_method}):")
        print(f"  Width:  {m.width:.2f} {m.length_unit}")
        print(f"  Height: {m.height:.2f} {m.length_unit}")
        print(f"  Note: {m.validation_messages}")
```

**Important limitations:**
- YOLO bounding boxes are **approximate** — they may include background padding.
- Width and height are computed from pixel dimensions using calibration scale.
- **Area and perimeter are NOT computed** — these require precise contour segmentation
  (use Phase 5 contour detection for precise area/perimeter).
- All measurements include a validation message stating they are approximate.

---

### Comparison with Contour Detection

```python
from src.yolo import DetectionComparator
from src.detection import DetectionPipeline

# Run both detectors
yolo_result = detector.detect(image)

contour_pipeline = DetectionPipeline()
contour_result, _ = contour_pipeline.process_frame(image)

# Compare
comparator = DetectionComparator(iou_threshold=0.5)
summary = comparator.compare(yolo_result, contour_result)

print(f"YOLO:    {summary['yolo_count']} objects in {summary['yolo_time_ms']:.1f}ms")
print(f"Contour: {summary['contour_count']} objects in {summary['contour_time_ms']:.1f}ms")
print(f"Average IoU: {summary['avg_iou']}")
print(f"Matched pairs (IoU ≥ 0.5): {summary['matched_pairs']}")
print(f"YOLO classes: {summary['yolo_classes']}")

# Side-by-side visualization
combined = comparator.draw_comparison(image, yolo_result, contour_result)
cv2.imshow("YOLO vs Contour", combined)
cv2.waitKey(0)
```

**When to use YOLO vs Contour:**

| Criterion | YOLO | Contour |
|---|---|---|
| Semantic understanding (class labels) | ✅ Excellent | ❌ No class recognition |
| Complex scenes (overlapping objects) | ✅ Robust | ⚠️ Struggles |
| Precise boundaries for measurement | ⚠️ Approximate bbox | ✅ Exact contour |
| Speed (without GPU) | ⚠️ Slower | ✅ Fast |
| Speed (with GPU) | ✅ Fast | ✅ Fast |
| Works in variable lighting | ✅ Robust | ⚠️ Needs tuning |
| Requires pretrained model | ✅ Yes (~6MB+) | ❌ No dependencies |

**Recommendation:** Use YOLO for detection + class recognition, then optionally
refine with contour segmentation for precise measurement boundaries.

---

### Configuration Reference

#### YOLOConfig Parameters

```python
YOLOConfig(
    model_path=Path("models/yolov8n.pt"),    # Path to .pt weights
    confidence_threshold=0.5,                # Min confidence [0.0, 1.0]
    iou_threshold=0.45,                      # NMS IoU threshold [0.0, 1.0]
    imgsz=640,                               # Input size (multiple of 32)
    device="auto",                           # "cpu", "cuda", "mps", "auto"
    max_detections=300,                      # Max objects per image
    allowed_classes=None,                    # None or list of int/str
    half_precision=False,                    # FP16 inference (GPU only)
    allow_download=False,                    # Auto-download weights if missing
    annotate_output=True,                    # Generate annotated images
    verbose=False,                           # Ultralytics logging
)
```

---

### Result Structures

#### YOLODetection

```python
@dataclass
class YOLODetection:
    object_id: int          # Sequential ID (0, 1, 2, ...)
    class_id: int           # COCO class ID (0=person, 2=car, ...)
    class_name: str         # Human-readable label
    confidence: float       # Detection confidence [0.0, 1.0]
    x: int                  # Bounding box top-left x
    y: int                  # Bounding box top-left y
    width: int              # Bounding box width
    height: int             # Bounding box height

    # Computed properties:
    center_x, center_y: float
    x2, y2: int             # Bottom-right corner
    area: int               # width × height
    aspect_ratio: float     # width / height
```

#### YOLOResult

```python
@dataclass
class YOLOResult:
    detections: List[YOLODetection]
    detection_count: int
    model_name: str
    inference_device: str
    inference_time_ms: float
    total_time_ms: float
    image_shape: Tuple[int, int]  # (height, width)
    success: bool
    message: str

    # Methods:
    has_detections() → bool
    get_detection(object_id) → YOLODetection | None
    filter_by_class(class_name) → List[YOLODetection]
    filter_by_class_id(class_id) → List[YOLODetection]
    get_class_names() → List[str]
    get_class_counts() → Dict[str, int]
    as_dict() → dict
    to_json() → str
```

---

### COCO Class Labels

YOLOv8 models trained on COCO detect 80 object classes:

| ID | Class | ID | Class | ID | Class | ID | Class |
|----|-------|----|-------|----|-------|----|-------|
| 0 | person | 20 | elephant | 40 | wine glass | 60 | dining table |
| 1 | bicycle | 21 | bear | 41 | cup | 61 | toilet |
| 2 | car | 22 | zebra | 42 | fork | 62 | tv |
| 3 | motorcycle | 23 | giraffe | 43 | knife | 63 | laptop |
| 5 | bus | 24 | backpack | 44 | spoon | 64 | mouse |
| 7 | truck | 27 | handbag | 45 | bowl | 67 | cell phone |
| 14 | bird | 32 | sports ball | 56 | chair | 73 | book |
| 15 | cat | 33 | kite | 57 | couch | 77 | scissors |
| 16 | dog | 39 | bottle | 59 | bed | 79 | toothbrush |

[Full COCO class list](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)

---

### Troubleshooting

#### "ModuleNotFoundError: No module named 'ultralytics'"

**Solution:** Install the package:

```powershell
pip install ultralytics>=8.1.0
```

#### "Model file not found: 'models/yolov8n.pt'"

**Solution:** Download the model weights (see Installation section above) or set:

```python
cfg = YOLOConfig(allow_download=True)  # Auto-downloads on first use
```

#### "CUDA was requested but torch.cuda.is_available() returned False"

**Solution:** Install CUDA-enabled PyTorch:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Or use CPU:

```python
cfg = YOLOConfig(device="cpu")
```

#### Slow inference on CPU

**Expected behavior.** YOLO models are optimized for GPU inference.

**Solutions:**
1. Use a smaller model: `yolov8n.pt` (fastest) instead of `yolov8x.pt`
2. Reduce input size: `YOLOConfig(imgsz=416)` instead of `imgsz=640`
3. Enable GPU acceleration (see Device Selection section)
4. Use Phase 5 contour detection instead (CPU-optimized)

#### "RuntimeError: Sizes of tensors must match"

**Cause:** Image dimensions incompatible with model input size.

**Solution:** YOLO automatically resizes inputs; this error suggests a
corrupted image or incorrect channel count.  Verify:

```python
print(image.shape)  # Should be (H, W, 3) for BGR
print(image.dtype)  # Should be uint8
```

---

### Phase 8 Test Suite

```powershell
# Run Phase 8 tests only
pytest tests/yolo/ -v

# Run with coverage
pytest tests/yolo/ -v --cov=src.yolo --cov-report=term-missing
```

**Test breakdown:**

```
tests/yolo/test_yolo_config.py      ~60 tests    YOLOConfig validation
tests/yolo/test_yolo_core.py        ~70 tests    Core classes (results, device, visualizer, comparator, adapter)
─────────────────────────────────────────────────
130+ tests
```

**Note:** Tests that require a loaded YOLO model (e.g., `YOLODetector`,
`ModelLoader`) are designed to run without requiring model files or the
`ultralytics` package — they use mocks and synthetic data.  Real integration
tests with actual models are optional and require manual setup.

---

### Phase 8 Summary

**Status:** ✅ **Complete**

**Deliverables:**

- 13 source files (`src/yolo/`)
- 130+ passing tests (`tests/yolo/`)
- 17 exported names in `src.yolo.__init__`
- Full YOLO inference pipeline (image/video/webcam)
- Device management (CPU/CUDA/MPS auto-detection)
- Class filtering and configuration validation
- OpenCV visualization with bounding boxes and labels
- Approximate measurement integration with Phase 7
- Side-by-side comparison with Phase 5 contour detection
- IoU-based detection evaluation
- JSON-serializable result structures

**Key Features:**

- **Semantic Detection:** Recognizes 80 object classes (person, car, etc.)
- **GPU Acceleration:** Auto-detects and uses CUDA/MPS when available
- **Flexible Configuration:** Adjustable confidence, IoU, class filters, device
- **Framework Isolation:** Ultralytics API wrapped for future extensibility
- **Measurement Integration:** Approximate width/height from YOLO bounding boxes
- **Detection Comparison:** IoU-based analysis vs contour detection
- **Visualization:** Color-coded bounding boxes with class labels and confidence

**Integration:**

- Reuses Phase 2 camera acquisition (`CameraManager`, `VideoSource`)
- Integrates with Phase 6 calibration (`CalibrationProfile`, `CoordinateTransformer`)
- Integrates with Phase 7 measurement (`MeasurementResult`, `ObjectMeasurement`)
- Can be compared with Phase 5 detection (`DetectionResult`, `DetectedObject`)

**Limitations:**

- YOLO bounding boxes are approximate (include background padding)
- Area and perimeter cannot be accurately computed from bounding boxes alone
- Requires pretrained model weights (~6MB–130MB depending on model size)
- CPU inference is slower than GPU inference
- Class recognition limited to COCO dataset classes (80 classes)

**Next Steps:**

- **Phase 9:** PySide6 desktop GUI with live YOLO/contour detection toggle
- **Phase 10:** Data logging (export YOLO results as CSV/JSON)
- **Phase 11:** System integration and performance optimization
- **Phase 12:** Final testing, evaluation, and documentation

---


---

## Phase 9: Professional Desktop Application Development

### Overview

Phase 9 delivers a complete professional PySide6 desktop application that integrates all Phase 1–8 computer vision functionality into a cohesive, modern graphical user interface. The application provides real-time processing, intuitive controls, and professional data visualization.

### Key Features

#### 1. **Modern User Interface**
- **Professional Dark Theme**: Custom-designed color palette with subtle grays, clean typography, and consistent spacing
- **Responsive Layout**: Adaptive sidebar, topbar, and content areas that resize gracefully
- **Smooth Navigation**: Instant page switching with visual feedback
- **Professional Styling**: Complete QSS stylesheet with hover states, focus indicators, and visual polish

#### 2. **Dashboard Overview**
- **System Metrics**: Real-time display of camera status, detection count, measurement count, FPS, calibration status
- **Metric Cards**: Large value displays with icons, success/error color coding
- **Status Indicators**: Color-coded system state (camera connected/disconnected, processing active/idle)
- **Quick Access**: Visual overview of all system components

#### 3. **Live Detection Page** ✅ **Fully Functional**
- **Real-Time Camera Feed**: Background threaded camera acquisition with smooth frame display
- **Detection Methods**: 
  - Contour detection (Phase 5) with preprocessing and segmentation pipeline
  - YOLO detection (Phase 8) with class labels and confidence scores
- **Processing Controls**:
  - Camera device selection (index 0–10)
  - Detection method toggle (Contour/YOLO)
  - Display mode (Processed/Original frame)
  - Enable/disable preprocessing, segmentation, measurement
  - Pause/resume processing
- **Live Results Panel**: Real-time table of detected objects with IDs, bounding boxes, classes
- **FPS Display**: Actual frames-per-second counter in info bar
- **Measurement Integration**: Optional real-time physical measurements when calibrated

#### 4. **Image Processing Page** ✅ **Fully Functional**
- **Image Upload**: Support for JPG, PNG, BMP, TIFF formats
- **Phase 3 Preprocessing Controls**:
  - Gaussian blur with adjustable kernel size (1–31, odd numbers)
  - CLAHE enhancement toggle
  - Median filter toggle
  - Histogram equalization toggle
- **Phase 4 Segmentation Controls**:
  - Threshold method selection (Adaptive Gaussian, Binary, Adaptive Mean, Otsu, Canny Edge)
  - Morphological cleanup (close, open, erode, dilate)
  - Operation preview
- **Side-by-Side Comparison**: Original and processed images displayed simultaneously
- **Result Export**: Save processed images to PNG/JPG
- **Reset Function**: Restore original image at any time

#### 5. **Object Detection Page** (Placeholder)
- Planned features: Image/video upload, detection method comparison, batch processing
- Full implementation pending (foundation complete)

#### 6. **Measurement Page** (Placeholder)
- Planned features: Physical dimension calculation table, unit conversion, measurement validation
- Full implementation pending (foundation complete)

#### 7. **Calibration Page** (Placeholder)
- Planned features: Scale calibration UI, perspective calibration UI, point selection, profile management
- Full implementation pending (foundation complete)

#### 8. **Detection Comparison Page** (Placeholder)
- Planned features: Side-by-side contour vs YOLO visualization, IoU calculation, performance metrics
- Full implementation pending (foundation complete)

#### 9. **Settings Page** ✅ **Fully Functional**
- **General Settings**: Default camera index, measurement unit, detection method
- **System Information**: 
  - Application version
  - Python version
  - PySide6 version
  - OpenCV version
  - Platform and processor details
- Professional read-only display of system configuration

### Technical Architecture

#### Application Controller (`app_controller.py`)
- **Central Coordination**: Manages all CV engine interactions, keeps GUI logic separate from business logic
- **State Management**: Tracks camera status, calibration state, detection results, FPS, measurement count
- **Engine Access**: Provides clean APIs for preprocessing, segmentation, detection, calibration, measurement
- **Thread Management**: Handles camera worker lifecycle, ensures proper resource cleanup
- **Signal/Slot Communication**: Emits signals for state changes (camera connected, calibration changed, errors)

#### Background Workers (Thread-Safe Processing)
- **CameraWorker**: Continuous frame acquisition in separate thread with FPS calculation
- **VideoWorker**: Video file playback with progress tracking
- **ImageProcessingWorker**: Phase 3–4 pipeline execution without blocking GUI
- **DetectionWorker**: Contour or YOLO detection in background thread
- **MeasurementWorker**: Phase 7 measurement calculation off main thread

**Thread Safety**:
- All workers inherit from `QObject` and use `QThread`
- Signal/slot communication prevents cross-thread GUI updates
- Proper thread lifecycle management (start, stop, cleanup)
- Resource release on worker completion
- Error propagation through signals

#### Reusable Widgets
- **ImageViewer**: OpenCV image display with zoom, fit-to-window, aspect ratio preservation
- **VideoViewer**: Live feed display with FPS overlay, detection count, status bar
- **ResultPanel**: Table widget for detection/measurement results with alternating row colors
- **MetricCard**: Dashboard KPI cards with large values, icons, success/error states
- **StatusIndicator**: Color-coded status dots (green/red/orange/gray) with labels
- **SidebarWidget**: Navigation buttons with active state highlighting
- **TopBarWidget**: Page title display with system status indicators
- **NotificationWidget**: Dismissible notification banners with auto-hide
- **ControlPanel**: Reusable container for grouped controls

#### Utility Modules
- **image_converter.py**: 
  - OpenCV (BGR) ↔ Qt (RGB) conversion
  - Numpy array → QImage/QPixmap
  - Grayscale and color support
  - Memory-aligned conversions
  - Placeholder image generation
- **ui_helpers.py**: 
  - Widget factory functions (labels, buttons, layouts)
  - Layout helpers (clear_layout, spacers, separators)
  - Formatting utilities (numbers, durations, text truncation)
  - Card container creation
- **validators.py**: 
  - Numeric input validation (int, float, ranges)
  - File path validation (existence, extensions)
  - Camera index validation
  - Confidence threshold validation (0.0–1.0)
  - Filename sanitization

#### Styling System
- **colors.py**: Complete professional dark theme palette with semantic colors
- **theme.py**: Typography, spacing, dimensions, animation configurations
- **styles.qss**: 800+ line QSS stylesheet with:
  - Consistent button styles (default, primary, success, danger, warning)
  - Form controls (line edits, combo boxes, spin boxes, sliders)
  - Tables with custom headers and selection states
  - Progress bars, tabs, group boxes
  - Scrollbar styling
  - Hover and focus states
  - Tooltips and status bars

### Integration with Phase 1–8

**Phase 1 (Configuration)**:
- Uses `config.settings` singleton for all configuration values
- Respects `.env` environment variables
- Automatic directory creation
- Logging integration

**Phase 2 (Camera Acquisition)**:
- `CameraManager` integration via `CameraWorker`
- Proper camera device selection and release
- Frame metadata tracking
- Error handling for unavailable cameras

**Phase 3 (Preprocessing)**:
- Direct `PreprocessingEngine` integration
- Real-time configuration updates
- Grayscale conversion, blur, CLAHE
- Pipeline visualization

**Phase 4 (Segmentation)**:
- `SegmentationEngine` integration
- Multiple thresholding methods
- Edge detection support
- Morphological operations
- Binary mask display

**Phase 5 (Contour Detection)**:
- `ContourDetector` integration
- Real-time object detection
- Bounding box visualization
- Contour filtering by area, aspect ratio

**Phase 6 (Calibration)**:
- `CalibrationEngine` integration
- Profile management and activation
- Scale and perspective calibration support
- Coordinate transformation
- Measurement enablement

**Phase 7 (Measurement)**:
- `MeasurementEngine` integration
- Physical dimension calculation
- Unit conversion (mm, cm, m, in)
- Measurement validation
- Real-time measurement display

**Phase 8 (YOLO)**:
- `YOLODetector` integration
- Model loading and initialization
- Real-time inference
- Class labels and confidence scores
- `DetectionComparator` for contour vs YOLO comparison

### Launch Instructions

#### Method 1: GUI Application (Recommended)
```bash
# From project root
python -m src.gui.main
```

#### Method 2: Original CLI (Still Available)
```bash
# Environment check
python main.py

# Camera preview
python main.py --preview camera

# Live detection
python main.py --detect camera

# Calibration demo
python main.py --calibrate scale
```

### Testing

#### GUI Test Suite (Phase 9)

**Test Files**:
- `tests/gui/test_main_window.py` — Main window creation, navigation, controller initialization
- `tests/gui/test_widgets.py` — ImageViewer, MetricCard, StatusIndicator, Sidebar
- `tests/gui/test_app_controller.py` — AppController state management, engine access
- `tests/gui/test_workers.py` — Background workers with mocked hardware
- `tests/gui/test_image_converter.py` — OpenCV ↔ Qt conversion utilities

**Run GUI Tests**:
```bash
# All GUI tests
pytest tests/gui/ -v

# Specific test file
pytest tests/gui/test_main_window.py -v

# With coverage
pytest tests/gui/ --cov=src.gui --cov-report=html
```

**Note**: GUI tests use `pytest-qt` for Qt event loop testing. Tests with actual camera/YOLO models use mocks to avoid hardware dependencies.

#### Full Test Suite (All Phases)
```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=html

# View coverage
# Open htmlcov/index.html in browser
```

### Dependencies Added in Phase 9

```
pytest-qt>=4.3.0  # Qt GUI testing framework
```

All other Phase 9 dependencies (PySide6, numpy, opencv-python) were already present from Phase 1.

### File Structure (Phase 9 Additions)

```
src/gui/
├── __init__.py
├── main.py                       # GUI entry point
├── main_window.py                # Main application window
├── app_controller.py             # Business logic coordinator
│
├── pages/                        # Application pages
│   ├── __init__.py
│   ├── dashboard_page.py         # ✅ Full implementation
│   ├── live_detection_page.py    # ✅ Full implementation  
│   ├── image_processing_page.py  # ✅ Full implementation
│   ├── object_detection_page.py  # Placeholder
│   ├── measurement_page.py       # Placeholder
│   ├── calibration_page.py       # Placeholder
│   ├── comparison_page.py        # Placeholder
│   └── settings_page.py          # ✅ Full implementation
│
├── widgets/                      # Reusable UI components
│   ├── __init__.py
│   ├── sidebar.py               # Navigation sidebar
│   ├── topbar.py                # Page title and status bar
│   ├── image_viewer.py          # OpenCV image display
│   ├── video_viewer.py          # Live feed display
│   ├── result_panel.py          # Detection results table
│   ├── metric_card.py           # Dashboard metrics
│   ├── status_indicator.py      # Status dots
│   ├── control_panel.py         # Grouped controls
│   └── notification_widget.py   # Toast notifications
│
├── workers/                      # Background processing
│   ├── __init__.py
│   ├── camera_worker.py         # Camera acquisition thread
│   ├── video_worker.py          # Video playback thread
│   ├── image_processing_worker.py  # Preprocessing thread
│   ├── detection_worker.py      # Detection thread
│   └── measurement_worker.py    # Measurement thread
│
├── styles/                       # Theming and styling
│   ├── __init__.py              # QSS stylesheet loader
│   ├── colors.py                # Color palette
│   ├── theme.py                 # Typography, spacing, dimensions
│
└── utils/                        # Utility functions
    ├── __init__.py
    ├── image_converter.py       # OpenCV ↔ Qt conversion
    ├── ui_helpers.py            # Widget factories
    └── validators.py            # Input validation
```

### Screenshots

*Note: Actual screenshots should be captured after running the application.*

**Dashboard Page**:
- Metric cards showing camera status, object count, FPS
- System status indicators
- Professional dark theme

**Live Detection Page**:
- Real-time camera feed with detection overlays
- Control panel with method selection
- Results table with live updates
- FPS counter and status bar

**Image Processing Page**:
- Side-by-side original and processed image comparison
- Interactive preprocessing controls
- Segmentation method selection
- Real-time preview

### Known Limitations

1. **Placeholder Pages**: Object Detection, Measurement, Calibration, and Comparison pages have basic layouts but pending full interactive implementation.

2. **Camera Compatibility**: Tested with standard USB webcams. Some specialized cameras may require driver configuration.

3. **YOLO Model**: First detection requires model download (automatic with internet connection). Subsequent runs use cached model.

4. **Performance**: Real-time detection FPS depends on:
   - Camera resolution (default 1280×720)
   - Detection method (YOLO is slower than contours)
   - CPU/GPU availability
   - Preprocessing/segmentation enabled

5. **Thread Safety**: While workers use proper Qt threading, rapid navigation changes during active processing may require camera restart.

### Future Enhancements (Beyond Phase 9)

- Complete remaining placeholder pages with full functionality
- Add calibration point selection UI with mouse interaction
- Implement measurement table export (CSV, Excel)
- Add detection result history browser
- Implement video recording with annotations
- Add batch image processing
- Light theme support
- Multi-language internationalization
- Customizable keyboard shortcuts
- Dockable panels for advanced users

### Troubleshooting

**Issue**: Application won't start, "PySide6 not installed"
```bash
pip install PySide6>=6.6.0
```

**Issue**: Camera not detected
- Check camera index in settings (default 0)
- Verify camera permissions (Windows: Privacy Settings → Camera)
- Try `python main.py --preview camera --index 1` to test alternate indices

**Issue**: YOLO detection fails
- Ensure internet connection for first-time model download
- Check `models/` directory has write permissions
- Verify sufficient disk space (~10 MB for YOLOv8n)

**Issue**: GUI freezes during processing
- This indicates a worker thread issue. Restart the application
- Check logs in `logs/application.log` for thread errors

**Issue**: Black screen in image viewer
- Verify image file format is supported (JPG, PNG, BMP, TIFF)
- Check image is not corrupted
- Try a different test image

**Issue**: Tests fail with "no display"
- GUI tests require a display (X server on Linux, normal desktop on Windows/macOS)
- For headless testing, use `xvfb-run pytest tests/gui/` on Linux

### Performance Optimization Tips

1. **Lower Camera Resolution**: In Live Detection, lower resolution = higher FPS
2. **Disable Preprocessing**: For simple scenes, turn off preprocessing/segmentation
3. **Frame Skipping**: Live Detection processes every 2nd frame by default (editable in code)
4. **Use Contour Detection**: Much faster than YOLO for simple object counting
5. **GPU Acceleration**: YOLO automatically uses CUDA if available

---


---

## Phase 10 — Data Management and Reporting

Phase 10 adds persistent storage, measurement history, professional report
generation, multi-format data export, and statistical analytics to the
existing Phase 9 desktop application.

---

### Phase 10 Architecture

```
src/
├── database/                     # SQLite persistence via SQLAlchemy ORM
│   ├── __init__.py
│   ├── database_config.py        # Paths, pool settings, page sizes
│   ├── database_manager.py       # Connection, table creation, session_scope()
│   ├── exceptions.py             # DatabaseError hierarchy
│   ├── migrations.py             # Schema versioning (currently v1)
│   ├── models.py                 # ORM: 5 tables
│   ├── session_manager.py        # High-level session save (Phase 7+8 integration)
│   └── repositories/
│       ├── session_repository.py
│       ├── measurement_repository.py
│       ├── detection_repository.py
│       └── calibration_repository.py
│
├── history/                      # Search, filter, paginate, delete sessions
│   ├── history_filter.py         # Fluent filter-criteria builder
│   ├── history_manager.py        # Retrieve, delete, detail view
│   ├── history_search.py         # Text-based search operations
│   └── history_service.py        # Unified facade (recommended entry point)
│
├── reports/                      # PDF report generation with ReportLab
│   ├── report_config.py          # Page size, margins, output directory
│   ├── report_template.py        # Colors, fonts, table styles
│   ├── pdf_generator.py          # Multi-page PDF builder
│   ├── report_generator.py       # Coordinates DB retrieval + PDF generation
│   └── report_manager.py        # List, open, delete report files
│
├── export/                       # CSV, Excel, JSON exporters
│   ├── csv_exporter.py
│   ├── excel_exporter.py         # 5-sheet XLSX workbook
│   ├── json_exporter.py
│   └── export_manager.py         # Unified export facade
│
└── analytics/                    # Statistical summaries
    ├── analytics_models.py       # AnalyticsSummary, DimensionStats, …
    ├── statistics_calculator.py  # Per-unit stats (groups by unit)
    └── analytics_engine.py       # Full summary computation
```

**New GUI pages** (integrated into the Phase 9 sidebar):

```
src/gui/pages/
├── history_page.py               # Session table, search, filters, detail dialog
├── analytics_page.py             # Summary cards, stats tables
└── reports_page.py               # Generate reports, manage output files
```

---

### Database Architecture

Phase 10 uses **SQLite** via **SQLAlchemy 2** ORM.

#### Tables

| Table | Description |
|---|---|
| `measurement_sessions` | One row per detection / measurement run |
| `object_measurements` | One row per detected object (Phase 7 result) |
| `detection_records` | Raw YOLO detection data (Phase 8 result) |
| `calibration_records` | Snapshot of Phase 6 calibration profiles |
| `report_records` | Generated report file metadata |

#### Key design decisions

- **Foreign-key constraints** are enforced at the SQLite level via `PRAGMA foreign_keys=ON`.
- **Cascade deletion** — deleting a session removes all its measurements, detections, and reports.
- **WAL journal mode** for better concurrent read performance.
- **Schema version 1** recorded in the `schema_version` table on first initialization.

#### Database location

```
<project_root>/
└── data/
    └── measurements.db      # Created automatically on first run
```

Override the path with:

```python
from src.database import DatabaseManager
db = DatabaseManager(database_path="/custom/path/measurements.db")
db.initialize()
```

---

### Database Initialization

The database creates itself the first time `initialize()` is called.

```python
from src.database import DatabaseManager

db = DatabaseManager()
db.initialize()

print(db.health_check())       # True
print(db.get_session_count())  # 0 on fresh database
```

You do not need to run any migrations or SQL scripts manually.

---

### Saving Measurement Sessions

Pass actual Phase 7 and Phase 8 result objects to `SessionManager`:

```python
from src.database import DatabaseManager
from src.database.session_manager import SessionManager

# measurement_result : MeasurementResult  (Phase 7)
# yolo_result        : YOLOResult          (Phase 8, optional)
# calibration_profile: CalibrationProfile  (Phase 6, optional)

db = DatabaseManager()
db.initialize()

manager = SessionManager(db)
session_id = manager.save_session(
    name="Lab Measurement — 2026-12-03",
    source_type="image",           # 'image' | 'video' | 'webcam'
    source_path="datasets/sample.jpg",
    detection_method="yolo",       # 'contour' | 'yolo'
    measurement_result=measurement_result,
    yolo_result=yolo_result,
    calibration_profile=calibration_profile,
    notes="10 cm reference ruler used",
)
print(f"Saved: {session_id}")
```

What gets written in one transaction:

1. `measurement_sessions` — one row with aggregate counts.
2. `object_measurements` — one row per `ObjectMeasurement` in the result.
3. `detection_records` — one row per `YOLODetection` (if YOLO result provided).
4. `calibration_records` — one snapshot row (if profile provided, skipped if already exists).

---

### Measurement History

```python
from src.history import HistoryService

service = HistoryService(db)

# All sessions, newest first
sessions, total = service.get_recent_sessions(page=1, page_size=50)

# Search by name (case-insensitive substring)
sessions, total = service.search_by_name("lab", page=1)

# Filter by multiple criteria
from datetime import datetime, timedelta
sessions, total = service.filter_sessions(
    detection_method="yolo",
    date_from=datetime.now() - timedelta(days=7),
    has_calibration=True,
    page=1,
    page_size=20,
)

# Full detail for one session
detail = service.get_session_detail(session_id)
print(detail["session"])
print(detail["measurements"])   # list of dicts
print(detail["calibration"])    # dict or None

# Delete
success, msg = service.delete_session(session_id)

# Delete multiple
deleted, failed, errors = service.delete_multiple(["id_1", "id_2"])
```

#### Searching and Filtering

| Method | Description |
|---|---|
| `search_by_name(query)` | Case-insensitive substring on session name |
| `search_by_session_id(id)` | Exact match |
| `search_by_class(class_name)` | Sessions containing YOLO detections of that class |
| `filter_sessions(...)` | Date range, method, status, calibration, pagination |
| `apply_filter(HistoryFilter)` | Fluent filter object interface |

---

### Report Generation

#### PDF Report

```python
from src.reports import ReportGenerator, ReportConfig

config = ReportConfig(
    output_dir="results/reports",   # destination folder
    include_statistics=True,        # statistical summary section
    page_size="A4",                 # 'A4' | 'Letter' | 'Legal'
    orientation="portrait",
)

generator = ReportGenerator(db, config)
pdf_path = generator.generate_pdf_report(
    session_id=session_id,
    save_to_db=True,     # records the report in report_records table
)
print(f"Report: {pdf_path}")
```

#### PDF Report Contents

| Section | Content |
|---|---|
| **Header** | Application title, session name, generation timestamp |
| **Session Information** | Session ID, source, method, calibration, object counts |
| **Measurement Results** | Table: Object ID, Class, Width, Height, Area, Perimeter, Unit, Status |
| **Statistical Summary** | Average / min / max dimensions (successful measurements only) |
| **Footer** | Page number, disclaimer |

Tables automatically split across pages for large measurement sets.

---

### Data Export

All exporters are accessed through the unified `ExportManager`:

```python
from src.export import ExportManager

exporter = ExportManager(db, output_dir="results/exports")

# Single session
csv_files = exporter.export_to_csv(session_id)
# Returns: {'summary': Path, 'measurements': Path, 'detections': Path}

xlsx_path = exporter.export_to_excel(session_id)
json_path = exporter.export_to_json(session_id)

# All formats at once
result = exporter.export_all_formats(session_id)

# Multiple sessions into one file
xlsx_path = exporter.export_multiple_to_excel(["session_1", "session_2"])
```

#### CSV Export

Three files per session:

| File | Rows |
|---|---|
| `<name>_summary.csv` | 1 row — session metadata |
| `<name>_measurements.csv` | 1 row per object measurement |
| `<name>_detections.csv` | 1 row per raw detection |

Encoding: **UTF-8 with BOM** (compatible with Excel on Windows).
Missing optional fields are written as empty strings, not `None`.

#### Excel Export

A single `.xlsx` workbook with **5 sheets**:

| Sheet | Contents |
|---|---|
| Session Summary | Session metadata and counts |
| Object Measurements | All measurement records |
| Detection Records | Raw detection data |
| Calibration Info | Calibration profile snapshot |
| Statistics | Computed statistical summary |

Features: styled header rows, alternating row colors, auto-filter, frozen first row, auto-adjusted column widths.

#### JSON Export

```json
{
  "export_metadata": {
    "timestamp": "2026-12-03T10:30:00",
    "format_version": "1.0"
  },
  "session": { "..." },
  "calibration": { "..." },
  "measurements": [ { "..." } ],
  "detections": [ { "..." } ],
  "reports": [],
  "summary": { "..." }
}
```

Encoding: UTF-8, 2-space indent, ISO 8601 timestamps.

---

### Analytics

```python
from src.analytics import AnalyticsEngine

engine = AnalyticsEngine(db)
summary = engine.get_full_summary(preferred_unit="cm")

print(summary.total_sessions)
print(summary.successful_measurements)
print(f"Success rate: {summary.success_rate:.1f}%")

# Dimension statistics grouped by unit
for unit, stats in summary.dimension_stats_by_unit.items():
    print(f"{unit}: avg_width={stats.avg_width:.2f}, count={stats.count}")

# Detection method distribution
dist = summary.method_distribution
print(dist.method_counts)       # {'yolo': 25, 'contour': 15}
print(dist.get_percentage("yolo"))  # 62.5

# Session activity (last 30 days)
activity = engine.get_recent_activity(days=30, period="daily")
for timestamp, count in activity.activity_data:
    print(f"{timestamp.date()}: {count} sessions")
```

**Important:** statistics are always grouped by `length_unit` to prevent mixing
incompatible values (e.g. cm measurements and mm measurements are never averaged
together). Failed measurements are excluded from all dimension statistics.

---

### Application Data Directory

| Path | Contents |
|---|---|
| `data/measurements.db` | SQLite database (auto-created) |
| `results/reports/` | Generated PDF reports |
| `results/exports/` | CSV / Excel / JSON exports |

All paths are relative to the project root and configurable via constructor arguments.

---

### Phase 10 GUI Integration

Three new pages are accessible from the **DATA & REPORTS** section of the sidebar:

| Page | Description |
|---|---|
| **History** | Searchable, filterable table of all sessions with detail view, export, and delete |
| **Analytics** | Summary cards and statistics tables computed from stored records |
| **Reports** | Generate PDF / CSV / Excel / JSON for any session; manage previous files |

The **Measurement** page has been updated with a **Save Session** panel:

- Session name input
- Detection method and source type selectors
- Notes field
- **Save Session** button — writes to the database in a background thread
- **PDF Report**, **CSV**, **Excel**, **JSON** quick-export buttons (require a saved session)

---

### Database Backup and Restoration

SQLite databases are single files. Backup by copying the file while no writes are
in progress, or use the SQLite online backup API.

```python
# Manual backup
import shutil
from pathlib import Path

src = Path("data/measurements.db")
dst = Path("data/measurements_backup_20261203.db")
shutil.copy2(src, dst)

# Restore: copy backup over the main file (stop application first)
shutil.copy2(dst, src)
```

For programmatic backup during operation use the `sqlite3` backup API:

```python
import sqlite3

src_conn = sqlite3.connect("data/measurements.db")
bak_conn = sqlite3.connect("data/backup.db")
src_conn.backup(bak_conn)
bak_conn.close()
src_conn.close()
```

Always verify a backup file opens without errors before relying on it.

---

### Running Phase 10 Tests

```powershell
# Windows — activate virtual environment first
.\.venv\Scripts\Activate.ps1

# Run only Phase 10 tests
pytest tests/database/ tests/history/ tests/export/ tests/analytics/ tests/reports/ -v

# Run with coverage
pytest tests/database/ tests/history/ tests/export/ tests/analytics/ tests/reports/ `
       -v --cov=src/database --cov=src/history --cov=src/export `
       --cov=src/analytics --cov=src/reports --cov-report=term-missing

# Run the full Phase 1–10 suite
pytest tests/ -v
```

```bash
# Linux / macOS
source .venv/bin/activate

pytest tests/database/ tests/history/ tests/export/ tests/analytics/ tests/reports/ -v

pytest tests/ -v
```

**Expected Phase 10 results:**

```
tests/database/test_database_manager.py    10 passed
tests/database/test_models.py               9 passed
tests/database/test_repositories.py        20 passed
tests/database/test_session_manager.py      8 passed
tests/history/test_history_service.py      19 passed
tests/export/test_exporters.py             21 passed
tests/analytics/test_analytics_engine.py  21 passed
tests/reports/test_pdf_generator.py        13 passed
────────────────────────────────────────────────────
121 passed in ~25s
```

---

### Phase 10 Dependencies

The following packages are required (all listed in `requirements.txt`):

| Package | Version | Purpose |
|---|---|---|
| `sqlalchemy` | ≥ 2.0 | ORM and database connection management |
| `reportlab` | ≥ 4.0 | PDF report generation |
| `openpyxl` | ≥ 3.1 | Excel XLSX export |
| `pandas` | ≥ 2.2 | Data manipulation (available for future analytics enhancements) |

Install with:

```bash
pip install -r requirements.txt
```

---

### Phase 10 Known Limitations

- Original user image files are **never deleted** when a session is deleted. Only database records and application-generated report files are removed.
- Dimension statistics use floating-point arithmetic and are subject to standard floating-point rounding. For high-precision applications, verify results independently.
- Database backup is not automated. Back up `data/measurements.db` manually or integrate with a scheduled job.
- The `schema_version` table supports future migrations but no automated migration scripts exist beyond the initial schema (version 1).

---

## Phase 11 — System Integration and Optimization

Phase 11 integrates, optimizes, and validates the complete application built
across Phases 1–10. No completed phase was rewritten and no existing
functionality was removed; the work below fixes genuine integration defects
and adds a new monitoring, pipeline, and benchmarking layer.

### 1. Complete System Architecture

```
Image / Video / Webcam  (src.camera)
        │
        ▼
Image Acquisition   ── CameraWorker (QThread, rolling FPS)
        │
        ▼
Preprocessing       ── src.preprocessing
        │
        ▼
Segmentation        ── src.segmentation
        │
        ├── Contour Detection      ── src.detection
        └── YOLO Detection         ── src.yolo (optional)
        │
        ▼
Camera Calibration  ── src.calibration (scale / perspective)
        │
        ▼
Object Measurement  ── src.measurement
        │
        ▼
Visualization       ── DetectionVisualizer / MeasurementVisualizer / YOLOVisualizer
        │
        ▼
Database Storage    ── src.database (SQLite, shared DatabaseManager)
        │
        ▼
Analytics & Reports ── src.analytics, src.reports, src.export
        │
        ▼
Data Export         ── CSV / Excel / JSON / PDF
```

New Phase 11 packages:

```
src/monitoring/          # performance, resources, health
├── monitoring_models.py     # dataclasses: timings, FPS, CPU/GPU/memory, health
├── metrics_collector.py    # thread-safe rolling history + statistics
├── performance_monitor.py  # stage timing, FPS, background resource sampler
├── system_monitor.py       # psutil CPU/memory, torch CUDA GPU
├── pipeline_monitor.py     # instrumented CV stage calls
└── health_checker.py       # structured environment health checks

src/pipeline/            # real-time pipeline coordination (Qt-free)
├── pipeline_manager.py      # bounded queue, frame dropping, stage toggles
└── (used by the GUI via) src/gui/workers/pipeline_worker.py

src/benchmarks/          # repeatably measured performance benchmarks
└── benchmark_runner.py     # per-stage + full-pipeline timing, JSON/CSV output
```

### 2. Pipeline Execution

The `PipelineManager` (`src/pipeline/pipeline_manager.py`) coordinates frame
acquisition through the full chain. It is Qt-free (plain `threading` +
`queue.Queue`) and used by the GUI through the `PipelineWorker` QObject bridge:

- **Bounded input queue** (default 3 frames, `FRAME_QUEUE_SIZE`).
- **Drop policy** `drop_oldest` (default) or `block` — outdated frames are
  discarded when processing falls behind, so the display never shows stale
  detections.
- Every frame carries a **sequential ID and acquisition timestamp**; results
  echo both, and the GUI rejects results older than the last displayed one.
- Each stage (preprocessing, segmentation, detection, measurement) can be
  **enabled/disabled at runtime**.
- Supports **contour and YOLO** detection, switchable per frame.
- **Graceful shutdown** releases engines (including the YOLO model) and drains
  the queue.

The Phase 9 `LiveDetectionPage` previously ran the whole contour pipeline
inside a Qt signal handler on the GUI thread (10–50 ms per frame, 100–500 ms
for YOLO). It now only receives finished results; all CV processing runs in
the pipeline thread.

### 3. Performance Monitoring

`PerformanceMonitor` (`src/monitoring/performance_monitor.py`) measures with
real wall-clock timing:

- Stage durations (context-manager `stage()` API) and full-pipeline runs
- Rolling-window FPS (2 s window) plus session average
- Background system-resource sampling at a configurable interval
- All metrics stored in a bounded `MetricsCollector` (default 300 records)

Monitoring is configurable (`MONITORING_ENABLED`, `MONITORING_INTERVAL_MS`,
`PERFORMANCE_LOGGING_ENABLED`, `METRICS_HISTORY_SIZE`) and can be toggled at
runtime from the Settings page (persisted to `.env`). When disabled the
stage-timing API becomes a no-op with near-zero overhead.

### 4. System Health Monitoring

`HealthChecker` checks: Python environment, core and optional dependencies,
OpenCV, PySide6, YOLO model availability, database connectivity, output
directories (writability probed), calibration profiles, camera (opt-in
probe), CPU, and GPU. Results are structured (`SystemHealthReport`) with
statuses `healthy / warning / unavailable / error`.

Integration notes:
- A missing optional GPU is reported as **unavailable**, never as an error —
  CPU-only processing is fully supported.
- The Dashboard runs the health check in a background thread and renders a
  per-component status table plus overall health.

### 5. CPU and GPU Handling

- CPU/memory metrics come from **psutil** (added in Phase 11,
  `psutil>=5.9.0`). Without psutil only core counts are reported — no values
  are fabricated.
- GPU metrics are only produced when a real backend provides them
  (`torch.cuda`). Utilization additionally requires pynvml; without it,
  utilization reads 0 while availability and memory remain accurate.
- YOLO inference device selection reuses the Phase 8 `DeviceManager`
  (CUDA → MPS → CPU fallback), configurable via `YOLO_DEVICE`.

### 6. Performance Optimization (measured problems only)

- **YOLO model reuse** — `AppController.detect_yolo()` re-initialized the
  detector whenever a config was passed; the model is now cached and only
  re-initialized when a genuinely different config is supplied.
  `YOLODetector.release()` frees model memory on shutdown.
- **Bounded frame queue with drop policy** — replaces unbounded signal
  flooding between camera and processing (see Pipeline Execution).
- **Off-GUI-thread processing** — live detection no longer blocks the event
  loop; history session deletion also moved to a background worker.
- **Shared DatabaseManager** — the four data pages each created their own
  engine; they now share one instance via `AppController.get_database_manager()`.
- **Rolling FPS** — the CameraWorker's lifetime-average FPS drifted on long
  sessions; replaced with a 2 s rolling window.
- **Measurement engine reuse** — a fresh `MeasurementEngine` was built per
  measurement call; now cached (Phase 7 calculations untouched).

### 7. Error Recovery

- Engine initialization failures inside a pipeline run produce a structured
  failed result (frame kept, error recorded) instead of crashing the loop.
- Camera disconnection errors propagate to the GUI with a readable message
  and stop the pipeline cleanly (configurable stop timeout
  `CAMERA_THREAD_STOP_TIMEOUT_MS`, with terminate fallback so the camera
  handle is always freed).
- `config.settings.PROJECT_ROOT` is now importable at module level, fixing
  `ImportError` in `database_manager.py`, `measurement_page.py`, and
  `reports_page.py` (these imports previously failed at runtime).
- `AppController.request_measurement()` was implemented (the Measurement page
  referenced it but it did not exist) and `AppState.current_image_path` was
  added, unblocking the save-session flow.

### 8. Resource Management

- `AppController.shutdown()` now stops the performance monitor, waits with
  timeout for all processing threads, releases the YOLO model, and disposes
  the shared database engine.
- `PipelineManager.stop()` drains its queue and releases engines.
- Every page's `cleanup()` stops its timers and worker threads; background
  threads are parented so transient windows (and tests) never leak them.
- `DATA_DIR`, `RESULTS_REPORTS_DIR`, `RESULTS_EXPORTS_DIR`, and
  `BENCHMARK_RESULTS_DIR` are created by `ensure_directories()`.

### 9. End-to-End Testing

New integration suites (`tests/integration/`, `tests/pipeline/`,
`tests/monitoring/`, `tests/benchmarks/`) cover:

- **Image workflow** — load → preprocess → segment → detect → calibrate →
  measure → visualize → save → PDF report → CSV export.
- **Video workflow** — synthetic 20-frame AVI decoded and processed through
  the pipeline manager; 20/20 frames delivered in order.
- **Webcam workflow** — covered by the pipeline/worker tests with mocked
  hardware (physical camera not required in CI).
- **Contour / YOLO / comparison workflows** — YOLO tests run when weights and
  ultralytics are present, otherwise skip with an explicit reason.
- **Database workflow** — save, retrieve, second retrieval after "restart"
  (new manager instance), delete.
- **Reporting workflow** — PDF, CSV, Excel, JSON.

All tests use synthetic images and isolated temporary databases; no
production data is touched and no internet access is required.

### 10. Benchmark Methodology

`BenchmarkRunner` (run via the snippet below) measures each stage with
warm-up iterations excluded, then `iterations` measured runs of real
wall-clock timing, recording average / median / min / max ms and FPS. The
environment (Python, platform, CPU, cores, RAM, GPU, OpenCV) is recorded in
the output. Contour and YOLO timings are only compared under identical
input and machine conditions; confidence values are **not** treated as
equivalent, and no accuracy claims are made — timing only.

Actual results from this machine (640×480 synthetic image, warm-up 3,
iterations 20, CPU-only, 12 logical cores; YOLO skipped — weights not
installed):

| Stage | Avg (ms) | Median (ms) | Min (ms) | Max (ms) | FPS |
|---|---|---|---|---|---|
| Preprocessing | 1.08 | — | — | — | 928.3 |
| Segmentation | 5.92 | — | — | — | 168.9 |
| Contour detection | 0.34 | — | — | — | 2956.7 |
| Measurement | 0.07 | — | — | — | 13633.3 |
| Full pipeline (with measurement) | 8.47 | — | — | — | 118.1 |
| YOLO inference | skipped | — | — | — | — |

Full values (median/min/max per stage) are in
`results/benchmarks/benchmark_20261203_153646.json` / `.csv`.

Run the benchmarks yourself:

```bash
python -c "import sys; sys.path.insert(0,'.'); \
  from src.benchmarks import BenchmarkRunner; \
  BenchmarkRunner(warmup=3, iterations=20).run_all() or None; \
  br = BenchmarkRunner(warmup=3, iterations=20); br.run_all(); print(br.save())"
```

### 11. Measurement Validation

- Calibration is validated before physical measurement; uncalibrated runs
  return pixel measurements with explicit `calibration_required`/`failed`
  statuses, never fake physical values.
- Per-object statuses (`success / partial / failed / calibration_required`)
  are stored with every database row; statistics only count successful
  measurements.
- YOLO bounding-box measurements are marked as approximate (rectangular
  bbox, not the object boundary); contour measurements use actual contours.
- Detection confidence is never treated as measurement accuracy.
- Phase 7 measurement calculations were preserved (verified against a known
  synthetic object: 240 px at 10 px/cm measured 24.0 cm ± 1.5).

### 12. Known Limitations

- YOLO detection requires `ultralytics` and weights in `models/`; neither is
  installed in this environment, so YOLO tests and the YOLO benchmark are
  skipped. Contour detection is fully functional.
- GPU utilization counters additionally require `pynvml`; without it
  utilization reads 0 % on supported GPUs.
- The live pipeline downsizes frames exceeding `MAX_PROCESSING_WIDTH/HEIGHT`
  for detection speed; original-resolution frames are used for display and
  annotation.
- Settings-page general settings (camera index, unit, default method) are
  display-only; only the monitoring toggle is persisted. Full settings
  persistence is deferred to Phase 12.
- Benchmark timings vary by machine load; re-run on the target hardware for
  meaningful numbers.

### Phase 11 Test Commands

```bash
# New Phase 11 suites
pytest tests/monitoring tests/pipeline -v
pytest tests/integration tests/benchmarks -v

# Complete Phases 1–11 suite
pytest tests/ -q
```

**Verified result (this machine):** `1350 passed, 3 skipped, 0 failed`
(skips = YOLO weights/ultralytics unavailable) in ≈ 49 s.

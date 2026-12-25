"""
reports.report_config
---------------------
Configuration for report generation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ReportConfig:
    """
    Configuration for report generation.
    
    Attributes
    ----------
    output_dir : Path or str
        Directory where reports will be saved.
    include_images : bool
        If True, embed detection/measurement images in PDF.
    include_statistics : bool
        If True, include statistical summary section.
    include_validation_messages : bool
        If True, include validation messages for each measurement.
    page_size : str
        'A4' | 'Letter' | 'Legal'
    orientation : str
        'portrait' | 'landscape'
    title : str
        Report title (can be overridden per report).
    author : str
        Report author field.
    subject : str
        PDF subject metadata.
    max_image_width : float
        Maximum image width in points (1 inch = 72 points).
    max_image_height : float
        Maximum image height in points.
    table_max_rows_per_page : int
        Maximum measurement rows before splitting to next page.
    """

    output_dir: Path | str = "results/reports"
    include_images: bool = True
    include_statistics: bool = True
    include_validation_messages: bool = False
    page_size: str = "A4"
    orientation: str = "portrait"
    title: str = "Measurement Report"
    author: str = "Real-Time Object Detection and Measurement System"
    subject: str = "Object Detection and Measurement Results"
    max_image_width: float = 400.0
    max_image_height: float = 300.0
    table_max_rows_per_page: int = 50

    def __post_init__(self):
        """Convert output_dir to Path if needed."""
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)

    def ensure_output_dir(self) -> None:
        """Create the output directory if it doesn't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        """Return a dict representation of this config."""
        return {
            "output_dir": str(self.output_dir),
            "include_images": self.include_images,
            "include_statistics": self.include_statistics,
            "include_validation_messages": self.include_validation_messages,
            "page_size": self.page_size,
            "orientation": self.orientation,
            "title": self.title,
            "author": self.author,
            "subject": self.subject,
        }

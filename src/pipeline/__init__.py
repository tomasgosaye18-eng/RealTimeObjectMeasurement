"""
src.pipeline
=============
Phase 11 — real-time processing pipeline coordination.

Public API
----------
PipelineManager
    Thread-safe pipeline coordinator with bounded queue and frame-drop.
FrameTask
    Input unit: frame + metadata.
PipelineResult
    Output unit: annotated frame + timing record.
"""

from src.pipeline.pipeline_manager import FrameTask, PipelineManager, PipelineResult

__all__ = ["PipelineManager", "FrameTask", "PipelineResult"]

"""
video_worker.py
===============
Background worker for video file processing.
"""

import numpy as np
from PySide6.QtCore import QObject, Signal, QThread
from typing import Optional

from src.camera import VideoSource
from src.camera.exceptions import CameraModuleError


class VideoWorker(QObject):
    """Background worker for video file frame extraction."""
    
    frame_ready = Signal(np.ndarray, int)  # frame, frame_number
    progress_updated = Signal(int, int)  # current, total
    error_occurred = Signal(str)
    finished = Signal()
    
    def __init__(self, video_path: str):
        super().__init__()
        self._video_path = video_path
        self._running = False
        self._video: Optional[VideoSource] = None
    
    def run(self) -> None:
        """Main worker loop."""
        self._running = True
        
        try:
            self._video = VideoSource()
            self._video.open_video(self._video_path)
            
            total_frames = self._video.get_frame_count()
            frame_num = 0
            
            while self._running:
                frame = self._video.read_frame()
                
                if frame is None:
                    break
                
                self.frame_ready.emit(frame.copy(), frame_num)
                self.progress_updated.emit(frame_num, total_frames)
                
                frame_num += 1
                QThread.msleep(30)  # Simulate ~30 FPS playback
        
        except CameraModuleError as e:
            self.error_occurred.emit(f"Video error: {e}")
        
        except Exception as e:
            self.error_occurred.emit(f"Unexpected error: {e}")
        
        finally:
            if self._video is not None:
                self._video.release()
            
            self._running = False
            self.finished.emit()
    
    def stop(self) -> None:
        """Stop worker."""
        self._running = False

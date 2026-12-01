"""Threaded OpenCV camera capture supporting local webcams and phone RTSP/MJPEG streams."""

import threading
import time
from typing import Optional

import cv2
import numpy as np


class CameraStream:
    """Continuously reads frames on a background thread to avoid buffer lag."""

    def __init__(self, source: str = "0") -> None:
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None

    def start(self, source: Optional[str] = None) -> None:
        if source is not None:
            self.source = source
        self.stop()
        src: int | str = int(self.source) if self.source.isdigit() else self.source
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            self.last_error = f"Could not open camera source: {self.source}"
            return
        self.last_error = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _reader_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.03)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

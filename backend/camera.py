"""Threaded OpenCV camera capture supporting local webcams and phone RTSP/MJPEG streams."""

import sys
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

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.source.isdigit():
            idx = int(self.source)
            if sys.platform == "darwin":
                cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
                if cap.isOpened():
                    return cap
                cap.release()
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                return cap
            cap.release()
            return None

        cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def start(self, source: Optional[str] = None) -> None:
        if source is not None:
            self.source = source
        self.stop()
        with self._lock:
            self._frame = None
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
        fail_count = 0
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._cap = self._open_capture()
                if self._cap is None:
                    self.last_error = f"Waiting for camera source: {self.source} (try 0, 1, or click Switch Camera)"
                    time.sleep(1.5)
                    continue
                self.last_error = None
                fail_count = 0

            ok, frame = self._cap.read()
            if ok and frame is not None:
                fail_count = 0
                with self._lock:
                    self._frame = frame
            else:
                fail_count += 1
                # Continuity Camera & RTSP streams can take 2-4s to deliver their first frame
                if fail_count >= 120:
                    self.last_error = f"Camera stream lost ({self.source}), reconnecting..."
                    print(f"[camera] {self.last_error}", flush=True)
                    self._cap.release()
                    self._cap = None
                    fail_count = 0
                    time.sleep(1.0)
                else:
                    time.sleep(0.05)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

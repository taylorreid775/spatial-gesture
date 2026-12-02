"""Threaded OpenCV camera capture supporting webcams, RTSP/MJPEG streams, and offline video/image replay."""

from pathlib import Path
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".avi", ".webm", ".m4v"}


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
        self._file_crop_box: Optional[tuple[int, int, int, int]] = None

    def _resolved_path(self) -> Optional[Path]:
        if self.source.isdigit() or "://" in self.source:
            return None
        p = Path(self.source).expanduser()
        return p if p.exists() else None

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

        p = self._resolved_path()
        target = str(p) if p is not None else self.source
        cap = cv2.VideoCapture(target)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    @staticmethod
    def _detect_studio_viewport(frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """If replaying a screen recording of Spatial Gesture Studio, auto-crop out the UI chrome."""
        h, w = frame.shape[:2]
        if w < 1200 or h < 700:
            return None
        # Check if right ~15% is dark sidebar (#161922 ~ gray 22-30) and top ~6% is dark topbar
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        right_strip = float(np.median(gray[int(h * 0.15) : int(h * 0.85), int(w * 0.88) :]))
        top_strip = float(np.median(gray[: int(h * 0.05), : int(w * 0.80)]))
        center_med = float(np.median(gray[int(h * 0.20) : int(h * 0.80), int(w * 0.15) : int(w * 0.70)]))
        if right_strip < 38 and top_strip < 38 and center_med > 45:
            mask = gray > 18
            mask[: int(h * 0.08), :] = False
            mask[:, int(w * 0.84) :] = False
            ys, xs = np.where(mask)
            if len(xs) > 500:
                y1, y2, x1, x2 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
                if (x2 - x1) > w * 0.45 and (y2 - y1) > h * 0.45:
                    return (x1, y1, x2, y2)
        return None

    def start(self, source: Optional[str] = None) -> None:
        if source is not None:
            self.source = source
        self.stop()
        with self._lock:
            self._frame = None
        self._file_crop_box = None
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
        local_path = self._resolved_path()

        # Static image replay mode (camera-free fixture testing at ~20 FPS)
        if local_path is not None and local_path.suffix.lower() in _IMAGE_EXTS:
            img = cv2.imread(str(local_path))
            if img is None:
                self.last_error = f"Could not decode image file: {local_path}"
                return
            self.last_error = None
            with self._lock:
                self._frame = img
            while self._running:
                time.sleep(0.05)
            return

        is_video_file = local_path is not None and local_path.suffix.lower() in _VIDEO_EXTS
        target_dt = 0.0

        while self._running:
            t0 = time.monotonic()
            if self._cap is None or not self._cap.isOpened():
                self._cap = self._open_capture()
                if self._cap is None:
                    self.last_error = f"Waiting for camera source: {self.source} (try 0, 1, or pick a Replay file)"
                    time.sleep(1.5)
                    continue
                self.last_error = None
                fail_count = 0
                if is_video_file:
                    fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 20.0)
                    fps = min(30.0, max(12.0, fps))
                    target_dt = 1.0 / fps

            ok, frame = self._cap.read()
            if ok and frame is not None:
                fail_count = 0
                if is_video_file:
                    if self._file_crop_box is None:
                        self._file_crop_box = self._detect_studio_viewport(frame) or (0, 0, 0, 0)
                    x1, y1, x2, y2 = self._file_crop_box
                    if x2 > x1 and y2 > y1:
                        frame = frame[y1:y2, x1:x2]
                with self._lock:
                    self._frame = frame
                if is_video_file and target_dt > 0:
                    elapsed = time.monotonic() - t0
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
            else:
                if is_video_file and self._cap is not None:
                    # Loop video seamlessly at EOF!
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.02)
                    continue
                fail_count += 1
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

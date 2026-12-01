"""Hand-ray pointing, pinch-to-toggle, and Magic Auto-Calibration vision engine."""

import asyncio
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


@dataclass
class DeviceZone:
    entity_id: str
    name: str
    # Normalized coordinates [0..1]
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "manual"

    def contains(self, x: float, y: float) -> bool:
        return min(self.x1, self.x2) <= x <= max(self.x1, self.x2) and min(self.y1, self.y2) <= y <= max(self.y1, self.y2)


def ray_intersects_box(
    ox: float, oy: float, dx: float, dy: float, zone: DeviceZone, max_dist: float = 1.5
) -> Optional[tuple[float, float]]:
    """Return intersection point (x, y) of normalized ray with box, or None."""
    x_min, x_max = min(zone.x1, zone.x2), max(zone.x1, zone.x2)
    y_min, y_max = min(zone.y1, zone.y2), max(zone.y1, zone.y2)

    if zone.contains(ox, oy):
        return (ox, oy)

    t_min = 0.0
    t_max = max_dist

    for o, d, b_min, b_max in ((ox, dx, x_min, x_max), (oy, dy, y_min, y_max)):
        if abs(d) < 1e-6:
            if o < b_min or o > b_max:
                return None
        else:
            t1 = (b_min - o) / d
            t2 = (b_max - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None

    if t_min <= 0:
        return None
    return (ox + t_min * dx, oy + t_min * dy)


class SpatialVisionEngine:
    """Processes camera frames for pointing rays, wake-hold, pinch triggers, and auto-calibration."""

    def __init__(self) -> None:
        model_path = _ensure_model()
        options = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self.zones: list[DeviceZone] = []
        self.wake_hold_sec: float = 0.40
        self.cooldown_sec: float = 1.20

        self._hover_entity: Optional[str] = None
        self._hover_started_at: float = 0.0
        self._last_trigger_at: float = 0.0
        self._was_pinching: bool = False

        self.status: dict[str, Any] = {
            "hand_detected": False,
            "hovered_entity": None,
            "wake_progress": 0.0,
            "is_pinching": False,
            "last_triggered": None,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        on_trigger: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        """Annotate frame with hand ray, zones, and update gesture state machine."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._landmarker.detect(mp_image)
        now = time.monotonic()

        hit_entity: Optional[str] = None
        hit_point: Optional[tuple[float, float]] = None
        is_pinching = False

        if results.hand_landmarks:
            lm = results.hand_landmarks[0]
            # Index MCP (5) -> Index Tip (8) defines the pointing vector
            mcp = lm[5]
            tip = lm[8]
            thumb = lm[4]

            dx = tip.x - mcp.x
            dy = tip.y - mcp.y
            norm = (dx * dx + dy * dy) ** 0.5
            if norm > 1e-5:
                ux, uy = dx / norm, dy / norm
            else:
                ux, uy = 0.0, -1.0

            # Pinch distance normalized by hand scale (wrist 0 -> middle MCP 9)
            scale = max(((lm[9].x - lm[0].x) ** 2 + (lm[9].y - lm[0].y) ** 2) ** 0.5, 0.05)
            pinch_dist = ((thumb.x - tip.x) ** 2 + (thumb.y - tip.y) ** 2) ** 0.5 / scale
            is_pinching = pinch_dist < 0.35

            # Find closest intersecting zone along ray
            best_dist = 999.0
            for z in self.zones:
                pt = ray_intersects_box(tip.x, tip.y, ux, uy, z)
                if pt is not None:
                    d = ((pt[0] - tip.x) ** 2 + (pt[1] - tip.y) ** 2) ** 0.5
                    if d < best_dist:
                        best_dist = d
                        hit_entity = z.entity_id
                        hit_point = pt

            # Draw pointing ray
            p0 = (int(mcp.x * w), int(mcp.y * h))
            p1 = (
                int((hit_point[0] if hit_point else tip.x + ux * 0.6) * w),
                int((hit_point[1] if hit_point else tip.y + uy * 0.6) * h),
            )
            ray_color = (80, 230, 140) if hit_entity else (255, 180, 60)
            cv2.line(frame, p0, p1, ray_color, 3, cv2.LINE_AA)
            cv2.circle(frame, (int(tip.x * w), int(tip.y * h)), 7, (255, 255, 255), -1)
            if hit_point:
                cv2.circle(frame, p1, 10, (80, 230, 140), 2)

            # Wake-hold state machine
            if hit_entity != self._hover_entity:
                self._hover_entity = hit_entity
                self._hover_started_at = now
            held_sec = (now - self._hover_started_at) if hit_entity else 0.0
            wake_progress = min(1.0, held_sec / self.wake_hold_sec) if hit_entity else 0.0

            # Trigger on pinch rising edge after wake hold + cooldown
            if (
                hit_entity
                and wake_progress >= 1.0
                and is_pinching
                and not self._was_pinching
                and (now - self._last_trigger_at) >= self.cooldown_sec
            ):
                self._last_trigger_at = now
                self.status["last_triggered"] = {"entity_id": hit_entity, "at": time.time()}
                if on_trigger:
                    on_trigger(hit_entity)

            self._was_pinching = is_pinching
            self.status.update({
                "hand_detected": True,
                "hovered_entity": hit_entity,
                "wake_progress": round(wake_progress, 2),
                "is_pinching": is_pinching,
            })
        else:
            self._hover_entity = None
            self._was_pinching = False
            self.status.update({
                "hand_detected": False,
                "hovered_entity": None,
                "wake_progress": 0.0,
                "is_pinching": False,
            })

        return frame


async def auto_calibrate_light(
    get_frame: Callable[[], Optional[np.ndarray]],
    call_service: Callable[[str, str], Any],
    entity_id: str,
    name: str,
) -> Optional[DeviceZone]:
    """Pulse a light ON/OFF/ON/OFF and isolate the core brightness-delta cluster."""
    on_frames: list[np.ndarray] = []
    off_frames: list[np.ndarray] = []

    for cycle in range(2):
        await call_service(entity_id, "turn_off")
        await asyncio.sleep(0.45)
        f_off = get_frame()
        if f_off is not None:
            off_frames.append(cv2.cvtColor(f_off, cv2.COLOR_BGR2GRAY).astype(np.float32))

        await call_service(entity_id, "turn_on")
        await asyncio.sleep(0.45)
        f_on = get_frame()
        if f_on is not None:
            on_frames.append(cv2.cvtColor(f_on, cv2.COLOR_BGR2GRAY).astype(np.float32))

    if not on_frames or not off_frames:
        return None

    mean_on = np.mean(on_frames, axis=0)
    mean_off = np.mean(off_frames, axis=0)
    diff = np.clip(mean_on - mean_off, 0, 255)

    max_val = float(np.max(diff))
    if max_val < 18.0:
        # No strong visual change detected (e.g. demo mode or out of camera FOV)
        return DeviceZone(
            entity_id=entity_id,
            name=name,
            x1=0.65,
            y1=0.20,
            x2=0.85,
            y2=0.55,
            source="auto-fallback",
        )

    # Keep top 25% of peak brightness delta to reject dim wall reflections
    thresh = (diff >= max_val * 0.75).astype(np.uint8) * 255
    kernel = np.ones((9, 9), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    h, w = diff.shape[:2]

    # Add 15% padding around detected core for comfortable pointing
    pad_x = max(0.02, (bw / w) * 0.15)
    pad_y = max(0.02, (bh / h) * 0.15)

    return DeviceZone(
        entity_id=entity_id,
        name=name,
        x1=max(0.0, round(x / w - pad_x, 4)),
        y1=max(0.0, round(y / h - pad_y, 4)),
        x2=min(1.0, round((x + bw) / w + pad_x, 4)),
        y2=min(1.0, round((y + bh) / h + pad_y, 4)),
        source="auto-calibrated",
    )


async def auto_calibrate_cover(
    get_frame: Callable[[], Optional[np.ndarray]],
    get_state: Callable[[str], Any],
    call_service: Callable[[str, str], Any],
    entity_id: str,
    name: str,
) -> Optional[DeviceZone]:
    """Jog a blind/cover briefly (~1.6s), measure pixel motion, stop, and jog back."""
    state = await get_state(entity_id)
    first_dir = "turn_on" if state == "closed" else "turn_off"
    return_dir = "turn_off" if first_dir == "turn_on" else "turn_on"

    baseline = get_frame()
    if baseline is None:
        return None
    prev_gray = cv2.GaussianBlur(cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
    motion_accum = np.zeros_like(prev_gray)

    # Jog briefly in first direction while accumulating frame-to-frame motion
    await call_service(entity_id, first_dir)
    for _ in range(16):
        await asyncio.sleep(0.1)
        f = get_frame()
        if f is None:
            continue
        gray = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
        motion_accum += cv2.absdiff(gray, prev_gray)
        prev_gray = gray
    await call_service(entity_id, "stop_cover")

    # Jog back to approximate starting position
    await asyncio.sleep(0.25)
    await call_service(entity_id, return_dir)
    await asyncio.sleep(1.6)
    await call_service(entity_id, "stop_cover")

    max_val = float(np.max(motion_accum))
    if max_val < 25.0:
        return DeviceZone(
            entity_id=entity_id,
            name=name,
            x1=0.25,
            y1=0.15,
            x2=0.55,
            y2=0.65,
            source="auto-fallback",
        )

    # Keep top 40% of motion energy so minor camera jitter is ignored
    thresh = (motion_accum >= max_val * 0.40).astype(np.uint8) * 255
    kernel = np.ones((15, 15), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    h, w = motion_accum.shape[:2]

    pad_x = max(0.02, (bw / w) * 0.10)
    pad_y = max(0.02, (bh / h) * 0.10)

    return DeviceZone(
        entity_id=entity_id,
        name=name,
        x1=max(0.0, round(x / w - pad_x, 4)),
        y1=max(0.0, round(y / h - pad_y, 4)),
        x2=min(1.0, round((x + bw) / w + pad_x, 4)),
        y2=min(1.0, round((y + bh) / h + pad_y, 4)),
        source="auto-motion",
    )

"""Hand-ray pointing, pinch-to-toggle, and Magic Auto-Calibration vision engine."""

import asyncio
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

from .features import extract_sequence_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
POSE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
CLF_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_clf.joblib"
HAND_POINT_CLF_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_pointing_clf.joblib"


def _ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


@dataclass
class DeviceZone:
    entity_id: str
    name: str
    # Polygon vertices in normalized coordinates [[x, y], ...]
    points: list[list[float]] = field(default_factory=list)
    source: str = "manual"

    @classmethod
    def from_rect(cls, entity_id: str, name: str, x1: float, y1: float, x2: float, y2: float, source: str = "manual") -> "DeviceZone":
        lx, rx = min(x1, x2), max(x1, x2)
        ty, by = min(y1, y2), max(y1, y2)
        return cls(
            entity_id=entity_id,
            name=name,
            points=[[lx, ty], [rx, ty], [rx, by], [lx, by]],
            source=source,
        )


def _point_in_polygon(x: float, y: float, pts: list[list[float]]) -> bool:
    inside = False
    n = len(pts)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _ray_segment_intersect(
    ox: float, oy: float, dx: float, dy: float,
    x1: float, y1: float, x2: float, y2: float,
) -> Optional[float]:
    """Return ray parameter t >= 0 where ray hits segment (x1,y1)-(x2,y2), or None."""
    sx, sy = x2 - x1, y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-7:
        return None
    qpx, qpy = x1 - ox, y1 - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return None


def ray_intersects_polygon(
    ox: float, oy: float, dx: float, dy: float, zone: DeviceZone, max_dist: float = 1.5
) -> Optional[tuple[float, float]]:
    """Return closest intersection point (x, y) of normalized ray with polygon, or None."""
    pts = zone.points
    if len(pts) < 3:
        return None
    if _point_in_polygon(ox, oy, pts):
        return (ox, oy)

    best_t: Optional[float] = None
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        t = _ray_segment_intersect(ox, oy, dx, dy, x1, y1, x2, y2)
        if t is not None and t <= max_dist:
            if best_t is None or t < best_t:
                best_t = t

    if best_t is None:
        return None
    return (ox + best_t * dx, oy + best_t * dy)


class SpatialVisionEngine:
    """Processes camera frames for pointing rays, wake-hold, pinch triggers, and auto-calibration."""

    def __init__(self) -> None:
        hand_model = _ensure_model(MODEL_PATH, MODEL_URL)
        pose_model = _ensure_model(POSE_MODEL_PATH, POSE_MODEL_URL)
        self._landmarker = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.60,
                min_hand_presence_confidence=0.60,
                min_tracking_confidence=0.55,
            )
        )
        # Lower-threshold detector used ONLY inside a Pose-verified wrist crop
        self._crop_landmarker = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
                min_tracking_confidence=0.35,
            )
        )
        self._pose = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(pose_model)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=3,
                min_pose_detection_confidence=0.55,
                min_pose_presence_confidence=0.55,
                min_tracking_confidence=0.50,
            )
        )
        self.zones: list[DeviceZone] = []
        self.wake_hold_sec: float = 0.30
        self.cooldown_sec: float = 2.00
        self.dropout_grace_sec: float = 0.30
        self.ema_alpha: float = 0.50

        # Rolling 15s buffer of 2D + 3D landmarks for scikit-learn dataset export
        self.landmark_buffer: deque[dict[str, Any]] = deque(maxlen=300)
        self._gesture_clf = joblib.load(CLF_PATH) if CLF_PATH.exists() else None
        self._hand_pointing_clf = joblib.load(HAND_POINT_CLF_PATH) if HAND_POINT_CLF_PATH.exists() else None

        self._hover_entity: Optional[str] = None
        self._hover_started_at: float = 0.0
        self._last_trigger_at: float = 0.0
        self._was_fist: bool = False
        self._smooth_origin: Optional[tuple[float, float]] = None
        self._smooth_tip: Optional[tuple[float, float]] = None
        self._last_seen_at: float = 0.0

        # Target-lock & whole-hand action state (pinch-free!)
        self._locked_entity: Optional[str] = None
        self._locked_name: str = ""
        self._lock_start_y: float = 0.0
        self._lock_start_x: float = 0.0
        self._lock_shoulder_y: float = 0.5
        self._lock_started_at: float = 0.0
        self._drag_started: bool = False
        self._drag_base_level: int = 50
        self._last_drag_emit_at: float = 0.0
        self._last_drag_level: Optional[int] = None

        self.status: dict[str, Any] = {
            "hand_detected": False,
            "hovered_entity": None,
            "locked_entity": None,
            "wake_progress": 0.0,
            "is_fist": False,
            "last_triggered": None,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        on_action: Optional[Callable[[str, str, Optional[int]], Any]] = None,
        get_level: Optional[Callable[[str], int]] = None,
    ) -> np.ndarray:
        """Annotate frame with hand ray, zones, and update gesture state machine."""
        h, w = frame.shape[:2]
        # Downscale full-frame inference to max 1280px wide for crispness without 4K overload.
        infer_scale = min(1.0, 1280.0 / max(w, 1))
        if infer_scale < 1.0:
            small = cv2.resize(frame, (int(w * infer_scale), int(h * infer_scale)))
        else:
            small = frame
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
        results = self._landmarker.detect(mp_image)
        now = time.monotonic()

        hit_entity: Optional[str] = None
        hit_point: Optional[tuple[float, float]] = None
        is_fist = False
        is_pointing_pose = True
        pointing_prob: Optional[float] = None
        ray_origin: Optional[tuple[float, float]] = None
        ray_tip: Optional[tuple[float, float]] = None
        active_shoulder_y: float = 0.5

        def _hand_pointing_prob(hlm: Any) -> float:
            if self._hand_pointing_clf is None:
                return 1.0
            wx, wy = hlm[0].x, hlm[0].y
            dists = np.array([((pt.x - wx) ** 2 + (pt.y - wy) ** 2) ** 0.5 for pt in hlm], dtype=np.float32)
            max_d = float(np.max(dists)) or 1e-5
            feats = (dists / max_d).reshape(1, -1)
            return float(self._hand_pointing_clf.predict_proba(feats)[0][1])

        def _detect_fist(hlm: Any) -> bool:
            # Closed fist: index, middle, ring, pinky tips are closer to wrist (0) than their MCP knuckles
            wrist = hlm[0]
            curled = 0
            for tip_i, mcp_i in ((8, 5), (12, 9), (16, 13), (20, 17)):
                d_tip = (hlm[tip_i].x - wrist.x) ** 2 + (hlm[tip_i].y - wrist.y) ** 2
                d_mcp = (hlm[mcp_i].x - wrist.x) ** 2 + (hlm[mcp_i].y - wrist.y) ** 2
                if d_tip < d_mcp * 1.15:
                    curled += 1
            return curled >= 3

        if results.hand_landmarks:
            lm = results.hand_landmarks[0]
            ray_origin = (lm[5].x, lm[5].y)
            ray_tip = (lm[8].x, lm[8].y)
            is_fist = _detect_fist(lm)
            pointing_prob = _hand_pointing_prob(lm)
            is_pointing_pose = pointing_prob >= 0.50
        else:
            # Across-the-room fallback: PoseLandmarker finds raised arm, then crops hand for finger ray & fist
            pose_res = self._pose.detect(mp_image)
            if pose_res.pose_landmarks:
                # Support multiple people in the room: draw all skeletons and pick the most raised arm
                best_choice = None  # (wrist.y, plm, pwlm, shoulder, elbow, wrist)
                for p_idx, plm in enumerate(pose_res.pose_landmarks):
                    # Side-profile safe torso check: at least ONE shoulder + ONE hip clearly visible,
                    # plus realistic torso span (>10% frame height) to reject armchair ghosts.
                    sh_vis = max(plm[11].visibility, plm[12].visibility)
                    hip_vis = max(plm[23].visibility, plm[24].visibility)
                    sh_y = plm[11].y if plm[11].visibility >= plm[12].visibility else plm[12].y
                    hip_y = plm[23].y if plm[23].visibility >= plm[24].visibility else plm[24].y
                    torso_ok = sh_vis > 0.55 and hip_vis > 0.45 and (hip_y - sh_y) > 0.08
                    if not torso_ok:
                        continue
                    pwlm = pose_res.pose_world_landmarks[p_idx] if pose_res.pose_world_landmarks and p_idx < len(pose_res.pose_world_landmarks) else None
                    for s_i, e_i, w_i in ((11, 13, 15), (12, 14, 16)):
                        s_pt, e_pt, w_pt = plm[s_i], plm[e_i], plm[w_i]
                        in_frame = (0.0 <= w_pt.x <= 1.0 and 0.0 <= w_pt.y <= 1.0 and 0.0 <= e_pt.x <= 1.0 and 0.0 <= e_pt.y <= 1.0)
                        if not in_frame:
                            continue
                        if s_pt.visibility > 0.30 and e_pt.visibility > 0.30:
                            cv2.line(frame, (int(s_pt.x * w), int(s_pt.y * h)), (int(e_pt.x * w), int(e_pt.y * h)), (180, 180, 200), 2)
                        if e_pt.visibility > 0.30 and w_pt.visibility > 0.30:
                            cv2.line(frame, (int(e_pt.x * w), int(e_pt.y * h)), (int(w_pt.x * w), int(w_pt.y * h)), (180, 180, 200), 2)
                        for pt in (s_pt, e_pt, w_pt):
                            if pt.visibility > 0.30:
                                cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 4, (255, 210, 80), -1)

                        arm_raised = w_pt.y <= s_pt.y + 0.12
                        if w_pt.visibility > 0.25 and e_pt.visibility > 0.25 and arm_raised:
                            if best_choice is None or w_pt.y < best_choice[0]:
                                best_choice = (w_pt.y, plm, pwlm, s_pt, e_pt, w_pt)

                if best_choice is not None:
                    _, plm, pwlm, shoulder, elbow, wrist = best_choice
                    arm_indices = (11, 12, 13, 14, 15, 16, 19, 20)
                    self.landmark_buffer.append({
                        "t": time.time(),
                        "pose_2d": {str(i): [round(plm[i].x, 4), round(plm[i].y, 4), round(plm[i].visibility, 3)] for i in arm_indices},
                        "pose_3d": (
                            {str(i): [round(pwlm[i].x, 4), round(pwlm[i].y, 4), round(pwlm[i].z, 4)] for i in arm_indices}
                            if pwlm else None
                        ),
                    })
                    active_shoulder_y = shoulder.y
                    ray_origin = (elbow.x, elbow.y)
                    ray_tip = (wrist.x, wrist.y)

                    arm_dx = wrist.x - elbow.x
                    arm_dy = wrist.y - elbow.y
                    arm_len = (arm_dx * arm_dx + arm_dy * arm_dy) ** 0.5
                    fwd_x = wrist.x + arm_dx * 0.45
                    fwd_y = wrist.y + arm_dy * 0.45
                    cx, cy = int(fwd_x * w), int(fwd_y * h)
                    half = max(56, int(min(h, w) * 0.09))
                    x1, y1 = max(0, cx - half), max(0, cy - half)
                    x2, y2 = min(w, cx + half), min(h, cy + half)
                    if x2 - x1 > 20 and y2 - y1 > 20:
                        crop = cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (256, 256)), cv2.COLOR_BGR2RGB)
                        crop_res = self._crop_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                        if crop_res.hand_landmarks:
                            hlm = crop_res.hand_landmarks[0]
                            cw, ch = (x2 - x1), (y2 - y1)
                            cand_origin = ((x1 + hlm[5].x * cw) / w, (y1 + hlm[5].y * ch) / h)
                            cand_tip = ((x1 + hlm[8].x * cw) / w, (y1 + hlm[8].y * ch) / h)
                            h_dx = cand_tip[0] - cand_origin[0]
                            h_dy = cand_tip[1] - cand_origin[1]
                            h_len = (h_dx * h_dx + h_dy * h_dy) ** 0.5
                            # Reject crop hallucinations (e.g. hair/head) that point backwards against the forearm!
                            cos_sim = ((arm_dx * h_dx + arm_dy * h_dy) / (arm_len * h_len)) if (arm_len > 1e-5 and h_len > 1e-5) else 1.0
                            if cos_sim > 0.15:
                                ray_origin = cand_origin
                                ray_tip = cand_tip
                                is_fist = _detect_fist(hlm)
                                pointing_prob = _hand_pointing_prob(hlm)
                                is_pointing_pose = pointing_prob >= 0.50

        if ray_origin and ray_tip:
            # Smooth ray endpoints with EMA to eliminate jitter at distance
            if self._smooth_origin is None or (now - self._last_seen_at) > self.dropout_grace_sec:
                self._smooth_origin = ray_origin
                self._smooth_tip = ray_tip
            else:
                a = self.ema_alpha
                self._smooth_origin = (
                    a * ray_origin[0] + (1 - a) * self._smooth_origin[0],
                    a * ray_origin[1] + (1 - a) * self._smooth_origin[1],
                )
                self._smooth_tip = (
                    a * ray_tip[0] + (1 - a) * self._smooth_tip[0],
                    a * ray_tip[1] + (1 - a) * self._smooth_tip[1],
                )
            self._last_seen_at = now
        elif (now - self._last_seen_at) <= self.dropout_grace_sec and self._smooth_origin and self._smooth_tip:
            # Hold last ray briefly across 1-4 frame MediaPipe dropouts
            ray_origin = self._smooth_origin
            ray_tip = self._smooth_tip

        if ray_origin and ray_tip:
            s_origin = self._smooth_origin or ray_origin
            s_tip = self._smooth_tip or ray_tip
            dx = s_tip[0] - s_origin[0]
            dy = s_tip[1] - s_origin[1]
            norm = (dx * dx + dy * dy) ** 0.5
            ux, uy = (dx / norm, dy / norm) if norm > 1e-5 else (0.0, -1.0)

            best_dist = 999.0
            for z in self.zones:
                pt = ray_intersects_polygon(s_tip[0], s_tip[1], ux, uy, z)
                if pt is not None:
                    d = ((pt[0] - s_tip[0]) ** 2 + (pt[1] - s_tip[1]) ** 2) ** 0.5
                    if d < best_dist:
                        best_dist = d
                        hit_entity = z.entity_id
                        hit_point = pt

            p0 = (int(s_origin[0] * w), int(s_origin[1] * h))
            p1 = (
                int((hit_point[0] if hit_point else s_tip[0] + ux * 0.6) * w),
                int((hit_point[1] if hit_point else s_tip[1] + uy * 0.6) * h),
            )
            ray_color = (80, 230, 140) if hit_entity else (255, 180, 60)
            cv2.line(frame, p0, p1, ray_color, 3, cv2.LINE_AA)
            cv2.circle(frame, (int(s_tip[0] * w), int(s_tip[1] * h)), 7, (255, 255, 255), -1)
            if hit_point:
                cv2.circle(frame, p1, 10, (80, 230, 140), 2)

            if pointing_prob is not None:
                p_color = (80, 230, 140) if is_pointing_pose else (90, 130, 255)
                cv2.putText(
                    frame,
                    f"Point: {round(pointing_prob * 100)}%",
                    (24, 82),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    p_color,
                    2,
                    cv2.LINE_AA,
                )

            cur_x, cur_y = s_tip[0], s_tip[1]

            # 1) If not locked yet, aim at a zone for `wake_hold_sec` (0.30s) to lock on
            if self._locked_entity is None:
                if not is_pointing_pose:
                    hit_entity = None
                if hit_entity != self._hover_entity:
                    self._hover_entity = hit_entity
                    self._hover_started_at = now
                held_sec = (now - self._hover_started_at) if hit_entity else 0.0
                wake_progress = min(1.0, held_sec / self.wake_hold_sec) if hit_entity else 0.0

                if hit_entity and wake_progress >= 1.0 and (now - self._last_trigger_at) >= self.cooldown_sec:
                    self._locked_entity = hit_entity
                    matched = next((z.name for z in self.zones if z.entity_id == hit_entity), hit_entity)
                    self._locked_name = matched
                    self._lock_start_x = cur_x
                    self._lock_start_y = cur_y
                    self._lock_shoulder_y = active_shoulder_y
                    self._lock_started_at = now
                    self._drag_started = False
                    self._last_drag_emit_at = 0.0
                    self._last_drag_level = None
                    self._drag_base_level = get_level(hit_entity) if get_level else 50
            else:
                # 2) Locked onto target: whole-hand UP/DOWN, quick flick, Fist, or Dwell!
                wake_progress = 1.0
                lock_elapsed = now - self._lock_started_at
                dy = self._lock_start_y - cur_y  # hand UP = positive
                dx_abs = abs(cur_x - self._lock_start_x)

                # Draw ARMED badge on frame
                cv2.putText(
                    frame,
                    f"ARMED: {self._locked_name}",
                    (24, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (80, 230, 140),
                    2,
                    cv2.LINE_AA,
                )

                # Optional ML classifier prediction on recent 3D body-normalized frames
                ml_action: Optional[str] = None
                if self._gesture_clf is not None and lock_elapsed >= 0.25 and len(self.landmark_buffer) >= 12:
                    recent_3d = [f["pose_3d"] for f in list(self.landmark_buffer)[-12:] if f.get("pose_3d")]
                    if len(recent_3d) >= 6:
                        feats = extract_sequence_features(recent_3d).reshape(1, -1)
                        probs = self._gesture_clf.predict_proba(feats)[0]
                        best_i = int(np.argmax(probs))
                        best_lbl = str(self._gesture_clf.classes_[best_i])
                        if probs[best_i] >= 0.72 and best_lbl in {"swipe_up", "swipe_down"}:
                            ml_action = "turn_on" if best_lbl == "swipe_up" else "turn_off"

                # 0.18s settle buffer after arming so residual arm-raise motion doesn't misfire
                if lock_elapsed < 0.18:
                    self._lock_start_y = cur_y
                    self._lock_start_x = cur_x
                    self._lock_shoulder_y = active_shoulder_y
                elif ml_action is not None:
                    entity = self._locked_entity
                    self._locked_entity = None
                    self._hover_entity = None
                    self._last_trigger_at = now
                    self.status["last_triggered"] = {"entity_id": entity, "action": ml_action, "at": time.time()}
                    if on_action:
                        on_action(entity, ml_action, None)
                # Sideways pull cancels lock cleanly
                elif dx_abs > 0.22:
                    self._locked_entity = None
                    self._hover_entity = None
                # Swipe UP -> turn_on (0.055 works cleanly at 5m in 0.5x wide-angle)
                elif dy >= 0.055:
                    entity = self._locked_entity
                    self._locked_entity = None
                    self._hover_entity = None
                    self._last_trigger_at = now
                    self.status["last_triggered"] = {"entity_id": entity, "action": "turn_on", "at": time.time()}
                    if on_action:
                        on_action(entity, "turn_on", None)
                # Swipe DOWN -> turn_off ONLY if it's a deliberate gesture (not slowly dropping arm below shoulder)
                elif dy <= -0.055 and (cur_y <= self._lock_shoulder_y + 0.06 or lock_elapsed < 0.70):
                    entity = self._locked_entity
                    self._locked_entity = None
                    self._hover_entity = None
                    self._last_trigger_at = now
                    self.status["last_triggered"] = {"entity_id": entity, "action": "turn_off", "at": time.time()}
                    if on_action:
                        on_action(entity, "turn_off", None)
                # Slowly dropping arm below shoulder -> disarm cleanly without firing turn_off
                elif cur_y > self._lock_shoulder_y + 0.07:
                    self._locked_entity = None
                    self._hover_entity = None
                # Fist gesture -> toggle ONLY for non-cover devices (lights/fans); covers use Up/Down
                elif not self._locked_entity.startswith("cover.") and is_fist and not self._was_fist and lock_elapsed > 0.20:
                    entity = self._locked_entity
                    self._locked_entity = None
                    self._hover_entity = None
                    self._last_trigger_at = now
                    self.status["last_triggered"] = {"entity_id": entity, "action": "toggle", "at": time.time()}
                    if on_action:
                        on_action(entity, "toggle", None)

            self._was_fist = is_fist
            self.status.update({
                "hand_detected": True,
                "hovered_entity": self._locked_entity or hit_entity,
                "locked_entity": self._locked_entity,
                "wake_progress": 1.0 if self._locked_entity else round(wake_progress, 2),
                "is_fist": is_fist,
            })
        else:
            self._hover_entity = None
            self._locked_entity = None
            self._was_fist = False
            self.status.update({
                "hand_detected": False,
                "hovered_entity": None,
                "locked_entity": None,
                "wake_progress": 0.0,
                "is_fist": False,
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

    for _ in range(2):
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
        return DeviceZone.from_rect(entity_id, name, 0.65, 0.20, 0.85, 0.55, source="auto-fallback")

    thresh = (diff >= max_val * 0.75).astype(np.uint8) * 255
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    h, w = diff.shape[:2]

    pad_x = max(0.02, (bw / w) * 0.15)
    pad_y = max(0.02, (bh / h) * 0.15)

    return DeviceZone.from_rect(
        entity_id,
        name,
        max(0.0, round(x / w - pad_x, 4)),
        max(0.0, round(y / h - pad_y, 4)),
        min(1.0, round((x + bw) / w + pad_x, 4)),
        min(1.0, round((y + bh) / h + pad_y, 4)),
        source="auto-calibrated",
    )


async def auto_calibrate_cover(
    get_frame: Callable[[], Optional[np.ndarray]],
    get_state_info: Callable[[str], Any],
    set_cover_position: Callable[[str, int], Any],
    call_service: Callable[[str, str], Any],
    entity_id: str,
    name: str,
) -> Optional[DeviceZone]:
    """Jog a blind/cover briefly (~1.6s), merge all panel motion contours, and return to exact start."""
    info = await get_state_info(entity_id)
    start_state = info.get("state", "open")
    start_pos = info.get("position")

    first_dir = "turn_on" if start_state == "closed" else "turn_off"
    return_dir = "turn_off" if first_dir == "turn_on" else "turn_on"

    baseline = get_frame()
    if baseline is None:
        return None
    prev_gray = cv2.GaussianBlur(cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
    motion_accum = np.zeros_like(prev_gray)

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

    # Return to exact starting position (limit switch if fully open/closed, or exact position if partial)
    await asyncio.sleep(0.25)
    if start_pos is not None and 5 < int(start_pos) < 95:
        await set_cover_position(entity_id, int(start_pos))
    else:
        await call_service(entity_id, return_dir)

    max_val = float(np.max(motion_accum))
    if max_val < 25.0:
        return DeviceZone.from_rect(entity_id, name, 0.20, 0.15, 0.65, 0.65, source="auto-fallback")

    # Keep top 35% of motion energy and bridge gaps across window mullions
    thresh = (motion_accum >= max_val * 0.35).astype(np.uint8) * 255
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = motion_accum.shape[:2]
    min_area = h * w * 0.002
    sig_pts = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not sig_pts:
        sig_pts = contours
    if not sig_pts:
        return None

    all_pts = np.vstack(sig_pts)
    x, y, bw, bh = cv2.boundingRect(all_pts)

    pad_x = max(0.02, (bw / w) * 0.05)
    pad_y = max(0.02, (bh / h) * 0.10)
    lx = max(0.0, round(x / w - pad_x, 4))
    rx = min(1.0, round((x + bw) / w + pad_x, 4))
    ty = max(0.0, round(y / h - pad_y, 4))
    by = min(1.0, round((y + bh) / h + pad_y, 4))

    return DeviceZone.from_rect(entity_id, name, lx, ty, rx, by, source="auto-motion (drag corners to fit window)")

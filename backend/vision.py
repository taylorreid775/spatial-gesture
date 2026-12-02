"""3D Spatial Vision Engine: RTMPose + Depth Anything V2 3D Wall Raycast + MediaPipe Hand Crop."""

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
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from rtmlib import Body

from backend.features import extract_clip_poses, extract_sequence_features
from backend.gestures import detect_fist, detect_swirl, is_upward_forearm
from backend.segmenter import get_segmenter

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEPTH_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "depth_anything_v2_small_quant.onnx"
DEPTH_MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"
CLF_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_clf.joblib"
HAND_POINT_CLF_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_pointing_clf.joblib"


def _ensure_model(path: Path, url: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


@dataclass
class DeviceZone:
    entity_id: str
    name: str
    points: list[list[float]] = field(default_factory=list)
    source: str = "manual"

    @classmethod
    def from_rect(
        cls, entity_id: str, name: str, x1: float, y1: float, x2: float, y2: float, source: str = "manual"
    ) -> "DeviceZone":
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
    ox: float, oy: float, dx: float, dy: float, x1: float, y1: float, x2: float, y2: float
) -> Optional[float]:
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
    ox: float, oy: float, dx: float, dy: float, zone: DeviceZone, max_dist: float = 1.8
) -> Optional[tuple[float, float]]:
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
    """3D Spatial Vision Engine: RTMPose + Depth Anything V2 3D Wall Raycast + Zenodo Pointing Gate."""

    def __init__(self) -> None:
        hand_model = _ensure_model(MODEL_PATH, MODEL_URL)
        depth_model = _ensure_model(DEPTH_MODEL_PATH, DEPTH_MODEL_URL)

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
        self._pose_body = Body(
            det="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
            det_input_size=(416, 416),
            pose="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
            pose_input_size=(192, 256),
            backend="onnxruntime",
            device="cpu",
        )
        self._depth_sess = ort.InferenceSession(str(depth_model), providers=["CPUExecutionProvider"])
        self._depth_input_name = self._depth_sess.get_inputs()[0].name
        self.room_z_map: Optional[np.ndarray] = None  # (518, 518) relative 3D depth map of static room

        self.zones: list[DeviceZone] = []
        self.wake_hold_sec: float = 0.20
        self.cooldown_sec: float = 1.50
        self.cover_cooldown_sec: float = 4.50
        self.fan_cooldown_sec: float = 2.00
        self.fan_lock_timeout_sec: float = 6.0
        self.overhead_aim_deg: float = 28.0
        self._tip_hist: deque[tuple[float, float, float, float]] = deque(maxlen=48)
        self._fist_frames: int = 0
        self.dropout_grace_sec: float = 0.35
        self.ema_alpha: float = 0.45

        self.landmark_buffer: deque[dict[str, Any]] = deque(maxlen=300)
        self._gesture_clf = joblib.load(CLF_PATH) if CLF_PATH.exists() else None
        self._hand_pointing_clf = joblib.load(HAND_POINT_CLF_PATH) if HAND_POINT_CLF_PATH.exists() else None

        self._hover_entity: Optional[str] = None
        self._hover_started_at: float = 0.0
        self._last_trigger_at: float = 0.0
        self._last_trigger_entity: str = ""
        self._require_arm_reset: bool = False
        self._rest_frames: int = 0
        self._was_fist: bool = False
        self._smooth_origin: Optional[tuple[float, float]] = None
        self._smooth_tip: Optional[tuple[float, float]] = None
        self._smooth_wall_hit: Optional[tuple[float, float]] = None
        self._last_seen_at: float = 0.0

        self._locked_entity: Optional[str] = None
        self._locked_name: str = ""
        self._locked_arm_side: int = 1  # 0=Left, 1=Right
        self._locked_shoulder_xy: tuple[float, float] = (0.5, 0.5)
        self._lock_start_wrist_y: float = 0.0
        self._lock_start_wrist_x: float = 0.0
        self._lock_shoulder_y: float = 0.5
        self._lock_started_at: float = 0.0
        self._lock_base_level: int = 50

        self.status: dict[str, Any] = {
            "hand_detected": False,
            "hovered_entity": None,
            "locked_entity": None,
            "wake_progress": 0.0,
            "is_fist": False,
            "depth_ready": False,
            "ml_gesture": None,
            "ml_confidence": None,
            "last_triggered": None,
        }

    def reload_gesture_model(self) -> bool:
        """Hot-reload trained temporal skeleton gesture classifier from disk."""
        if CLF_PATH.exists():
            self._gesture_clf = joblib.load(CLF_PATH)
            return True
        self._gesture_clf = None
        return False

    def update_room_depth(self, frame: np.ndarray) -> None:
        """Compute static 3D room depth map once from a background camera frame."""
        inp = cv2.cvtColor(cv2.resize(frame, (518, 518)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = ((inp - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        disp = self._depth_sess.run(None, {self._depth_input_name: inp})[0][0]
        # Smooth slightly to remove pixel noise on glass windows
        disp = cv2.GaussianBlur(disp, (9, 9), 0)
        self.room_z_map = 1.0 / np.maximum(disp, 0.18)
        self.status["depth_ready"] = True

    def _raycast_3d_wall(
        self,
        sh_uv: tuple[float, float],
        wr_uv: tuple[float, float],
        hip_uv: tuple[float, float],
        ank_uv: tuple[float, float],
        aspect: float,
    ) -> Optional[tuple[float, float]]:
        """Unproject shoulder->wrist using 3D foreshortening and march until hitting room_z_map."""
        if self.room_z_map is None:
            return None
        fx = 0.60
        fy = fx * aspect

        au = int(np.clip(ank_uv[0], 0.0, 0.999) * 517)
        av = int(np.clip(ank_uv[1], 0.0, 0.999) * 517)
        z_p = float(self.room_z_map[av, au])

        def unproj(uv: tuple[float, float], z: float) -> np.ndarray:
            return np.array([(uv[0] - 0.5) / fx * z, (uv[1] - 0.5) / fy * z, z], dtype=np.float32)

        p_sh = unproj(sh_uv, z_p)
        p_hip = unproj(hip_uv, z_p)
        torso_3d = max(0.10, float(np.linalg.norm(p_hip - p_sh)))
        arm_3d = torso_3d * 1.15

        p_wr_flat = unproj(wr_uv, z_p)
        d_xy = float(np.linalg.norm(p_wr_flat[:2] - p_sh[:2]))
        dz = float(np.sqrt(max(0.0, arm_3d * arm_3d - d_xy * d_xy)))
        p_wr = unproj(wr_uv, z_p + dz)

        ray_d = p_wr - p_sh
        norm = float(np.linalg.norm(ray_d))
        if norm < 1e-6:
            return None
        ray_d = ray_d / norm

        for step in np.linspace(0.06, 3.2, 90):
            pt = p_wr + float(step) * ray_d
            if pt[2] <= 0.05:
                continue
            u = float(0.5 + fx * pt[0] / pt[2])
            v = float(0.5 + fy * pt[1] / pt[2])
            if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
                break
            z_wall = float(self.room_z_map[int(v * 517), int(u * 517)])
            # Pass behind foreground hanging occluders (e.g. mid-room ceiling fan closer than user's wrist)
            if z_wall < p_wr[2] * 0.80:
                continue
            if pt[2] >= z_wall:
                return (u, v)
        return None

    def _is_hanging_foreground(self, zone: DeviceZone) -> bool:
        """Detect mid-room hanging fixtures (ceiling fans, pendants) suspended in front of background walls."""
        if self.room_z_map is None or not zone.points:
            return False
        pts = np.array(zone.points, dtype=np.float32)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        cu, cv = int(np.clip(cx, 0.0, 0.999) * 517), int(np.clip(cy, 0.0, 0.999) * 517)
        z_in = float(self.room_z_map[cv, cu])

        x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
        pad = 0.04
        ring_zs: list[float] = []
        for rx, ry in ((x1 - pad, cy), (x2 + pad, cy), (cx, min(0.95, y2 + pad))):
            if 0.0 <= rx < 1.0 and 0.0 <= ry < 1.0:
                ring_zs.append(float(self.room_z_map[int(ry * 517), int(rx * 517)]))
        if not ring_zs:
            return False
        return z_in < float(np.median(ring_zs)) * 0.72

    def _is_overhead(self, zone: DeviceZone) -> bool:
        """Ceiling fans are overhead by definition; other zones count if depth shows them hanging mid-room."""
        return zone.entity_id.startswith("fan.") or self._is_hanging_foreground(zone)

    def _aim_overhead(
        self,
        tip: tuple[float, float],
        ux: float,
        uy: float,
        zones: list[DeviceZone],
    ) -> Optional[tuple[str, tuple[float, float]]]:
        """Pick the overhead zone best aligned with the pointing direction (within overhead_aim_deg).

        Prefers fan.* entities when a fan and its companion light overlap within a few degrees.
        """
        best: Optional[tuple[float, DeviceZone, tuple[float, float]]] = None
        for z in zones:
            pts = np.array(z.points, dtype=np.float32)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            hit = ray_intersects_polygon(tip[0], tip[1], ux, uy, z)
            if _point_in_polygon(tip[0], tip[1], z.points) or hit is not None:
                err = 0.0
                pt = hit or (cx, cy)
            else:
                vx, vy = cx - tip[0], cy - tip[1]
                vn = (vx * vx + vy * vy) ** 0.5
                if vn < 1e-5:
                    continue
                err = float(np.degrees(np.arccos(np.clip((vx * ux + vy * uy) / vn, -1.0, 1.0))))
                pt = (cx, cy)
            if err > self.overhead_aim_deg:
                continue
            if best is None:
                best = (err, z, pt)
                continue
            is_fan, best_is_fan = z.entity_id.startswith("fan."), best[1].entity_id.startswith("fan.")
            if (is_fan and not best_is_fan and err <= best[0] + 6.0) or (
                is_fan == best_is_fan and err < best[0]
            ) or (not is_fan and best_is_fan and err < best[0] - 6.0):
                best = (err, z, pt)
        return (best[1].entity_id, best[2]) if best else None

    def process_frame(
        self,
        frame: np.ndarray,
        on_action: Optional[Callable[[str, str, Optional[int]], Any]] = None,
        get_level: Optional[Callable[[str], int]] = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        if self.room_z_map is None:
            self.update_room_depth(frame)

        infer_scale = min(1.0, 640.0 / max(w, 1))
        small = cv2.resize(frame, (int(w * infer_scale), int(h * infer_scale))) if infer_scale < 1.0 else frame
        sh_h, sh_w = small.shape[:2]

        kpts_all, scores_all = self._pose_body(small)
        now = time.monotonic()

        # Auto-refresh room depth map once if the room is completely empty and hasn't refreshed yet
        hit_entity: Optional[str] = None
        hit_point: Optional[tuple[float, float]] = None
        wall_hit_3d: Optional[tuple[float, float]] = None
        is_fist = False
        # Require positive hand-pointing confirmation before arming (prevents occluded back-turned arms & tablet holders!)
        is_pointing_pose = False
        pointing_prob: Optional[float] = None
        ray_origin: Optional[tuple[float, float]] = None
        ray_tip: Optional[tuple[float, float]] = None
        wrist_xy: Optional[tuple[float, float]] = None
        active_shoulder_y: float = 0.5
        chosen_arm_side: int = 1

        upward_mode = False
        arm_straight_sel = True

        def _hand_pointing_prob(hlm: Any) -> float:
            if self._hand_pointing_clf is None:
                return 1.0
            wx, wy = hlm[0].x, hlm[0].y
            dists = np.array([((pt.x - wx) ** 2 + (pt.y - wy) ** 2) ** 0.5 for pt in hlm], dtype=np.float32)
            max_d = float(np.max(dists)) or 1e-5
            return float(self._hand_pointing_clf.predict_proba((dists / max_d).reshape(1, -1))[0][1])

        # COCO 17: 5=L_sh, 6=R_sh, 7=L_el, 8=R_el, 9=L_wr, 10=R_wr, 11=L_hip, 12=R_hip, 15=L_ank, 16=R_ank
        best_choice = None
        for p_idx in range(len(kpts_all)):
            kp = kpts_all[p_idx] / np.array([sh_w, sh_h], dtype=np.float32)
            sc = scores_all[p_idx]
            # Reject low-confidence phantom furniture/rug boxes (real people score ~0.60-0.85; phantoms score ~0.20)
            if float(np.mean(sc[:13])) < 0.42:
                continue

            for side_idx, (s_i, e_i, w_i, h_i, a_i) in enumerate(((5, 7, 9, 11, 15), (6, 8, 10, 12, 16))):
                if sc[s_i] > 0.25 and sc[e_i] > 0.25:
                    cv2.line(frame, (int(kp[s_i][0] * w), int(kp[s_i][1] * h)), (int(kp[e_i][0] * w), int(kp[e_i][1] * h)), (180, 180, 200), 2)
                if sc[e_i] > 0.25 and sc[w_i] > 0.25:
                    cv2.line(frame, (int(kp[e_i][0] * w), int(kp[e_i][1] * h)), (int(kp[w_i][0] * w), int(kp[w_i][1] * h)), (180, 180, 200), 2)
                for j in (s_i, e_i, w_i):
                    if sc[j] > 0.25:
                        cv2.circle(frame, (int(kp[j][0] * w), int(kp[j][1] * h)), 4, (255, 210, 80), -1)

                if sc[w_i] < 0.40 or sc[e_i] < 0.40 or sc[s_i] < 0.40:
                    continue

                s_pt, e_pt, w_pt, hip_pt = kp[s_i], kp[e_i], kp[w_i], kp[h_i]
                ank_pt = kp[a_i] if sc[a_i] > 0.30 else hip_pt
                torso_h = max(0.08, float(hip_pt[1] - s_pt[1])) if sc[h_i] > 0.30 else 0.18

                if self._locked_entity is not None:
                    if side_idx != self._locked_arm_side:
                        continue
                    # Stay locked onto the SAME person (by shoulder proximity) so another person in a chair never steals tracking!
                    sh_dist = float(((s_pt[0] - self._locked_shoulder_xy[0]) ** 2 + (s_pt[1] - self._locked_shoulder_xy[1]) ** 2) ** 0.5)
                    if sh_dist < 0.18:
                        locked_up = is_upward_forearm(s_pt, e_pt, w_pt, torso_h)
                        best_choice = (sh_dist - 100.0, side_idx, kp, sc, s_pt, e_pt, w_pt, hip_pt, ank_pt, locked_up, not locked_up)
                    continue

                v1 = s_pt - e_pt
                v2 = w_pt - e_pt
                n1 = float((v1[0] ** 2 + v1[1] ** 2) ** 0.5)
                n2 = float((v2[0] ** 2 + v2[1] ** 2) ** 0.5)
                cos_elbow = float((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)) if (n1 > 1e-5 and n2 > 1e-5) else -1.0
                arm_straight = cos_elbow <= -0.45  # >= ~117 deg (rejects bent elbows holding phone/tablet in lap)

                wrist_above_hip = float(w_pt[1]) < float(s_pt[1]) + torso_h * 0.55
                reach = float(((w_pt[0] - s_pt[0]) ** 2 + (w_pt[1] - s_pt[1]) ** 2) ** 0.5)
                straight_point = arm_straight and wrist_above_hip and (reach > torso_h * 0.50 or float(w_pt[1]) < float(s_pt[1]) - 0.02)
                # Bent-elbow "finger to the ceiling" pose for overhead fans / pendants
                nose_pt = kp[0] if sc[0] > 0.40 else None
                upward_bent = (not straight_point) and is_upward_forearm(s_pt, e_pt, w_pt, torso_h, nose_pt)
                if straight_point or upward_bent:
                    # Rank relative to each person's OWN shoulder & torso (not raw image Y, which favors people sitting further back!)
                    rel_y = float(w_pt[1] - s_pt[1]) / torso_h
                    rel_reach = reach / torso_h
                    rank = rel_y - rel_reach * 0.6
                    if best_choice is None or rank < best_choice[0]:
                        best_choice = (rank, side_idx, kp, sc, s_pt, e_pt, w_pt, hip_pt, ank_pt, upward_bent, straight_point)

        if best_choice is None:
            self._rest_frames += 1
            if self._rest_frames >= 3:
                self._require_arm_reset = False
        else:
            self._rest_frames = 0

        if best_choice is not None:
            _, chosen_arm_side, kp, sc, s_pt, e_pt, w_pt, hip_pt, ank_pt, upward_mode, arm_straight_sel = best_choice
            coco_to_mp = {5: "11", 6: "12", 7: "13", 8: "14", 9: "15", 10: "16"}
            self.landmark_buffer.append({
                "t": time.time(),
                "pose_2d": {mp_k: [round(float(kp[c_k][0]), 4), round(float(kp[c_k][1]), 4), round(float(sc[c_k]), 3)] for c_k, mp_k in coco_to_mp.items()},
                "pose_3d": None,
            })

            active_shoulder_y = float(s_pt[1])
            active_shoulder_xy = (float(s_pt[0]), float(s_pt[1]))
            wrist_xy = (float(w_pt[0]), float(w_pt[1]))
            ray_origin = (float(e_pt[0]), float(e_pt[1]))
            ray_tip = wrist_xy

            # 1) 3D Wall Raycast using Depth Anything V2 room map + arm foreshortening!
            #    (skipped for bent-elbow upward pose: shoulder->wrist isn't the pointing direction there)
            if arm_straight_sel:
                wall_hit_3d = self._raycast_3d_wall(
                    (float(s_pt[0]), float(s_pt[1])),
                    wrist_xy,
                    (float(hip_pt[0]), float(hip_pt[1])),
                    (float(ank_pt[0]), float(ank_pt[1])),
                    w / max(h, 1),
                )

            # 2) Zoomed hand crop for Zenodo Point% gate & fist check
            arm_dx = ray_tip[0] - ray_origin[0]
            arm_dy = ray_tip[1] - ray_origin[1]
            arm_len = (arm_dx * arm_dx + arm_dy * arm_dy) ** 0.5
            fwd_x = ray_tip[0] + arm_dx * 0.35
            fwd_y = ray_tip[1] + arm_dy * 0.35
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
                    cos_sim = ((arm_dx * h_dx + arm_dy * h_dy) / (arm_len * h_len)) if (arm_len > 1e-5 and h_len > 1e-5) else 1.0

                    # Fist check uses wrist->middle-knuckle (palm) direction, which stays aligned with the
                    # forearm even when the index finger curls back (index-finger alignment would reject fists).
                    lm_wrist = ((x1 + hlm[0].x * cw) / w, (y1 + hlm[0].y * ch) / h)
                    lm_palm = ((x1 + hlm[9].x * cw) / w, (y1 + hlm[9].y * ch) / h)
                    p_dx, p_dy = lm_palm[0] - lm_wrist[0], lm_palm[1] - lm_wrist[1]
                    p_len = (p_dx * p_dx + p_dy * p_dy) ** 0.5
                    palm_cos = ((arm_dx * p_dx + arm_dy * p_dy) / (arm_len * p_len)) if (arm_len > 1e-5 and p_len > 1e-5) else 0.0
                    wrist_err = ((lm_wrist[0] - wrist_xy[0]) ** 2 + (lm_wrist[1] - wrist_xy[1]) ** 2) ** 0.5
                    if palm_cos > 0.20 and wrist_err < max(0.06, arm_len * 0.8):
                        is_fist = detect_fist(hlm)

                    if cos_sim > 0.25:
                        ray_origin = cand_origin
                        ray_tip = cand_tip
                        pointing_prob = _hand_pointing_prob(hlm)
                        is_pointing_pose = pointing_prob >= 0.45 and not is_fist
                        finger_px = (((hlm[8].x - hlm[5].x) * cw) ** 2 + ((hlm[8].y - hlm[5].y) * ch) ** 2) ** 0.5
                        self._tip_hist.append((now, cand_tip[0] * w, cand_tip[1] * h, float(finger_px)))

            # Bent-elbow upward pose only activates when actually pointing (or already locked onto a fan)
            if upward_mode and not arm_straight_sel and self._locked_entity is None and not is_pointing_pose:
                ray_origin = None
                ray_tip = None

        self._fist_frames = self._fist_frames + 1 if is_fist else 0

        if ray_origin and ray_tip:
            if self._smooth_origin is None or (now - self._last_seen_at) > self.dropout_grace_sec:
                self._smooth_origin = ray_origin
                self._smooth_tip = ray_tip
                self._smooth_wall_hit = wall_hit_3d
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
                if wall_hit_3d is not None:
                    if self._smooth_wall_hit is None:
                        self._smooth_wall_hit = wall_hit_3d
                    else:
                        self._smooth_wall_hit = (
                            a * wall_hit_3d[0] + (1 - a) * self._smooth_wall_hit[0],
                            a * wall_hit_3d[1] + (1 - a) * self._smooth_wall_hit[1],
                        )
            self._last_seen_at = now
        elif (now - self._last_seen_at) <= self.dropout_grace_sec and self._smooth_origin and self._smooth_tip:
            ray_origin = self._smooth_origin
            ray_tip = self._smooth_tip
            wall_hit_3d = self._smooth_wall_hit

        if ray_origin and ray_tip:
            s_origin = self._smooth_origin or ray_origin
            s_tip = self._smooth_tip or ray_tip
            s_wall = self._smooth_wall_hit or wall_hit_3d
            dx = s_tip[0] - s_origin[0]
            dy = s_tip[1] - s_origin[1]
            norm = (dx * dx + dy * dy) ** 0.5
            ux, uy = (dx / norm, dy / norm) if norm > 1e-5 else (0.0, -1.0)

            pointing_steeply_up = (uy < -0.55) and (s_tip[1] < active_shoulder_y - 0.04)
            overhead_mode = upward_mode or pointing_steeply_up
            overhead_zones = [z for z in self.zones if self._is_overhead(z)]
            wall_zones = [z for z in self.zones if not self._is_overhead(z)]

            # 1) Upward point (straight OR bent elbow) targets overhead fixtures (ceiling fans, pendants) first,
            #    with a forgiving angular "magnet" since there are few of them and they're hard to aim at precisely.
            if overhead_mode and overhead_zones:
                aimed = self._aim_overhead(s_tip, ux, uy, overhead_zones)
                if aimed is not None:
                    hit_entity, hit_point = aimed

            # Bent-elbow upward pose is ONLY for overhead fixtures (avoids random wall hits from relaxed arms)
            allow_walls = arm_straight_sel or not upward_mode

            # 2) 3D wall impact point against wall-mounted zones (passes cleanly behind hanging ceiling fans!)
            if hit_entity is None and allow_walls and s_wall is not None:
                for z in wall_zones:
                    if _point_in_polygon(s_wall[0], s_wall[1], z.points):
                        hit_entity = z.entity_id
                        hit_point = s_wall
                        break

            # 3) Fallback 2D raycast
            if hit_entity is None and allow_walls:
                best_dist = 999.0
                for z in wall_zones:
                    pt = ray_intersects_polygon(s_tip[0], s_tip[1], ux, uy, z)
                    if pt is not None:
                        d = ((pt[0] - s_tip[0]) ** 2 + (pt[1] - s_tip[1]) ** 2) ** 0.5
                        if d < best_dist:
                            best_dist = d
                            hit_entity = z.entity_id
                            hit_point = pt

            target_draw = hit_point or s_wall or (s_tip[0] + ux * 0.6, s_tip[1] + uy * 0.6)
            p0 = (int(s_tip[0] * w), int(s_tip[1] * h))
            p1 = (int(target_draw[0] * w), int(target_draw[1] * h))
            ray_color = (80, 230, 140) if hit_entity else (255, 180, 60)
            cv2.line(frame, p0, p1, ray_color, 3, cv2.LINE_AA)
            cv2.circle(frame, p0, 6, (255, 255, 255), -1)
            cv2.circle(frame, p1, 12, ray_color, 2, cv2.LINE_AA)
            cv2.circle(frame, p1, 4, ray_color, -1, cv2.LINE_AA)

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

            # Use pure RTMPose wrist coordinates for swipe tracking so finger-crop dropout never jumps Y!
            track_x, track_y = wrist_xy if wrist_xy is not None else (s_tip[0], s_tip[1])

            if self._locked_entity is None:
                hit_dom = (hit_entity or "").split(".")[0]
                req_cd = {"cover": self.cover_cooldown_sec, "fan": self.fan_cooldown_sec}.get(hit_dom, self.cooldown_sec)
                in_cooldown = (now - self._last_trigger_at) < req_cd
                if not is_pointing_pose or self._require_arm_reset or in_cooldown:
                    hit_entity = None
                if hit_entity != self._hover_entity:
                    self._hover_entity = hit_entity
                    self._hover_started_at = now
                held_sec = (now - self._hover_started_at) if hit_entity else 0.0
                wake_progress = min(1.0, held_sec / self.wake_hold_sec) if hit_entity else 0.0

                if hit_entity and wake_progress >= 1.0:
                    self._locked_entity = hit_entity
                    self._locked_arm_side = chosen_arm_side
                    self._locked_shoulder_xy = active_shoulder_xy
                    matched = next((z.name for z in self.zones if z.entity_id == hit_entity), hit_entity)
                    self._locked_name = matched
                    self._lock_start_wrist_x = track_x
                    self._lock_start_wrist_y = track_y
                    self._lock_shoulder_y = active_shoulder_y
                    self._lock_started_at = now
                    self._lock_base_level = get_level(hit_entity) if get_level else 50
            else:
                wake_progress = 1.0
                self._locked_shoulder_xy = active_shoulder_xy
                lock_elapsed = now - self._lock_started_at
                dy_move = self._lock_start_wrist_y - track_y  # wrist UP = positive
                dx_abs = abs(track_x - self._lock_start_wrist_x)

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

                if self._locked_entity.startswith("fan."):
                    # Fan grammar: swirl fingertip = START, close fist = STOP (no vertical swipes,
                    # since a swirl naturally moves the wrist up and down).
                    cv2.putText(frame, "Swirl = ON  |  Fist = OFF", (24, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 230, 140), 2, cv2.LINE_AA)
                    fan_action: Optional[str] = None
                    if lock_elapsed > 0.20 and self._fist_frames == 2:
                        fan_action = "turn_off"
                    else:
                        recent = [s for s in self._tip_hist if s[0] >= max(now - 1.6, self._lock_started_at - 0.6)]
                        if detect_swirl(recent):
                            fan_action = "turn_on"
                    if fan_action is not None:
                        entity = self._locked_entity
                        self._locked_entity = None
                        self._hover_entity = None
                        self._last_trigger_at = now
                        self._last_trigger_entity = entity
                        self._require_arm_reset = True
                        self._tip_hist.clear()
                        self.status["last_triggered"] = {"entity_id": entity, "action": fan_action, "at": time.time()}
                        if on_action:
                            on_action(entity, fan_action, None)
                    elif lock_elapsed > self.fan_lock_timeout_sec:
                        self._locked_entity = None
                        self._hover_entity = None
                elif lock_elapsed < 0.15:
                    self._lock_start_wrist_y = track_y
                    self._lock_start_wrist_x = track_x
                    self._lock_shoulder_y = active_shoulder_y
                elif dx_abs > 0.25:
                    self._locked_entity = None
                    self._hover_entity = None
                elif dy_move >= 0.048:
                    # Ignore redundant open if cover is already fully open (avoids wind-up before swipe down!)
                    if self._locked_entity.startswith("cover.") and self._lock_base_level >= 95:
                        self._lock_start_wrist_y = track_y
                    else:
                        entity = self._locked_entity
                        self._locked_entity = None
                        self._hover_entity = None
                        self._last_trigger_at = now
                        self._last_trigger_entity = entity
                        self._require_arm_reset = True
                        self.status["last_triggered"] = {"entity_id": entity, "action": "turn_on", "at": time.time()}
                        if on_action:
                            on_action(entity, "turn_on", None)
                elif dy_move <= -0.048 and (track_y <= self._lock_shoulder_y + 0.08 or lock_elapsed < 0.80):
                    # Ignore redundant close if cover is already closed (avoids wind-up dip before swipe up!)
                    if self._locked_entity.startswith("cover.") and self._lock_base_level <= 5:
                        self._lock_start_wrist_y = track_y
                    else:
                        entity = self._locked_entity
                        self._locked_entity = None
                        self._hover_entity = None
                        self._last_trigger_at = now
                        self._last_trigger_entity = entity
                        self._require_arm_reset = True
                        self.status["last_triggered"] = {"entity_id": entity, "action": "turn_off", "at": time.time()}
                        if on_action:
                            on_action(entity, "turn_off", None)
                elif track_y > self._lock_shoulder_y + 0.10:
                    self._locked_entity = None
                    self._hover_entity = None
                elif not self._locked_entity.startswith("cover.") and is_fist and not self._was_fist and lock_elapsed > 0.20:
                    entity = self._locked_entity
                    self._locked_entity = None
                    self._hover_entity = None
                    self._last_trigger_at = now
                    self._last_trigger_entity = entity
                    self._require_arm_reset = True
                    self.status["last_triggered"] = {"entity_id": entity, "action": "toggle", "at": time.time()}
                    if on_action:
                        on_action(entity, "toggle", None)

            self._was_fist = is_fist
            ml_gesture = None
            ml_conf = None
            if self._gesture_clf is not None and len(self.landmark_buffer) >= 6:
                recent = [f for f in self.landmark_buffer if f["t"] >= time.time() - 1.2]
                poses = extract_clip_poses({"frames": recent[-24:]})
                if len(poses) >= 4:
                    feat = extract_sequence_features(poses).reshape(1, -1)
                    probs = self._gesture_clf.predict_proba(feat)[0]
                    best_i = int(np.argmax(probs))
                    ml_gesture = str(self._gesture_clf.classes_[best_i])
                    ml_conf = round(float(probs[best_i]), 2)

            self.status.update({
                "hand_detected": True,
                "hovered_entity": self._locked_entity or hit_entity,
                "locked_entity": self._locked_entity,
                "wake_progress": 1.0 if self._locked_entity else round(wake_progress, 2),
                "is_fist": is_fist,
                "ml_gesture": ml_gesture,
                "ml_confidence": ml_conf,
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
                "ml_gesture": None,
                "ml_confidence": None,
            })

        return frame


async def auto_calibrate_light(
    get_frame: Callable[[], Optional[np.ndarray]],
    call_service: Callable[[str, str], Any],
    entity_id: str,
    name: str,
) -> Optional[DeviceZone]:
    on_frames: list[np.ndarray] = []
    off_frames: list[np.ndarray] = []
    last_raw: Optional[np.ndarray] = None

    for _ in range(2):
        await call_service(entity_id, "turn_off")
        await asyncio.sleep(0.45)
        f_off = get_frame()
        if f_off is not None:
            last_raw = f_off
            off_frames.append(cv2.cvtColor(f_off, cv2.COLOR_BGR2GRAY).astype(np.float32))

        await call_service(entity_id, "turn_on")
        await asyncio.sleep(0.45)
        f_on = get_frame()
        if f_on is not None:
            last_raw = f_on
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

    if last_raw is not None:
        try:
            sam_quad = get_segmenter().segment_light_polygon(last_raw, thresh)
            if sam_quad is not None:
                return DeviceZone(entity_id=entity_id, name=name, points=sam_quad, source="auto-sam-light")
        except Exception:
            pass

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
    room_z_map: Optional[np.ndarray] = None,
) -> Optional[DeviceZone]:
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

    await asyncio.sleep(0.25)
    if start_pos is not None and 5 < int(start_pos) < 95:
        await set_cover_position(entity_id, int(start_pos))
    else:
        await call_service(entity_id, return_dir)

    max_val = float(np.max(motion_accum))
    if max_val < 25.0:
        return DeviceZone.from_rect(entity_id, name, 0.20, 0.15, 0.65, 0.65, source="auto-fallback")

    thresh = (motion_accum >= max_val * 0.35).astype(np.uint8) * 255
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    try:
        sam_quad = get_segmenter().segment_window_polygon(baseline, thresh, room_z_map=room_z_map)
        if sam_quad is not None:
            return DeviceZone(entity_id=entity_id, name=name, points=sam_quad, source="auto-sam-window")
    except Exception:
        pass

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = motion_accum.shape[:2]
    min_area = h * w * 0.002
    sig_pts = [c for c in contours if cv2.contourArea(c) >= min_area] or contours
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

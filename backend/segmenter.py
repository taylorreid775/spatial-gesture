"""SlimSAM (Apache 2.0) zero-shot fixture & window polygon auto-segmentation.

Converts sparse motion/brightness anchor masks (e.g., top ~12% roller blind jog
or lamp core diff) into perspective-accurate 4-corner wall polygons [TL, TR, BR, BL].
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SLIMSAM_ENCODER_PATH = MODELS_DIR / "slimsam_encoder_quant.onnx"
SLIMSAM_DECODER_PATH = MODELS_DIR / "slimsam_decoder_quant.onnx"

SLIMSAM_ENCODER_URL = (
    "https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/vision_encoder_quantized.onnx"
)
SLIMSAM_DECODER_URL = (
    "https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/prompt_encoder_mask_decoder_quantized.onnx"
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ensure_slimsam_models() -> tuple[Path, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not SLIMSAM_ENCODER_PATH.exists():
        urllib.request.urlretrieve(SLIMSAM_ENCODER_URL, SLIMSAM_ENCODER_PATH)
    if not SLIMSAM_DECODER_PATH.exists():
        urllib.request.urlretrieve(SLIMSAM_DECODER_URL, SLIMSAM_DECODER_PATH)
    return SLIMSAM_ENCODER_PATH, SLIMSAM_DECODER_PATH


class SlimSAMSegmenter:
    """Lazy-loaded ONNX SlimSAM-77 segmenter + projective 4-line quad fitter."""

    def __init__(self) -> None:
        self._enc: Optional[ort.InferenceSession] = None
        self._dec: Optional[ort.InferenceSession] = None

    def _load(self) -> tuple[ort.InferenceSession, ort.InferenceSession]:
        if self._enc is None or self._dec is None:
            enc_p, dec_p = ensure_slimsam_models()
            self._enc = ort.InferenceSession(str(enc_p), providers=["CPUExecutionProvider"])
            self._dec = ort.InferenceSession(str(dec_p), providers=["CPUExecutionProvider"])
        return self._enc, self._dec

    def encode_image(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
        enc, _ = self._load()
        h, w = frame.shape[:2]
        scale = 1024.0 / max(h, w, 1)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        rgb = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _MEAN) / _STD
        padded = np.zeros((1024, 1024, 3), dtype=np.float32)
        padded[:nh, :nw] = norm
        inp = np.transpose(padded, (2, 0, 1))[None, ...]
        emb, pos = enc.run(None, {"pixel_values": inp})
        return emb, pos, nh, nw

    def segment_window_polygon(
        self,
        frame: np.ndarray,
        motion_mask: np.ndarray,
        room_z_map: Optional[np.ndarray] = None,
    ) -> Optional[list[list[float]]]:
        """Snap a top-strip blind motion mask to the full 4-corner skewed window polygon."""
        h, w = frame.shape[:2]
        ys_m, xs_m = np.where(motion_mask > 0)
        if len(xs_m) < 25:
            return None

        _, dec = self._load()
        emb, pos, nh, nw = self.encode_image(frame)

        # Sample columns across the horizontal span of moving blind panels
        x_lo = int(np.percentile(xs_m, 2))
        x_hi = int(np.percentile(xs_m, 98))
        if x_hi - x_lo < 20:
            return None

        dh, dw = room_z_map.shape[:2] if room_z_map is not None else (0, 0)
        m_span = x_hi - x_lo
        sample_xs = np.linspace(x_lo + int(m_span * 0.08), x_hi - int(m_span * 0.06), 7).astype(int)
        anchors: list[list[float]] = []
        strip_zs: list[float] = []

        for sx in sample_xs:
            col = np.where(motion_mask[:, max(0, sx - 3) : min(w, sx + 4)] > 0)[0]
            if len(col) == 0:
                continue
            top_y = float(col.min()) / h
            bot_y = float(col.max()) / h
            mid_y = (top_y + bot_y) * 0.5
            nx = float(sx) / w
            strip_h = max(0.04, min(0.14, bot_y - top_y))
            anchors.append([nx, mid_y])

            base_z = None
            if room_z_map is not None:
                base_z = float(room_z_map[min(dh - 1, int(mid_y * dh)), min(dw - 1, int(nx * dw))])
                strip_zs.append(base_z)

            # Probe window panes directly beneath the blind strip without hitting foreground chairs
            for mult in (0.9, 1.85):
                py = bot_y + strip_h * mult
                if py >= 0.90:
                    continue
                if room_z_map is not None and base_z is not None:
                    p_z = float(room_z_map[min(dh - 1, int(py * dh)), min(dw - 1, int(nx * dw))])
                    if p_z < base_z * 0.62:
                        continue
                anchors.append([nx, py])

        if not anchors:
            return None

        wall_z = float(np.median(strip_zs)) if strip_zs else None
        pts_px = np.array([[[x * nw, y * nh]] for x, y in anchors], dtype=np.float32)[None, ...]
        lbls = np.ones((1, len(anchors), 1), dtype=np.int64)
        ious, masks = dec.run(
            None,
            {
                "input_points": pts_px,
                "input_labels": lbls,
                "image_embeddings": emb,
                "image_positional_embeddings": pos,
            },
        )

        uh = max(1, int(round(256 * nh / 1024)))
        uw = max(1, int(round(256 * nw / 1024)))
        union_256 = np.zeros((uh, uw), dtype=np.uint8)
        z_256 = cv2.resize(room_z_map, (uw, uh)) if room_z_map is not None else None

        for i in range(len(anchors)):
            best_m = None
            best_iou = -1.0
            for m_idx in range(3):
                m = masks[0, i, m_idx, :uh, :uw] > 0.0
                area = float(m.mean())
                if not (0.004 <= area <= 0.22):
                    continue
                # Reject masks that bleed onto foreground furniture (smaller Z than wall)
                if z_256 is not None and wall_z is not None:
                    if float(np.percentile(z_256[m], 20)) < wall_z * 0.58:
                        continue
                score = float(ious[0, i, m_idx])
                if score > best_iou:
                    best_iou = score
                    best_m = m
            if best_m is not None:
                union_256 |= best_m.astype(np.uint8) * 255

        sam_full = cv2.resize(union_256, (w, h), interpolation=cv2.INTER_NEAREST)
        combined = sam_full | (motion_mask > 0).astype(np.uint8) * 255
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

        cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(combined)
        for c in cnts:
            if cv2.contourArea(c) >= 0.006 * h * w:
                cv2.drawContours(clean_mask, [c], -1, 255, -1)

        return fit_projective_quad(clean_mask)

    def segment_light_polygon(
        self,
        frame: np.ndarray,
        bright_mask: np.ndarray,
    ) -> Optional[list[list[float]]]:
        """Segment a light fixture / shade around its brightness-diff core."""
        h, w = frame.shape[:2]
        ys, xs = np.where(bright_mask > 0)
        if len(xs) < 12:
            return None

        _, dec = self._load()
        emb, pos, nh, nw = self.encode_image(frame)
        cx, cy = float(np.mean(xs)) / w, float(np.mean(ys)) / h
        anchors = [[cx, cy]]

        pts_px = np.array([[[x * nw, y * nh]] for x, y in anchors], dtype=np.float32)[None, ...]
        lbls = np.ones((1, len(anchors), 1), dtype=np.int64)
        ious, masks = dec.run(
            None,
            {
                "input_points": pts_px,
                "input_labels": lbls,
                "image_embeddings": emb,
                "image_positional_embeddings": pos,
            },
        )
        uh = max(1, int(round(256 * nh / 1024)))
        uw = max(1, int(round(256 * nw / 1024)))
        best_m = None
        best_iou = -1.0
        for m_idx in range(3):
            m = masks[0, 0, m_idx, :uh, :uw] > 0.0
            area = float(m.mean())
            if 0.001 <= area <= 0.12 and float(ious[0, 0, m_idx]) > best_iou:
                best_iou = float(ious[0, 0, m_idx])
                best_m = m

        combined = (bright_mask > 0).astype(np.uint8) * 255
        if best_m is not None:
            combined |= cv2.resize(best_m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        return fit_projective_quad(combined)


def fit_projective_quad(mask: np.ndarray) -> Optional[list[list[float]]]:
    """Fit a perspective 4-corner quadrilateral [TL, TR, BR, BL] using Huber line envelopes.

    Straight 3D window/fixture edges project to straight 2D lines under perspective,
    bridging cleanly across furniture occlusions (e.g. armchair backs or mullions).
    """
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) < 40:
        return None

    x_min = int(np.percentile(xs, 1))
    x_max = int(np.percentile(xs, 99))
    span_w = x_max - x_min
    if span_w < 16:
        return None

    cx1 = x_min + int(span_w * 0.06)
    cx2 = x_max - int(span_w * 0.06)
    step = max(1, (cx2 - cx1) // 80)
    top_pts: list[list[float]] = []
    bot_pts: list[list[float]] = []
    for x in range(cx1, max(cx1 + 1, cx2), step):
        col_y = np.where(mask[:, x] > 0)[0]
        if len(col_y) >= 5:
            top_pts.append([x / w, float(col_y.min()) / h])
            bot_pts.append([x / w, float(col_y.max()) / h])

    if len(top_pts) < 4 or len(bot_pts) < 4:
        x, y, bw, bh = cv2.boundingRect(np.column_stack((xs, ys)))
        lx, ty = round(x / w, 4), round(y / h, 4)
        rx, by = round((x + bw) / w, 4), round((y + bh) / h, 4)
        return [[lx, ty], [rx, ty], [rx, by], [lx, by]]

    # Left edge spans rows between left-top y and left-bottom y; right edge spans right-top y to right-bottom y
    ly1 = int(top_pts[0][1] * h) + 4
    ly2 = int(bot_pts[0][1] * h) - 4
    left_pts: list[list[float]] = []
    for y in range(ly1, max(ly1 + 1, ly2), max(1, (ly2 - ly1) // 40 or 1)):
        rx = np.where(mask[y, : x_min + int(span_w * 0.45)] > 0)[0]
        if len(rx) > 0:
            left_pts.append([float(rx.min()) / w, float(y) / h])

    ry1 = int(top_pts[-1][1] * h) + 4
    ry2 = int(bot_pts[-1][1] * h) - 4
    r_off = max(0, x_max - int(span_w * 0.45))
    right_pts: list[list[float]] = []
    for y in range(ry1, max(ry1 + 1, ry2), max(1, (ry2 - ry1) // 40 or 1)):
        rx = np.where(mask[y, r_off:] > 0)[0]
        if len(rx) > 0:
            right_pts.append([float(r_off + rx.max()) / w, float(y) / h])

    if len(left_pts) < 3 or len(right_pts) < 3:
        x, y, bw, bh = cv2.boundingRect(np.column_stack((xs, ys)))
        lx, ty = round(x / w, 4), round(y / h, 4)
        rx, by = round((x + bw) / w, 4), round((y + bh) / h, 4)
        return [[lx, ty], [rx, ty], [rx, by], [lx, by]]

    def _fit_line(pts: list[list[float]]) -> tuple[float, float, float, float]:
        arr = np.array(pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        return float(vx), float(vy), float(x0), float(y0)

    def _intersect(
        l1: tuple[float, float, float, float],
        l2: tuple[float, float, float, float],
    ) -> list[float]:
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            return [round(x1, 4), round(y1, 4)]
        t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
        px = float(np.clip(x1 + t * vx1, 0.0, 1.0))
        py = float(np.clip(y1 + t * vy1, 0.0, 1.0))
        return [round(px, 4), round(py, 4)]

    l_top = _fit_line(top_pts)
    l_bot = _fit_line(bot_pts)
    l_left = _fit_line(left_pts)
    l_right = _fit_line(right_pts)

    return [
        _intersect(l_top, l_left),
        _intersect(l_top, l_right),
        _intersect(l_bot, l_right),
        _intersect(l_bot, l_left),
    ]


_SHARED_SEGMENTER: Optional[SlimSAMSegmenter] = None


def get_segmenter() -> SlimSAMSegmenter:
    global _SHARED_SEGMENTER
    if _SHARED_SEGMENTER is None:
        _SHARED_SEGMENTER = SlimSAMSegmenter()
    return _SHARED_SEGMENTER

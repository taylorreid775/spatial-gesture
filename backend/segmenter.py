"""SlimSAM (Apache 2.0) zero-shot fixture, window, and lamp polygon auto-segmentation.

Converts sparse motion/brightness anchor masks (e.g., top ~12% roller blind jog
or lamp/light-bowl brightness core) into perspective-accurate 4-corner wall polygons
[TL, TR, BR, BL] using global C(M, 4) convex-hull edge intersection + IoU selection.
"""

from __future__ import annotations

import itertools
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
    """Lazy-loaded ONNX SlimSAM-77 segmenter + global C(M,4) projective quad fitter."""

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

        x_lo = int(np.percentile(xs_m, 2))
        x_hi = int(np.percentile(xs_m, 98))
        m_span = x_hi - x_lo
        if m_span < 16:
            return None

        dh, dw = room_z_map.shape[:2] if room_z_map is not None else (0, 0)
        sample_xs = np.linspace(x_lo + int(m_span * 0.08), x_hi - int(m_span * 0.08), 6).astype(int)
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
            strip_h = max(0.04, min(0.12, bot_y - top_y))
            anchors.append([nx, mid_y])

            base_z = None
            if room_z_map is not None:
                base_z = float(room_z_map[min(dh - 1, int(mid_y * dh)), min(dw - 1, int(nx * dw))])
                strip_zs.append(base_z)

            for mult in (1.1, 2.2):
                py = bot_y + strip_h * mult
                if py >= 0.88:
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

        def _mask_geometry_ok(m: np.ndarray) -> bool:
            area = float(m.mean())
            if not (0.0015 <= area <= 0.65):
                return False
            ys_k, xs_k = np.where(m)
            if len(xs_k) == 0:
                return False
            # Scale-free physical invariants (works for tiny windows AND giant floor-to-ceiling glass walls!):
            # 1) Window pane cannot extend far above the top blind headrail
            m_top_norm = float(ys_m.min()) / h
            if float(ys_k.min()) / uh < m_top_norm - 0.07:
                return False
            # 2) Window pane horizontal extent stays bounded near the blind's horizontal span
            m_xlo_norm = float(x_lo) / w
            m_xhi_norm = float(x_hi) / w
            pad_x = max(0.035, (m_xhi_norm - m_xlo_norm) * 0.15)
            if float(xs_k.min()) / uw < m_xlo_norm - pad_x or float(xs_k.max()) / uw > m_xhi_norm + pad_x:
                return False
            if z_256 is not None and wall_z is not None:
                if float(np.percentile(z_256[m], 20)) < wall_z * 0.58:
                    return False
            return True

        # Combine crisp glass-pane masks (m_idx=2); if union height is still shallow (e.g. small French window muntin squares),
        # also include geometry-verified sash masks (m_idx=1) that strictly stay within the blind span!
        for i in range(len(anchors)):
            m2 = masks[0, i, 2, :uh, :uw] > 0.0
            if float(ious[0, i, 2]) >= 0.76 and _mask_geometry_ok(m2):
                union_256 |= m2.astype(np.uint8) * 255

        ys_u = np.where(union_256 > 0)[0]
        shallow = len(ys_u) == 0 or (float(ys_u.max() - ys_u.min()) / uh) < 0.22
        if shallow:
            for i in range(len(anchors)):
                m1 = masks[0, i, 1, :uh, :uw] > 0.0
                if float(ious[0, i, 1]) >= 0.74 and _mask_geometry_ok(m1):
                    union_256 |= m1.astype(np.uint8) * 255

        sam_full = cv2.resize(union_256, (w, h), interpolation=cv2.INTER_NEAREST)
        combined = sam_full | ((motion_mask > 0).astype(np.uint8) * 255)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))

        cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(combined)
        for c in cnts:
            if cv2.contourArea(c) >= 0.003 * h * w:
                cv2.drawContours(clean_mask, [c], -1, 255, -1)

        return fit_projective_quad(clean_mask)

    def segment_light_polygon(
        self,
        frame: np.ndarray,
        bright_mask: np.ndarray,
    ) -> Optional[list[list[float]]]:
        """Segment a lamp shade, sconce, or ceiling-fan light globe around its brightness-diff core."""
        h, w = frame.shape[:2]
        ys, xs = np.where(bright_mask > 0)
        if len(xs) < 6:
            return None

        _, dec = self._load()
        emb, pos, nh, nw = self.encode_image(frame)
        cx, cy = float(np.mean(xs)) / w, float(np.mean(ys)) / h

        pts_px = np.array([[[cx * nw, cy * nh]]], dtype=np.float32)[None, ...]
        lbls = np.ones((1, 1, 1), dtype=np.int64)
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

        chosen: Optional[np.ndarray] = None
        m2 = masks[0, 0, 2, :uh, :uw] > 0.0
        if 0.0003 <= float(m2.mean()) <= 0.16 and float(ious[0, 0, 2]) >= 0.70:
            chosen = m2
        else:
            m1 = masks[0, 0, 1, :uh, :uw] > 0.0
            if 0.0003 <= float(m1.mean()) <= 0.18:
                chosen = m1

        combined = (bright_mask > 0).astype(np.uint8) * 255
        if chosen is not None:
            combined |= cv2.resize(chosen.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        return fit_projective_quad(combined)


def _intersect_lines(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    det = float(d1[0] * (-d2[1]) - d1[1] * (-d2[0]))
    if abs(det) < 1e-5:
        return None
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    t = (dx * float(-d2[1]) - dy * float(-d2[0])) / det
    return np.array([p1[0] + t * d1[0], p1[1] + t * d1[1]], dtype=np.float32)


def fit_projective_quad(mask: np.ndarray) -> Optional[list[list[float]]]:
    """Fit a global 4-corner perspective quadrilateral [TL, TR, BR, BL] over simplified hull edges.

    Evaluates C(M, 4) <= 495 candidate 4-edge intersections around the simplified convex hull
    (rejecting spiky <42 deg diamond corners) and selects the quad maximizing IoU + mask recall.
    """
    mh, mw = 135, 240
    m_small = cv2.resize(mask, (mw, mh), interpolation=cv2.INTER_AREA) > 127
    mask_area = int(m_small.sum())
    if mask_area < 8:
        return None

    cnts, _ = cv2.findContours(m_small.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(np.vstack(cnts)).reshape(-1, 2).astype(np.float32)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    peri = cv2.arcLength(hull, True)

    eps = 0.004
    simp = hull
    while len(simp) > 14:
        eps *= 1.35
        simp = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2).astype(np.float32)

    min_rect = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    candidates: list[np.ndarray] = [min_rect]

    if len(simp) >= 4:
        edges: list[tuple[np.ndarray, np.ndarray, float]] = []
        for i in range(len(simp)):
            p1 = simp[i]
            p2 = simp[(i + 1) % len(simp)]
            d = p2 - p1
            length = float(np.linalg.norm(d))
            if length > 1.5:
                edges.append((p1, d / length, length))
        if len(edges) > 12:
            top_idx = sorted(range(len(edges)), key=lambda k: edges[k][2], reverse=True)[:12]
            edges = [edges[k] for k in sorted(top_idx)]

        shortlist: list[tuple[float, np.ndarray]] = []
        for ia, ib, ic, id_ in itertools.combinations(range(len(edges)), 4):
            dirs = (edges[ia][1], edges[ib][1], edges[ic][1], edges[id_][1])
            if any(abs(float(np.dot(dirs[k], dirs[(k + 1) % 4]))) > 0.74 for k in range(4)):
                continue
            q0 = _intersect_lines(edges[ia][0], edges[ia][1], edges[ib][0], edges[ib][1])
            q1 = _intersect_lines(edges[ib][0], edges[ib][1], edges[ic][0], edges[ic][1])
            q2 = _intersect_lines(edges[ic][0], edges[ic][1], edges[id_][0], edges[id_][1])
            q3 = _intersect_lines(edges[id_][0], edges[id_][1], edges[ia][0], edges[ia][1])
            if q0 is None or q1 is None or q2 is None or q3 is None:
                continue
            q = np.stack((q0, q1, q2, q3), axis=0)
            if (
                np.any(q[:, 0] < -mw * 0.12)
                or np.any(q[:, 0] > mw * 1.12)
                or np.any(q[:, 1] < -mh * 0.12)
                or np.any(q[:, 1] > mh * 1.12)
            ):
                continue
            if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
                continue
            qa = float(cv2.contourArea(q))
            if hull_area * 0.85 <= qa <= hull_area * 1.45:
                shortlist.append((abs(qa - hull_area), q))
        shortlist.sort(key=lambda x: x[0])
        candidates.extend(q for _, q in shortlist[:25])

    canvas = np.zeros((mh, mw), dtype=np.uint8)
    best_quad = min_rect
    best_obj = -1e9
    for q in candidates:
        qc = np.clip(q, [0, 0], [mw - 1, mh - 1])
        canvas.fill(0)
        cv2.fillConvexPoly(canvas, np.round(qc).astype(np.int32), 1)
        b = canvas.astype(bool)
        inter = int(np.logical_and(b, m_small).sum())
        uni = int(np.logical_or(b, m_small).sum())
        recall = inter / mask_area
        iou = inter / max(uni, 1)
        obj = iou + 0.20 * recall
        if obj > best_obj:
            best_obj = obj
            best_quad = qc

    c = best_quad.mean(axis=0)
    angles = np.arctan2(best_quad[:, 1] - c[1], best_quad[:, 0] - c[0])
    quad = best_quad[np.argsort(angles)]
    top2 = np.argsort(quad[:, 1])[:2]
    tl_idx = int(top2[np.argmin(quad[top2, 0])])
    quad = np.roll(quad, -tl_idx, axis=0)
    return [[round(float(x / mw), 4), round(float(y / mh), 4)] for x, y in quad]


_SHARED_SEGMENTER: Optional[SlimSAMSegmenter] = None


def get_segmenter() -> SlimSAMSegmenter:
    global _SHARED_SEGMENTER
    if _SHARED_SEGMENTER is None:
        _SHARED_SEGMENTER = SlimSAMSegmenter()
    return _SHARED_SEGMENTER

"""Body-normalized 3D skeleton feature extraction, 3D augmentation, and NTU RGB+D loader."""

import math
from pathlib import Path
from typing import Any

import numpy as np

# MediaPipe indices used in our clips:
# 11: L_SHOULDER, 12: R_SHOULDER, 13: L_ELBOW, 14: R_ELBOW, 15: L_WRIST, 16: R_WRIST
ARM_JOINTS = ("11", "12", "13", "14", "15", "16")


def rotate_3d_yaw(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate (N, 3) 3D points around the vertical Y axis (simulates camera azimuth)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return pts @ rot.T


def normalize_body_frame(pose_3d: dict[str, list[float]]) -> np.ndarray:
    """
    Convert raw 3D (or 2D with z=0) landmarks into a body-centered, scale- and yaw-invariant vector.
    Origin = shoulder midpoint; X-axis = Left->Right shoulder; scale = shoulder width.
    Returns a 12-float vector for L/R elbow & wrist (4 joints x 3 coords).
    """
    l_sh = np.array(pose_3d["11"][:3] if len(pose_3d["11"]) >= 3 else [*pose_3d["11"][:2], 0.0], dtype=np.float32)
    r_sh = np.array(pose_3d["12"][:3] if len(pose_3d["12"]) >= 3 else [*pose_3d["12"][:2], 0.0], dtype=np.float32)
    mid = (l_sh + r_sh) * 0.5
    sh_vec = r_sh - l_sh
    sh_width = max(float(np.linalg.norm(sh_vec)), 0.035)

    # Yaw alignment in XZ plane so shoulder-to-shoulder always lies on +X
    yaw = math.atan2(float(sh_vec[2]), float(sh_vec[0]))
    out: list[float] = []
    for j in ("13", "14", "15", "16"):
        raw_j = pose_3d[j]
        pt3 = np.array(raw_j[:3] if len(raw_j) >= 3 else [*raw_j[:2], 0.0], dtype=np.float32)
        p = (pt3 - mid) / sh_width
        p_rot = rotate_3d_yaw(p.reshape(1, 3), -yaw).reshape(3)
        out.extend(p_rot.tolist())
    return np.array(out, dtype=np.float32)


def extract_clip_poses(clip_data: dict[str, Any]) -> list[dict[str, list[float]]]:
    """Extract canonical 3-coord pose dicts from a saved clip JSON (supports pose_3d or RTMPose pose_2d)."""
    out: list[dict[str, list[float]]] = []
    for f in clip_data.get("frames", []):
        p3 = f.get("pose_3d")
        if p3 and all(k in p3 for k in ARM_JOINTS):
            out.append({k: [float(p3[k][0]), float(p3[k][1]), float(p3[k][2])] for k in ARM_JOINTS})
            continue
        p2 = f.get("pose_2d")
        if p2 and all(k in p2 for k in ARM_JOINTS):
            # Convert [x, y, confidence_score] -> [x, y, 0.0] (pixel-free normalized skeleton!)
            out.append({k: [float(p2[k][0]), float(p2[k][1]), 0.0] for k in ARM_JOINTS})
    return out


def extract_sequence_features(frames_3d: list[dict[str, list[float]]], target_steps: int = 12) -> np.ndarray:
    """
    Resample a sequence of pose_3d dicts into `target_steps` body-normalized frames
    plus delta-Y / delta-Z velocity summaries -> fixed-length 1D feature vector.
    """
    valid = [f for f in frames_3d if f and all(k in f for k in ARM_JOINTS)]
    if len(valid) < 2:
        return np.zeros(target_steps * 12 + 6, dtype=np.float32)

    idxs = np.linspace(0, len(valid) - 1, target_steps).astype(int)
    seq = np.stack([normalize_body_frame(valid[i]) for i in idxs], axis=0)  # (T, 12)

    # Summary deltas for L_WRIST (idx 6..8) and R_WRIST (idx 9..11)
    l_dy = float(seq[-1, 7] - seq[0, 7])
    r_dy = float(seq[-1, 10] - seq[0, 10])
    l_dz = float(seq[-1, 8] - seq[0, 8])
    r_dz = float(seq[-1, 11] - seq[0, 11])
    l_max_y = float(np.min(seq[:, 7]))  # MediaPipe Y is down, so min Y = highest point
    r_max_y = float(np.min(seq[:, 10]))

    summary = np.array([l_dy, r_dy, l_dz, r_dz, l_max_y, r_max_y], dtype=np.float32)
    return np.concatenate([seq.flatten(), summary])


def augment_pose_sequence(frames_3d: list[dict[str, list[float]]]) -> list[list[dict[str, list[float]]]]:
    """Generate 3D yaw-rotated (0, 45, 90, 180 deg) and left-right mirrored sequences."""
    augmented: list[list[dict[str, list[float]]]] = []
    valid = [f for f in frames_3d if f and all(k in f for k in ARM_JOINTS)]
    if len(valid) < 2:
        return augmented

    for deg in (0, 45, 90, 180):
        rad = math.radians(deg)
        rot_seq = []
        for f in valid:
            nf: dict[str, list[float]] = {}
            for k in ARM_JOINTS:
                p = rotate_3d_yaw(np.array(f[k], dtype=np.float32).reshape(1, 3), rad).reshape(3)
                nf[k] = p.tolist()
            rot_seq.append(nf)
        augmented.append(rot_seq)

    # Mirror L <-> R
    swap = {"11": "12", "12": "11", "13": "14", "14": "13", "15": "16", "16": "15"}
    mir_seq = []
    for f in valid:
        nf = {k: [-f[swap[k]][0], f[swap[k]][1], f[swap[k]][2]] for k in ARM_JOINTS}
        mir_seq.append(nf)
    augmented.append(mir_seq)

    return augmented


def load_ntu_skeleton_file(path: Path) -> list[dict[str, list[float]]]:
    """
    Parse an NTU RGB+D `.skeleton` file into MediaPipe-compatible `pose_3d` dicts.
    NTU 1-based joint indices (0-based):
      L_SHOULDER=4, L_ELBOW=5, L_WRIST=6, R_SHOULDER=8, R_ELBOW=9, R_WRIST=10
    Note: NTU +Y is UP, whereas MediaPipe +Y is DOWN, so we negate Y.
    """
    ntu_to_mp = {4: "11", 5: "13", 6: "15", 8: "12", 9: "14", 10: "16"}
    lines = path.read_text().splitlines()
    if not lines:
        return []

    idx = 0
    num_frames = int(lines[idx].strip())
    idx += 1
    frames: list[dict[str, list[float]]] = []

    for _ in range(num_frames):
        if idx >= len(lines):
            break
        body_count = int(lines[idx].strip())
        idx += 1
        pose_dict: dict[str, list[float]] = {}
        for b in range(body_count):
            if idx >= len(lines):
                break
            idx += 1  # skip body info line
            joint_count = int(lines[idx].strip())
            idx += 1
            for j in range(joint_count):
                if idx >= len(lines):
                    break
                parts = lines[idx].strip().split()
                idx += 1
                if b == 0 and j in ntu_to_mp and len(parts) >= 3:
                    x, y, z = float(parts[0]), -float(parts[1]), float(parts[2])
                    pose_dict[ntu_to_mp[j]] = [x, y, z]
        if len(pose_dict) == len(ARM_JOINTS):
            frames.append(pose_dict)
    return frames

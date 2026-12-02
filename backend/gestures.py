"""Pure, unit-testable gesture primitives (no camera / model dependencies).

- is_upward_forearm: bent-elbow "point at the ceiling" pose (fans, pendants)
- detect_fist: curled-finger check on 21 MediaPipe hand landmarks
- detect_swirl: circular fingertip motion ("spin it up") from a short trajectory
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def is_upward_forearm(
    s_pt: Sequence[float],
    e_pt: Sequence[float],
    w_pt: Sequence[float],
    torso_h: float,
    nose_pt: Sequence[float] | None = None,
) -> bool:
    """True if the forearm (elbow -> wrist) points steeply up, regardless of elbow bend.

    Lets a relaxed "elbow at my side, finger to the ceiling" pose aim at overhead fixtures.
    """
    fx = float(w_pt[0] - e_pt[0])
    fy = float(w_pt[1] - e_pt[1])
    f_len = math.hypot(fx, fy)
    if f_len < torso_h * 0.22:
        return False  # too foreshortened / noisy to trust a direction
    if fy / f_len > -0.70:
        return False  # must be within ~45 deg of straight up (image Y grows downward)
    if float(w_pt[1]) > float(s_pt[1]) + torso_h * 0.55:
        return False  # hand must be at least at upper-chest height
    if nose_pt is not None:
        if math.hypot(float(w_pt[0] - nose_pt[0]), float(w_pt[1] - nose_pt[1])) < torso_h * 0.18:
            return False  # hand at the mouth/nose (drinking, eating, scratching)
    return True


def detect_fist(hlm: Any) -> bool:
    """>=3 of 4 fingertips curled back toward the wrist (MediaPipe 21-landmark layout)."""
    wrist = hlm[0]
    curled = sum(
        1
        for tip_i, mcp_i in ((8, 5), (12, 9), (16, 13), (20, 17))
        if ((hlm[tip_i].x - wrist.x) ** 2 + (hlm[tip_i].y - wrist.y) ** 2)
        < ((hlm[mcp_i].x - wrist.x) ** 2 + (hlm[mcp_i].y - wrist.y) ** 2) * 1.15
    )
    return curled >= 3


def detect_swirl(
    samples: Sequence[tuple[float, float, float, float]],
    min_turn_rad: float = 1.5 * math.pi,
    min_radius_scale: float = 0.30,
) -> bool:
    """Detect a circular fingertip swirl.

    samples: (t, x_px, y_px, finger_len_px) in chronological order.
    Fires when the fingertip sweeps >= ~270 deg around its own centroid on a
    reasonably round path whose radius is meaningful relative to finger length
    (scale-free: works whether the person is 1 m or 6 m from the camera).
    """
    if len(samples) < 8:
        return False
    pts = np.array([[s[1], s[2]] for s in samples], dtype=np.float64)
    scale = float(np.median([s[3] for s in samples]))
    c = pts.mean(axis=0)
    v = pts - c
    r = np.hypot(v[:, 0], v[:, 1])
    mean_r = float(r.mean())
    if mean_r < max(2.0, scale * min_radius_scale):
        return False  # jitter, not a deliberate circle
    if float(r.std()) / mean_r > 0.55:
        return False  # line / zig-zag, not a loop

    ang = np.arctan2(v[:, 1], v[:, 0])
    d = np.diff(ang)
    d = (d + math.pi) % (2 * math.pi) - math.pi  # wrap to [-pi, pi)
    if np.any(np.abs(d) > 1.6):
        return False  # implausible jumps (tracking glitch through centroid)
    total = float(np.sum(d))
    # Must keep turning in one direction (clockwise OR counter-clockwise)
    same_dir = float(np.mean(np.sign(d) == np.sign(total))) if total != 0 else 0.0
    return abs(total) >= min_turn_rad and same_dir >= 0.70

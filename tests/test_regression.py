"""Automated regression suite for 3D pointing, false-positive rejection, and gesture features."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.camera import CameraStream
from backend.features import augment_pose_sequence, extract_clip_poses, extract_sequence_features
from backend.gestures import detect_swirl, is_upward_forearm
from backend.main import app
from backend.segmenter import get_segmenter
from backend.trainer import train_gesture_classifier
from backend.vision import DeviceZone, SpatialVisionEngine, _point_in_polygon, ray_intersects_polygon

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "data" / "fixtures"

# Canonical skewed 4-point Main Blinds polygon from living room setup
MAIN_BLINDS_ZONE = DeviceZone(
    entity_id="cover.somfy_blinds_living_room_blinds",
    name="Main Blinds",
    points=[
        [0.043, 0.354],
        [0.916, 0.145],
        [0.854, 0.432],
        [0.141, 0.706],
    ],
    source="fixture",
)


@pytest.fixture(scope="module")
def engine() -> SpatialVisionEngine:
    eng = SpatialVisionEngine()
    eng.zones = [MAIN_BLINDS_ZONE]
    empty_path = FIXTURES / "empty_room.jpg"
    if empty_path.exists():
        eng.update_room_depth(cv2.imread(str(empty_path)))
    return eng


def test_ray_polygon_geometry() -> None:
    zone = DeviceZone.from_rect("light.test", "Test", 0.3, 0.2, 0.6, 0.5)
    hit = ray_intersects_polygon(0.1, 0.35, 1.0, 0.0, zone)
    assert hit is not None
    assert abs(hit[0] - 0.3) < 1e-4

    miss = ray_intersects_polygon(0.1, 0.35, -1.0, 0.0, zone)
    assert miss is None


def test_3d_feature_invariance() -> None:
    dummy = [
        {"11": [-0.2, 0.0, 0.0], "12": [0.2, 0.0, 0.0], "13": [-0.3, 0.2, 0.0], "14": [0.3, 0.2, 0.0], "15": [-0.3, 0.4 - 0.02 * i, 0.2], "16": [0.3, 0.4, 0.0]}
        for i in range(10)
    ]
    augs = augment_pose_sequence(dummy)
    assert len(augs) == 5
    # Yaw rotations (0, 45, 90, 180 deg) must produce identical body-normalized vectors!
    v0 = extract_sequence_features(augs[0])
    v180 = extract_sequence_features(augs[3])
    np.testing.assert_allclose(v0, v180, atol=1e-4)


@pytest.mark.skipif(not (FIXTURES / "point_back.jpg").exists(), reason="Local room fixtures not present")
def test_living_room_positives(engine: SpatialVisionEngine) -> None:
    for fname in ("point_back.jpg", "point_side.jpg", "point_low_corner.jpg"):
        engine._last_seen_at = 0.0
        engine._hover_entity = None
        engine._locked_entity = None
        engine._require_arm_reset = False
        img = cv2.imread(str(FIXTURES / fname))
        engine.process_frame(img)
        assert engine.status["hovered_entity"] == "cover.somfy_blinds_living_room_blinds", f"Failed to hit blinds on {fname}: {engine.status}"


@pytest.mark.skipif(not (FIXTURES / "phantom_rug_neg.jpg").exists(), reason="Local room fixtures not present")
def test_living_room_negatives(engine: SpatialVisionEngine) -> None:
    for fname in ("empty_room.jpg", "phantom_rug_neg.jpg", "open_palms_neg.jpg"):
        engine._last_seen_at = 0.0
        engine._hover_entity = None
        engine._locked_entity = None
        engine._require_arm_reset = False
        img = cv2.imread(str(FIXTURES / fname))
        out = engine.process_frame(img.copy())
        assert engine.status["hovered_entity"] is None, f"False positive hover on {fname}: {engine.status}"
        assert engine.status["hand_detected"] is False, f"False positive active hand on {fname}: {engine.status}"
        if fname == "empty_room.jpg":
            assert np.array_equal(out, img), "Phantom skeleton drawn on empty room!"
        elif fname == "phantom_rug_neg.jpg":
            h, w = img.shape[:2]
            # Verify armchair + floral rug ROI (where phantom arm previously appeared) is 100% clean
            ry1, ry2 = int(0.43 * h), int(0.70 * h)
            rx1, rx2 = int(0.75 * w), int(0.95 * w)
            assert np.array_equal(out[ry1:ry2, rx1:rx2], img[ry1:ry2, rx1:rx2]), "Phantom skeleton lines drawn on armchair/rug!"


@pytest.mark.skipif(not (FIXTURES / "pristine_empty_room.jpg").exists(), reason="Pristine 12:55 PM room fixture not present")
def test_sam_pristine_window_segmentation(engine: SpatialVisionEngine) -> None:
    """Verify zero-shot SlimSAM snaps Main Blinds (diagonal left frame), End Blind, and Lamps on OVERLAY-FREE frame."""
    img = cv2.imread(str(FIXTURES / "pristine_empty_room.jpg"))
    h, w = img.shape[:2]
    z_engine = SpatialVisionEngine()
    z_engine.update_room_depth(img)
    seg = get_segmenter()

    # 1) Main Blinds (3 bays on left/back wall)
    motion_mask = np.zeros((h, w), dtype=np.uint8)
    for poly in (
        [[0.048, 0.355], [0.33, 0.275], [0.34, 0.345], [0.062, 0.425]],
        [[0.36, 0.265], [0.55, 0.205], [0.555, 0.275], [0.368, 0.335]],
        [[0.57, 0.195], [0.718, 0.150], [0.712, 0.215], [0.572, 0.260]],
    ):
        cv2.fillConvexPoly(motion_mask, (np.array(poly) * np.array([w, h])).astype(np.int32), 255)

    quad = seg.segment_window_polygon(img, motion_mask, room_z_map=z_engine.room_z_map)
    assert quad is not None and len(quad) == 4
    # Diagonal left window frame check: BL.x (~0.16) must slope well inward of TL.x (~0.04) — NOT vertical on curtain!
    assert quad[3][0] - quad[0][0] >= 0.08, f"Left edge failed to follow diagonal window frame (grabbed curtain): {quad}"
    assert not _point_in_polygon(0.07, 0.65, quad), f"Left curtain falsely included in Main Blinds quad: {quad}"
    assert _point_in_polygon(0.25, 0.52, quad), f"Lower-left window glass missed by SAM quad: {quad}"
    assert _point_in_polygon(0.45, 0.42, quad), f"Center window glass missed by SAM quad: {quad}"
    assert not _point_in_polygon(0.55, 0.62, quad), f"SAM quad bled onto foreground armchair: {quad}"

    # 2) End Blind (right perpendicular wall window)
    end_motion = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(
        end_motion,
        (np.array([[0.810, 0.135], [0.885, 0.165], [0.875, 0.215], [0.800, 0.185]]) * np.array([w, h])).astype(np.int32),
        255,
    )
    end_quad = seg.segment_window_polygon(img, end_motion, room_z_map=z_engine.room_z_map)
    assert end_quad is not None and len(end_quad) == 4
    assert _point_in_polygon(0.83, 0.28, end_quad), f"End Blind window missed: {end_quad}"
    assert not _point_in_polygon(0.76, 0.25, end_quad), f"End Blind bled onto corner table lamp: {end_quad}"

    # 3) Corner Table Lamp & Ceiling Fan Light (from brightness core seed)
    lamp_seed = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(lamp_seed, (int(0.773 * w), int(0.255 * h)), 8, 255, -1)
    lamp_quad = seg.segment_light_polygon(img, lamp_seed)
    assert lamp_quad is not None and len(lamp_quad) == 4
    assert _point_in_polygon(0.773, 0.255, lamp_quad), f"Corner lamp shade missed: {lamp_quad}"
    assert not _point_in_polygon(0.84, 0.28, lamp_quad), f"Corner lamp bled onto End Blind window: {lamp_quad}"


def test_pose2d_clip_trainer_and_api(tmp_path: Path) -> None:
    """Verify skeleton-only trainer works on RTMPose pose_2d clips and API endpoints respond cleanly."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for i, (label, dy) in enumerate((("swipe_up", -0.025), ("swipe_up", -0.020), ("swipe_down", 0.025), ("swipe_down", 0.020))):
        frames = [
            {
                "t": 1000.0 + t * 0.05,
                "pose_2d": {
                    "11": [0.45, 0.50, 0.9],
                    "12": [0.55, 0.50, 0.9],
                    "13": [0.42, 0.58, 0.9],
                    "14": [0.58, 0.52 + dy * t * 0.5, 0.9],
                    "15": [0.42, 0.66, 0.9],
                    "16": [0.60, 0.50 + dy * t, 0.9],
                },
                "pose_3d": None,
            }
            for t in range(10)
        ]
        (clips_dir / f"verified_{label}_{i}.json").write_text(json.dumps({"label": label, "frames": frames}))

    out_model = tmp_path / "gesture_clf.joblib"
    res = train_gesture_classifier(clips_dir, out_model)
    assert res["ok"] is True
    assert res["clips_used"] == 4
    assert out_model.exists()
    assert res["cv_accuracy"] == 1.0

    # Verify static image replay in CameraStream
    sample_img = tmp_path / "room.jpg"
    cv2.imwrite(str(sample_img), np.zeros((120, 160, 3), dtype=np.uint8))
    cam = CameraStream(str(sample_img))
    cam.start()
    try:
        for _ in range(20):
            if cam.get_frame() is not None:
                break
            cv2.waitKey(10)
        assert cam.get_frame() is not None
    finally:
        cam.stop()

    # Verify Clip Inspector & Presets endpoints
    client = TestClient(app)
    r_clips = client.get("/api/clips")
    assert r_clips.status_code == 200
    assert "clips" in r_clips.json()
    r_presets = client.get("/api/camera/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) >= 2


@pytest.mark.skipif(not (FIXTURES / "pristine_empty_room.jpg").exists(), reason="Pristine room fixture not present")
def test_hanging_fan_vs_wall_blinds_disambiguation() -> None:
    """Verify 2.5D depth separates mid-room hanging Fan Light from overlapping Main Blinds behind it."""
    img = cv2.imread(str(FIXTURES / "pristine_empty_room.jpg"))
    eng = SpatialVisionEngine()
    eng.update_room_depth(img)

    fan_zone = DeviceZone(
        entity_id="light.ceiling_fan",
        name="Fan Light",
        points=[[0.49, 0.19], [0.55, 0.19], [0.55, 0.27], [0.49, 0.27]],
        source="auto-sam-light",
    )
    assert eng._is_hanging_foreground(fan_zone) is True
    assert eng._is_hanging_foreground(MAIN_BLINDS_ZONE) is False

    # Forward ray from rug (ank=(0.55, 0.75)) passing across (0.52, 0.24) must pass BEHIND fan (Z=0.24) to hit wall!
    wall_uv = eng._raycast_3d_wall((0.55, 0.52), (0.53, 0.44), (0.55, 0.62), (0.55, 0.75), img.shape[1] / img.shape[0])
    assert wall_uv is not None


@pytest.mark.skipif(not (ROOT / "data" / "room_benchmark" / "room4_us_living_room.jpg").exists(), reason="Multi-room benchmark not downloaded")
def test_multi_room_benchmark_generalization() -> None:
    """Verify SlimSAM + Depth V2 generalizes zero-shot across external rooms without room-specific tuning."""
    seg = get_segmenter()
    eng = SpatialVisionEngine()

    # Room 4: Oklahoma living room with perpendicular windows + Tiffany lamp
    r4 = cv2.imread(str(ROOT / "data" / "room_benchmark" / "room4_us_living_room.jpg"))
    h, w = r4.shape[:2]
    eng.update_room_depth(r4)
    mm = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mm, (np.array([[0.525, 0.245], [0.645, 0.245], [0.645, 0.295], [0.525, 0.295]]) * [w, h]).astype(np.int32), 255)
    win_q = seg.segment_window_polygon(r4, mm, room_z_map=eng.room_z_map)
    assert win_q is not None and _point_in_polygon(0.58, 0.40, win_q)

    # Room 3: Hotel room with large spherical floor lamp (~18% height)
    r3 = cv2.imread(str(ROOT / "data" / "room_benchmark" / "room3_hotel_bedroom.jpg"))
    h3, w3 = r3.shape[:2]
    lm = np.zeros((h3, w3), dtype=np.uint8)
    cv2.circle(lm, (int(0.225 * w3), int(0.125 * h3)), 8, 255, -1)
    globe_q = seg.segment_light_polygon(r3, lm)
    assert globe_q is not None and _point_in_polygon(0.225, 0.125, globe_q)


def test_fan_gestures_upward_bent_and_swirl() -> None:
    """Verify bent-elbow upward pose, circular fingertip swirl (CW/CCW), and overhead fan aiming."""
    # 1) Bent-elbow "finger to ceiling" pose: elbow down at side, wrist straight up above elbow
    s_pt = (0.50, 0.45)
    e_pt = (0.52, 0.62)
    w_pt = (0.52, 0.42)
    assert is_upward_forearm(s_pt, e_pt, w_pt, torso_h=0.20, nose_pt=(0.45, 0.36)) is True
    # Hand right at nose/mouth (drinking/scratching) must be rejected
    assert is_upward_forearm(s_pt, e_pt, (0.46, 0.37), torso_h=0.20, nose_pt=(0.45, 0.36)) is False
    # Horizontal forearm must be rejected
    assert is_upward_forearm(s_pt, e_pt, (0.72, 0.62), torso_h=0.20) is False

    # 2) Circular swirl (CW and CCW) -> True; jitter or vertical swipe -> False
    cw = [(i * 0.05, 500 + 30 * np.cos(i * 0.35), 300 + 30 * np.sin(i * 0.35), 40.0) for i in range(18)]
    ccw = [(i * 0.05, 500 + 30 * np.cos(-i * 0.35), 300 + 30 * np.sin(-i * 0.35), 40.0) for i in range(18)]
    jitter = [(i * 0.05, 500 + (i % 2) * 1.5, 300 - (i % 2) * 1.5, 40.0) for i in range(18)]
    vertical_swipe = [(i * 0.05, 500.0, 350.0 - i * 8.0, 40.0) for i in range(18)]
    assert detect_swirl(cw) is True
    assert detect_swirl(ccw) is True
    assert detect_swirl(jitter) is False
    assert detect_swirl(vertical_swipe) is False

    # 3) Overhead aiming magnet prefers fan.* when pointing up toward overlapping fan + light
    eng = SpatialVisionEngine()
    fan_z = DeviceZone.from_rect("fan.living_room_ceiling_fan", "Ceiling Fan", 0.45, 0.12, 0.58, 0.25)
    light_z = DeviceZone.from_rect("light.ceiling_fan", "Fan Light", 0.49, 0.19, 0.55, 0.27)
    aimed = eng._aim_overhead((0.52, 0.55), 0.0, -1.0, [light_z, fan_z])
    assert aimed is not None and aimed[0] == "fan.living_room_ceiling_fan"

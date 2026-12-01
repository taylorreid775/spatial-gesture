"""FastAPI server for Spatial Gesture Studio (Milestone 1)."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .camera import CameraStream
from .ha_client import HomeAssistantClient
from .vision import DeviceZone, SpatialVisionEngine, auto_calibrate_cover, auto_calibrate_light

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ZONES_PATH = BASE_DIR / "zones.json"
CLIPS_DIR = BASE_DIR / "data" / "clips"
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"

camera = CameraStream(os.getenv("CAMERA_SOURCE", "0"))
ha_client = HomeAssistantClient()
vision = SpatialVisionEngine()
_main_loop: asyncio.AbstractEventLoop | None = None


def load_zones() -> None:
    if ZONES_PATH.exists():
        raw = json.loads(ZONES_PATH.read_text())
        loaded: list[DeviceZone] = []
        for item in raw:
            if "points" in item:
                loaded.append(DeviceZone(**item))
            elif "x1" in item:
                loaded.append(
                    DeviceZone.from_rect(
                        item["entity_id"],
                        item["name"],
                        item["x1"],
                        item["y1"],
                        item["x2"],
                        item["y2"],
                        item.get("source", "manual"),
                    )
                )
        vision.zones = loaded


def save_zones() -> None:
    ZONES_PATH.write_text(json.dumps([asdict(z) for z in vision.zones], indent=2))


_cached_levels: dict[str, int] = {}


def _get_cached_level(entity_id: str) -> int:
    return _cached_levels.get(entity_id, 50)


async def _auto_save_event_clip(entity_id: str, action: str, event_time: float) -> None:
    """Wait 3s after a gesture action, then save [event-3s .. event+3s] landmarks automatically."""
    await asyncio.sleep(3.0)
    frames = [f for f in list(vision.landmark_buffer) if f["t"] >= event_time - 3.0]
    if not frames:
        return
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    safe_ent = "".join(c if c.isalnum() or c in "-_" else "_" for c in entity_id)
    fname = f"auto_{action}_{safe_ent}_{int(event_time * 1000)}.json"
    (CLIPS_DIR / fname).write_text(
        json.dumps(
            {"label": f"auto_{action}", "entity_id": entity_id, "event_time": event_time, "frame_count": len(frames), "frames": frames},
            indent=2,
        )
    )


def _on_gesture_action(entity_id: str, action: str, value: int | None = None) -> None:
    if _main_loop is None:
        return
    if action == "set_level" and value is not None:
        _cached_levels[entity_id] = value
        asyncio.run_coroutine_threadsafe(ha_client.set_level(entity_id, value), _main_loop)
    else:
        if action == "turn_on":
            _cached_levels[entity_id] = 100
        elif action == "turn_off":
            _cached_levels[entity_id] = 0
        asyncio.run_coroutine_threadsafe(ha_client.call_service(entity_id, action), _main_loop)
        asyncio.run_coroutine_threadsafe(_auto_save_event_clip(entity_id, action, time.time()), _main_loop)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    load_zones()
    camera.start()
    # Sync initial device levels from Home Assistant so wind-up protection knows open vs closed!
    try:
        for d in await ha_client.list_devices():
            eid = d["entity_id"]
            st = d.get("state", "")
            if st in {"open", "on"}:
                _cached_levels[eid] = 100
            elif st in {"closed", "off"}:
                _cached_levels[eid] = 0
    except Exception:
        pass
    yield
    camera.stop()


app = FastAPI(title="Spatial Gesture Studio", lifespan=lifespan)


class ZonePayload(BaseModel):
    entity_id: str
    name: str
    points: list[list[float]]
    source: str = "manual"


class CameraSourcePayload(BaseModel):
    source: str


def _placeholder_frame(message: str) -> np.ndarray:
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:] = (24, 24, 30)
    cv2.putText(img, message, (48, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 215), 2, cv2.LINE_AA)
    return img


def _mjpeg_generator():
    while True:
        t0 = time.monotonic()
        frame = camera.get_frame()
        if frame is None:
            frame = _placeholder_frame(camera.last_error or "Waiting for camera frame...")
        else:
            frame = vision.process_frame(frame, on_action=_on_gesture_action, get_level=_get_cached_level)

        # Cap MJPEG stream width to 1280px so 4K cameras don't saturate CPU/browser
        fh, fw = frame.shape[:2]
        if fw > 1280:
            scale = 1280.0 / fw
            frame = cv2.resize(frame, (1280, int(fh * scale)))

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
        # Cap stream loop to ~20 FPS to prevent 100% CPU spin on fanless laptops
        elapsed = time.monotonic() - t0
        if elapsed < 0.05:
            time.sleep(0.05 - elapsed)


@app.get("/")
async def index():
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/stream")
async def video_stream():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return {
        "camera_source": camera.source,
        "camera_error": camera.last_error,
        "ha_demo_mode": ha_client.is_demo,
        "vision": vision.status,
    }


@app.get("/api/zones")
async def get_zones() -> list[dict[str, Any]]:
    return [asdict(z) for z in vision.zones]


@app.post("/api/zones")
async def save_all_zones(zones: list[ZonePayload]) -> list[dict[str, Any]]:
    vision.zones = [DeviceZone(**z.model_dump()) for z in zones]
    save_zones()
    return [asdict(z) for z in vision.zones]


@app.get("/api/ha/devices")
async def get_ha_devices() -> dict[str, Any]:
    devices = await ha_client.list_devices()
    for d in devices:
        eid = d["entity_id"]
        st = d.get("state", "")
        if st in {"open", "on"}:
            _cached_levels[eid] = 100
        elif st in {"closed", "off"}:
            _cached_levels[eid] = 0
    return {"demo_mode": ha_client.is_demo, "devices": devices}


@app.post("/api/calibrate/{entity_id}")
async def calibrate_device(entity_id: str, name: str = "") -> dict[str, Any]:
    if entity_id.startswith("cover."):
        zone = await auto_calibrate_cover(
            camera.get_frame,
            ha_client.get_state_info,
            ha_client.set_cover_position,
            ha_client.call_service,
            entity_id,
            name or entity_id,
        )
    else:
        zone = await auto_calibrate_light(
            camera.get_frame,
            ha_client.call_service,
            entity_id,
            name or entity_id,
        )
    if zone is None:
        raise HTTPException(status_code=400, detail="Calibration failed: no camera frames available.")

    vision.zones = [z for z in vision.zones if z.entity_id != entity_id] + [zone]
    save_zones()
    return asdict(zone)


@app.post("/api/camera/source")
async def set_camera_source(payload: CameraSourcePayload) -> dict[str, Any]:
    camera.start(payload.source.strip())
    vision.room_z_map = None  # Recompute 3D depth map on first frame from new camera!
    return {"source": camera.source, "error": camera.last_error}


@app.post("/api/depth/refresh")
async def refresh_room_depth() -> dict[str, Any]:
    frame = camera.get_frame()
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available.")
    vision.update_room_depth(frame)
    return {"depth_ready": True}


class ClipPayload(BaseModel):
    label: str


@app.post("/api/clips/save")
async def save_landmark_clip(payload: ClipPayload) -> dict[str, Any]:
    """Save the last 2.5s of 2D + 3D pose_world_landmarks to JSON for scikit-learn training."""
    frames = list(vision.landmark_buffer)
    if not frames:
        raise HTTPException(status_code=400, detail="No pose frames buffered yet.")
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in payload.label.strip())
    fname = f"{safe_label}_{int(time.time() * 1000)}.json"
    out_path = CLIPS_DIR / fname
    out_path.write_text(json.dumps({"label": safe_label, "frame_count": len(frames), "frames": frames}, indent=2))
    total = len(list(CLIPS_DIR.glob("*.json")))
    return {"saved": fname, "frames": len(frames), "total_clips": total}


@app.get("/api/clips/count")
async def get_clip_count() -> dict[str, int]:
    if not CLIPS_DIR.exists():
        return {"total_clips": 0}
    return {"total_clips": len(list(CLIPS_DIR.glob("*.json")))}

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
from .trainer import train_gesture_classifier
from .vision import CLF_PATH, DeviceZone, SpatialVisionEngine, auto_calibrate_cover, auto_calibrate_light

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
            room_z_map=vision.room_z_map,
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
        return {"total_clips": 0, "verified_clips": 0}
    files = list(CLIPS_DIR.glob("*.json"))
    verified = sum(1 for p in files if not p.name.startswith("auto_"))
    return {"total_clips": len(files), "verified_clips": verified}


def _resolve_clip_path(filename: str) -> Path:
    if Path(filename).name != filename or not filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Invalid clip filename.")
    target = CLIPS_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Clip not found.")
    return target


@app.get("/api/clips")
async def list_clips() -> dict[str, Any]:
    if not CLIPS_DIR.exists():
        return {"clips": [], "total_clips": 0, "verified_clips": 0}
    items: list[dict[str, Any]] = []
    for p in sorted(CLIPS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            raw = json.loads(p.read_text())
        except Exception:
            continue
        items.append(
            {
                "filename": p.name,
                "label": raw.get("label", p.stem),
                "verified": not p.name.startswith("auto_"),
                "frame_count": int(raw.get("frame_count") or len(raw.get("frames", []))),
                "entity_id": raw.get("entity_id"),
                "mtime": round(p.stat().st_mtime, 2),
            }
        )
    verified = sum(1 for c in items if c["verified"])
    return {"clips": items, "total_clips": len(items), "verified_clips": verified}


@app.get("/api/clips/{filename}")
async def get_clip_detail(filename: str) -> dict[str, Any]:
    target = _resolve_clip_path(filename)
    data = json.loads(target.read_text())
    data["filename"] = target.name
    data["verified"] = not target.name.startswith("auto_")
    return data


@app.post("/api/clips/{filename}/label")
async def relabel_clip(filename: str, payload: ClipPayload) -> dict[str, Any]:
    target = _resolve_clip_path(filename)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in payload.label.strip())
    if not safe_label:
        raise HTTPException(status_code=400, detail="Label cannot be empty.")

    data = json.loads(target.read_text())
    data["label"] = safe_label
    data["verified"] = True

    tail = target.stem.split("_")[-1]
    suffix_ts = tail if tail.isdigit() else str(int(time.time() * 1000))
    new_name = f"verified_{safe_label}_{suffix_ts}.json"
    new_path = CLIPS_DIR / new_name
    counter = 1
    while new_path.exists() and new_path != target:
        new_name = f"verified_{safe_label}_{suffix_ts}_{counter}.json"
        new_path = CLIPS_DIR / new_name
        counter += 1

    new_path.write_text(json.dumps(data, indent=2))
    if new_path != target and target.exists():
        target.unlink()

    return {"filename": new_name, "label": safe_label, "verified": True}


@app.delete("/api/clips/{filename}")
async def delete_clip(filename: str) -> dict[str, Any]:
    target = _resolve_clip_path(filename)
    target.unlink()
    return {"deleted": filename}


@app.post("/api/model/train")
async def train_model_endpoint(include_auto: bool = False) -> dict[str, Any]:
    res = train_gesture_classifier(CLIPS_DIR, CLF_PATH, include_auto=include_auto)
    if res.get("ok"):
        vision.reload_gesture_model()
    return res


@app.get("/api/camera/presets")
async def list_camera_presets() -> dict[str, list[dict[str, str]]]:
    presets: list[dict[str, str]] = [
        {"label": "Webcam (0)", "source": "0"},
        {"label": "Webcam / Continuity (1)", "source": "1"},
    ]
    fix_dir = BASE_DIR / "data" / "fixtures"
    if fix_dir.exists():
        for p in sorted(fix_dir.glob("*.jpg")):
            presets.append({"label": f"Fixture: {p.name}", "source": str(p)})
    dl_dir = Path.home() / "Downloads"
    if dl_dir.exists():
        for p in sorted(dl_dir.glob("Screen Recording 2026-12-01*.mov")):
            presets.append({"label": f"Replay: {p.name}", "source": str(p)})
    return {"presets": presets}

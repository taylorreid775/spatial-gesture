# Spatial Gesture Studio

Point-and-control spatial smart home automation ("Tony Stark" UX) powered by MediaPipe hand tracking, Magic Auto-Calibration, and a Robot-Vacuum-style interactive Zone Editor.

## Features (Milestone 1)

- **Live Hand-Ray Tracking:** Detects index-finger pointing vectors and pinch-to-toggle gestures with a 400ms wake-hold to prevent false triggers.
- **Magic Auto-Calibration:** Pulses a Home Assistant light (`ON -> OFF -> ON -> OFF`) and isolates the core brightness-delta cluster to automatically draw a device bounding box.
- **Interactive Zone Editor:** Drag, resize, delete, or manually draw device zones directly over the live camera feed.
- **Zero-Hardware Prototype Ready:** Works with your Mac webcam, an old smartphone (RTSP/MJPEG), and Home Assistant (or Demo Mode without a token).

## Quick Start (with `uv`)

```bash
uv sync
cp .env.example .env  # Optional: add your HA_URL and HA_TOKEN
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser.

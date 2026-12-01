"""Home Assistant REST client with Demo Mode fallback when HA_TOKEN is unset."""

import os
from typing import Any

import httpx


DEMO_DEVICES = [
    {"entity_id": "light.living_room_corner_lamp", "name": "Corner Lamp", "domain": "light", "area": "Living Room", "state": "off"},
    {"entity_id": "cover.living_room_main_blind", "name": "Main Blind", "domain": "cover", "area": "Living Room", "state": "open"},
    {"entity_id": "cover.living_room_end_blind", "name": "End Blind", "domain": "cover", "area": "Living Room", "state": "open"},
    {"entity_id": "fan.living_room_ceiling_fan", "name": "Ceiling Fan", "domain": "fan", "area": "Living Room", "state": "off"},
]


class HomeAssistantClient:
    """Async Home Assistant API wrapper with automatic demo fallback."""

    def __init__(self) -> None:
        self.base_url = os.getenv("HA_URL", "http://192.168.2.253:8123").rstrip("/")
        self.token = os.getenv("HA_TOKEN", "").strip()
        self._demo_states: dict[str, str] = {d["entity_id"]: d["state"] for d in DEMO_DEVICES}

    @property
    def is_demo(self) -> bool:
        return not bool(self.token)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    async def list_devices(self) -> list[dict[str, Any]]:
        if self.is_demo:
            return [
                {**d, "state": self._demo_states.get(d["entity_id"], d["state"])}
                for d in DEMO_DEVICES
            ]

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.base_url}/api/states", headers=self._headers())
            resp.raise_for_status()
            states = resp.json()

        devices: list[dict[str, Any]] = []
        for item in states:
            eid = item.get("entity_id", "")
            domain = eid.split(".")[0] if "." in eid else ""
            if domain not in {"light", "cover", "fan", "switch"}:
                continue
            # Skip noisy utility switches (AdGuard, Echo Do Not Disturb, etc.)
            if domain == "switch" and any(k in eid for k in ("adguard", "echo_dot", "do_not_disturb", "repeat", "shuffle")):
                continue
            attrs = item.get("attributes", {})
            devices.append({
                "entity_id": eid,
                "name": attrs.get("friendly_name", eid),
                "domain": domain,
                "area": attrs.get("area_id", "Room"),
                "state": item.get("state", "unknown"),
            })
        devices.sort(key=lambda d: (d["domain"], d["name"]))
        return devices

    async def get_state_info(self, entity_id: str) -> dict[str, Any]:
        if self.is_demo:
            return {"state": self._demo_states.get(entity_id, "off"), "position": None}
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.base_url}/api/states/{entity_id}", headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
            return {
                "state": data.get("state", "unknown"),
                "position": data.get("attributes", {}).get("current_position"),
            }

    async def get_level(self, entity_id: str) -> int:
        """Return current cover position (0-100) or light brightness_pct (0-100)."""
        if self.is_demo:
            st = self._demo_states.get(entity_id, "off")
            return 100 if st in {"on", "open"} else 0
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.base_url}/api/states/{entity_id}", headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        attrs = data.get("attributes", {})
        if entity_id.startswith("cover."):
            pos = attrs.get("current_position")
            if pos is not None:
                return int(pos)
            return 100 if data.get("state") == "open" else 0
        if entity_id.startswith("light."):
            bri = attrs.get("brightness")
            if bri is not None:
                return max(0, min(100, round(int(bri) * 100 / 255)))
            return 100 if data.get("state") == "on" else 0
        return 100 if data.get("state") == "on" else 0

    async def set_level(self, entity_id: str, level_pct: int) -> dict[str, Any]:
        """Set cover position (0-100) or light brightness_pct (0-100)."""
        level_pct = max(0, min(100, int(level_pct)))
        if self.is_demo:
            if entity_id.startswith("cover."):
                self._demo_states[entity_id] = "open" if level_pct > 0 else "closed"
            else:
                self._demo_states[entity_id] = "on" if level_pct > 0 else "off"
            return {"demo": True, "entity_id": entity_id, "level": level_pct}

        domain = entity_id.split(".")[0]
        if domain == "cover":
            if level_pct >= 98:
                return await self.call_service(entity_id, "turn_on")
            if level_pct <= 2:
                return await self.call_service(entity_id, "turn_off")
            return await self.set_cover_position(entity_id, level_pct)

        if domain == "light":
            if level_pct <= 2:
                return await self.call_service(entity_id, "turn_off")
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    f"{self.base_url}/api/services/light/turn_on",
                    headers=self._headers(),
                    json={"entity_id": entity_id, "brightness_pct": level_pct},
                )
                resp.raise_for_status()
                return {"demo": False, "entity_id": entity_id, "brightness_pct": level_pct}

        return await self.call_service(entity_id, "turn_on" if level_pct > 50 else "turn_off")

    async def set_cover_position(self, entity_id: str, position: int) -> dict[str, Any]:
        if self.is_demo:
            return {"demo": True, "entity_id": entity_id, "position": position}
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/services/cover/set_cover_position",
                headers=self._headers(),
                json={"entity_id": entity_id, "position": position},
            )
            resp.raise_for_status()
            return {"demo": False, "entity_id": entity_id, "position": position}

    async def call_service(self, entity_id: str, action: str) -> dict[str, Any]:
        """Execute turn_on, turn_off, or toggle on an entity."""
        if self.is_demo:
            cur = self._demo_states.get(entity_id, "off")
            if action == "toggle":
                nxt = "off" if cur in {"on", "open"} else ("open" if entity_id.startswith("cover.") else "on")
            elif action in {"turn_on", "open_cover"}:
                nxt = "open" if entity_id.startswith("cover.") else "on"
            else:
                nxt = "closed" if entity_id.startswith("cover.") else "off"
            self._demo_states[entity_id] = nxt
            return {"demo": True, "entity_id": entity_id, "state": nxt}

        domain = entity_id.split(".")[0]
        service = action
        if domain == "cover":
            if action == "turn_on":
                service = "open_cover"
            elif action == "turn_off":
                service = "close_cover"
            elif action in {"stop", "stop_cover"}:
                service = "stop_cover"
            elif action == "toggle":
                service = "toggle"

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/services/{domain}/{service}",
                headers=self._headers(),
                json={"entity_id": entity_id},
            )
            resp.raise_for_status()
            return {"demo": False, "entity_id": entity_id, "service": f"{domain}.{service}"}

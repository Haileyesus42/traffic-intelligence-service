"""Shared test payload builders."""

from __future__ import annotations

from typing import Any


def camera_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": "North Gate Main",
        "description": "Primary north-bound camera",
        "junction": "Bealegziaber Junction",
        "latitude": 11.5936,
        "longitude": 37.3908,
        "rtsp_main_url": "rtsp://cameras.example.test:554/main",
        "rtsp_sub_url": "rtsp://cameras.example.test:554/sub",
        "manufacturer": "Acme CCTV",
        "model": "AX-9000",
        "resolution": "1920x1080",
        "frame_rate": 25,
        "codec": "H.265",
        "installation_date": "2026-12-01",
        "status": "active",
    }
    payload.update(overrides)
    return payload

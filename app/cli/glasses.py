"""Terminal simulator for the Mock Meta Glasses Toolkit.

Connects a simulated device, requests camera permission, captures a frame,
transmits it (in-process or over HTTP), prints the answer, then disconnects.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from app.config import ConfigurationError, get_settings
from app.vision.errors import VisionError
from app.vision.factory import build_engine
from app.wearables.camera import MockCamera
from app.wearables.errors import WearableError
from app.wearables.mock_device import MockGlassesDevice
from app.wearables.models import Permission
from app.wearables.session import GlassesSession
from app.wearables.transport import FrameTransport, HttpVisionTransport, InMemoryVisionTransport


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umojee-glasses",
        description="Simulate Meta glasses capture and send a frame to the Vision Assistant.",
    )
    parser.add_argument(
        "--image",
        action="append",
        dest="images",
        help="Image to use as the mock camera frame (repeatable).",
    )
    parser.add_argument(
        "--question",
        default="What is this place?",
        help="Question to send with the frame.",
    )
    parser.add_argument(
        "--context",
        help="Optional explicit location/context override.",
    )
    parser.add_argument(
        "--api-url",
        help="POST to a running vision API (e.g. http://127.0.0.1:8001/api/v1/vision/analyze) instead of running in-process.",
    )
    parser.add_argument(
        "--deny-camera",
        action="store_true",
        help="Simulate the user denying the camera permission.",
    )
    return parser


def _build_transport(args: argparse.Namespace) -> FrameTransport:
    if args.api_url:
        return HttpVisionTransport(args.api_url)
    return InMemoryVisionTransport(build_engine(get_settings()))


def main(
    argv: Sequence[str] | None = None,
    *,
    device: MockGlassesDevice | None = None,
    transport: FrameTransport | None = None,
) -> int:
    args = build_parser().parse_args(argv)

    if device is None:
        try:
            camera = (
                MockCamera(image_paths=args.images)
                if args.images
                else MockCamera()
            )
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        device = MockGlassesDevice(
            camera=camera,
            auto_grant_permissions=not args.deny_camera,
        )

    if transport is None:
        try:
            transport = _build_transport(args)
        except (ConfigurationError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    session = GlassesSession(device, transport)
    try:
        status = session.start()
    except WearableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Connected: {device.info.device_id} ({device.info.model})")
    print(
        "Status: "
        f"battery={status.battery_percent}% "
        f"storage={status.storage_free_mb:.1f}MB "
        f"temp={status.temperature_c:.1f}C "
        f"wearing={status.is_wearing}"
    )
    print(f"Camera permission: {status.permissions.get(Permission.CAMERA)}")

    try:
        result = session.ask(args.question, context=args.context)
    except (WearableError, VisionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        session.close()

    metadata = result.frame_metadata
    print(
        f"Captured: {metadata.format} {metadata.width}x{metadata.height} "
        f"({metadata.size_bytes} bytes)"
    )
    print(f"Answer:\n{result.vision_result.answer}")
    print(f"Model: {result.vision_result.model}")
    print(f"Latency: {result.vision_result.latency_ms} ms")
    print("Device disconnected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

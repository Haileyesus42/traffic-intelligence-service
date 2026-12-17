"""Terminal interface for the Umojee Vision Assistant.

The CLI uses the same VisionEngine as the web API; only the input/output
acquisition differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from app.config import get_settings
from app.location import IpLocationResolver, build_location_resolver
from app.vision.factory import build_engine
from app.vision.engine import VisionEngine
from app.vision.errors import VisionError

_UNSET = object()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="umojee-vision",
        description="Ask a question about an image from the terminal.",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to a JPEG, PNG or WebP image.",
    )
    parser.add_argument(
        "--question",
        help="Question about the image. Prompted interactively when omitted.",
    )
    parser.add_argument(
        "--context",
        help="Optional precise location/context override (for developer testing).",
    )
    parser.add_argument(
        "--no-location",
        action="store_true",
        help="Do not infer approximate location from the machine's public IP.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full structured result as JSON.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    engine: VisionEngine | None = None,
    location_resolver: IpLocationResolver | None | object = _UNSET,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    vision_engine = engine or build_engine(settings)

    image_path = Path(args.image).expanduser()
    if not image_path.exists():
        print(f"Error: image not found: {image_path}", file=sys.stderr)
        return 2
    if not image_path.is_file():
        print(f"Error: not a regular file: {image_path}", file=sys.stderr)
        return 2
    if image_path.stat().st_size > settings.max_image_bytes:
        print(
            f"Error: image exceeds the {settings.max_image_bytes} byte upload limit.",
            file=sys.stderr,
        )
        return 1

    question = args.question
    if question is None:
        try:
            question = input("Question: ")
        except (EOFError, KeyboardInterrupt):
            print("\nError: no question provided.", file=sys.stderr)
            return 1

    resolved_context = (
        args.context.strip() if isinstance(args.context, str) and args.context.strip() else None
    )
    if resolved_context is None and not args.no_location:
        resolver = (
            build_location_resolver(settings)
            if location_resolver is _UNSET
            else location_resolver
        )
        if resolver is not None:
            resolved_context = resolver.resolve_for_client(
                None,
                allow_server_fallback=settings.ip_location_fallback_to_server,
            )

    try:
        result = vision_engine.analyze(
            image_path.read_bytes(),
            question,
            context=resolved_context,
        )
    except VisionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: could not read the image: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print()
        print("Answer:")
        print(result.answer)
        print()
        if result.context_used:
            print(f"Context: {result.context_used}")
        print(f"Model: {result.model}")
        print(f"Latency: {result.latency_ms} ms")
        print(
            "Image: "
            f"{result.image.format} {result.image.width}x{result.image.height} "
            f"({result.image.size_bytes} bytes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

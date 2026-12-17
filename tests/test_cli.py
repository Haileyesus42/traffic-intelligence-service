"""Tests for the terminal interface (VisionEngine is faked)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from app.cli.main import main
from app.vision.errors import ProviderTimeoutError
from app.vision.models import ImageMetadata, VisionResult


def write_png(path: Path, size: tuple[int, int] = (16, 12)) -> Path:
    buffer = BytesIO()
    Image.new("RGB", size, (100, 150, 200)).save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return path


class FakeEngine:
    def __init__(self, *, result: VisionResult | None = None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def analyze(
        self,
        image: bytes,
        question: str,
        context: str | None = None,
    ) -> VisionResult:
        self.calls.append(
            {"image": image, "question": question, "context": context}
        )
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def sample_result() -> VisionResult:
    return VisionResult(
        answer="A blue rectangle.",
        model="fake-vision-model",
        latency_ms=42,
        image=ImageMetadata(
            format="PNG",
            width=16,
            height=12,
            size_bytes=123,
        ),
    )


def test_valid_image_and_question_prints_answer(tmp_path: Path, capsys) -> None:
    image_path = write_png(tmp_path / "photo.png")
    engine = FakeEngine(result=sample_result())

    exit_code = main(
        ["--image", str(image_path), "--question", "What is this?"],
        engine=engine,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "A blue rectangle." in captured.out
    assert "fake-vision-model" in captured.out
    assert "42 ms" in captured.out
    assert engine.calls[0]["question"] == "What is this?"
    assert engine.calls[0]["image"].startswith(b"\x89PNG")


def test_json_flag_prints_structured_result(tmp_path: Path, capsys) -> None:
    image_path = write_png(tmp_path / "photo.png")
    engine = FakeEngine(result=sample_result())

    exit_code = main(
        ["--image", str(image_path), "--question", "What is this?", "--json"],
        engine=engine,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["answer"] == "A blue rectangle."
    assert payload["image"]["format"] == "PNG"


def test_missing_image_path_returns_error(tmp_path: Path, capsys) -> None:
    engine = FakeEngine(result=sample_result())

    exit_code = main(
        ["--image", str(tmp_path / "does-not-exist.png"), "--question", "What?"],
        engine=engine,
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "image not found" in captured.err
    assert engine.calls == []


def test_engine_failure_is_reported_gracefully(tmp_path: Path, capsys) -> None:
    image_path = write_png(tmp_path / "photo.png")
    engine = FakeEngine(error=ProviderTimeoutError("The vision provider timed out."))

    exit_code = main(
        ["--image", str(image_path), "--question", "What is this?"],
        engine=engine,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "timed out" in captured.err
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err


def test_question_is_prompted_when_omitted(tmp_path: Path, capsys, monkeypatch) -> None:
    image_path = write_png(tmp_path / "photo.png")
    engine = FakeEngine(result=sample_result())
    monkeypatch.setattr("builtins.input", lambda _prompt: "Describe the image.")

    exit_code = main(["--image", str(image_path)], engine=engine)

    assert exit_code == 0
    assert engine.calls[0]["question"] == "Describe the image."


def test_context_flag_is_forwarded(tmp_path: Path) -> None:
    image_path = write_png(tmp_path / "photo.png")
    engine = FakeEngine(result=sample_result())

    exit_code = main(
        [
            "--image",
            str(image_path),
            "--question",
            "What is this place?",
            "--context",
            "Near Bahir Dar, Ethiopia",
        ],
        engine=engine,
    )

    assert exit_code == 0
    assert engine.calls[0]["context"] == "Near Bahir Dar, Ethiopia"

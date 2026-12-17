"""Provider boundary for the VisionEngine.

A provider turns a processed image plus a question into a model answer. The
rest of the application only depends on this small interface, so a different
vision provider can be added later without changing the engine, API or CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ModelAnswer:
    """The model's answer and the identifier of the model that produced it."""

    answer: str
    model: str


@runtime_checkable
class ModelClient(Protocol):
    """Minimal contract implemented by every vision provider."""

    @property
    def model(self) -> str:
        """Identifier of the configured model."""
        ...

    def analyze(
        self,
        *,
        image_data_url: str,
        question: str,
        context: str | None = None,
    ) -> ModelAnswer:
        """Answer ``question`` about the image in ``image_data_url``.

        ``context`` is optional user-supplied grounding (for example a
        location). Implementations must translate provider-specific failures
        into the domain errors in :mod:`app.vision.errors`.
        """
        ...

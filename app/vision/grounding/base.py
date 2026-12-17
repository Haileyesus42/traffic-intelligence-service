"""Optional visual-grounding provider contract.

A grounding provider looks at the processed image and returns external
evidence (for example landmark candidates). It is not the final answer
generator; the vision model still produces the answer.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class VisualGroundingProvider(Protocol):
    def ground(self, *, image_bytes: bytes, media_type: str) -> str | None:
        """Return a short grounding context, or None when unavailable.

        Implementations must be non-fatal: provider failures should return
        None rather than breaking the vision request.
        """
        ...

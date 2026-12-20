"""Base class: ``test(pixels, image)`` decides whether a component is kept."""

from __future__ import annotations

from abc import ABC, abstractmethod


class MultiAttribute(ABC):
    @abstractmethod
    def test(self, pixels, img) -> bool:
        """Whether the flat zone `pixels` (a list of Point) in `img` passes."""

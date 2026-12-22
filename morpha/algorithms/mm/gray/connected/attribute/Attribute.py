"""The predicate interface every attribute filter implements: given a flat
zone's pixel list and the image it came from, decide whether the zone
passes (``True``, kept) or fails (``False``, pruned) -- used by the
max-tree attribute-opening/closing family in ``mm/gray/connected``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ......GlobalException import GlobalException


class Attribute(ABC):
    @abstractmethod
    def test(self, pixels, img) -> bool:
        """Whether the flat zone `pixels` (a list of Point) in `img` passes."""

    @staticmethod
    def _requireGray(img) -> None:
        """A grey-level attribute would misread the interleaved channels of a colour image."""
        if img.getCDim() != 1:
            raise GlobalException(
                "This attribute needs a grayscale image; use a Multi attribute for colour"
            )

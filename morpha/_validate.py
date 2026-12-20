"""Input checks shared by several algorithms."""

from __future__ import annotations

import numpy as np

from .GlobalException import GlobalException
from .Image import Image


def requireLabels(img: Image) -> None:
    """Raise unless ``img`` can be read as integer labels."""
    if not hasattr(img, "getIntArray"):
        raise GlobalException(f"Expected a label image (IntegerImage), got {type(img).__name__}")


def requireQuantisedHSY(colors: np.ndarray, bins: int, source: str) -> None:
    """Raise unless every colour index of a quantised HSY image falls in one of ``bins``."""
    if np.any((colors < 0) | (colors >= bins)):
        raise GlobalException(f"Expected a quantised HSY image, as {source} returns")

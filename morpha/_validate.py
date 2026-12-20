"""Input checks shared by several algorithms."""

from __future__ import annotations

import numpy as np

from .GlobalException import GlobalException
from .Image import Image


def requireLabels(img: Image) -> None:
    """Raise unless ``img`` can be read as integer labels."""
    if not hasattr(img, "getIntArray"):
        raise GlobalException(f"Expected a label image (IntegerImage), got {type(img).__name__}")


def requireQuantisedHSY(pixels: np.ndarray, levels: tuple[int, int, int], source: str) -> None:
    """Raise unless each channel of ``[y][x][c]`` pixels is below its number of levels."""
    if np.any((pixels < 0) | (pixels >= np.asarray(levels))):
        hue, sat, lum = levels
        raise GlobalException(
            f"Expected a quantised HSY image ({hue} x {sat} x {lum} levels), as {source} returns"
        )


def requireSEGrid(se: object, img: Image) -> None:
    """Raise unless ``se`` holds one structuring element per pixel, indexed ``se[x][y]``."""
    xdim, ydim = img.getXDim(), img.getYDim()
    if not (
        isinstance(se, list)
        and len(se) == xdim
        and all(isinstance(column, list) and len(column) == ydim for column in se)
    ):
        raise GlobalException("Expected one structuring element per pixel, as ComputeSEs returns")


def requireSameDimensions(img: Image, other: Image) -> None:
    """Raise unless both images have the same width, height and number of channels."""
    if not img.hasSameDimensionsAs(other):
        raise GlobalException("The arguments must be of the same dimensions!")


def requireAtLeast(name: str, value: int, minimum: int) -> None:
    """Raise unless ``value >= minimum``."""
    if value < minimum:
        raise GlobalException(f"{name} must be at least {minimum}, got {value}")

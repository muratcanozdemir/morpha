"""Input checks shared by several algorithms."""

from __future__ import annotations

from typing import cast

import numpy as np

from .GlobalException import GlobalException
from .Image import Image
from .IntegerImage import IntegerImage
from ._numerics import round_half_up_arr


def requireLabels(img: Image) -> IntegerImage:
    """``img``, raising unless it is a single-channel ``IntegerImage``."""
    if not isinstance(img, IntegerImage) or img.getCDim() != 1:
        raise GlobalException(
            f"Expected a single-channel label image (IntegerImage), got {type(img).__name__} "
            f"with {img.getCDim()} channel(s)"
        )
    return img


def requireByteRange(img: Image) -> None:
    """Raise unless every pixel of ``img`` reads as a byte, from 0 to 255."""
    requireNoNaN(img)  # which would read as 0
    values = img.getByteArray()
    if values.size and (values.min() < 0 or values.max() > 255):
        raise GlobalException("Pixel values are outside the byte range ([0, 1] for a DoubleImage)")


def grayLevels(img: Image, levels: int) -> np.ndarray:
    """The pixels as integers from 0 to ``levels - 1``, flat.

    256 levels are the byte view. Other numbers of levels divide [0, 1] evenly, so that
    ``levels=65536`` keeps every value of 16-bit data.
    """
    if not 2 <= levels <= 65536:
        raise GlobalException(f"levels must be from 2 to 65536, got {levels}")
    if levels == 256:
        requireByteRange(img)
        return img.getByteArray()
    requireNoNaN(img)
    values = round_half_up_arr((levels - 1) * img.getDoubleArray())
    if values.size and (values.min() < 0 or values.max() >= levels):
        raise GlobalException("Pixel values are outside [0, 1]")
    return values


def requireNoNaN(*images: Image) -> None:
    """Raise if a pixel is NaN, which no ordering can place."""
    if any(np.isnan(img.getDoubleArray()).any() for img in images):
        raise GlobalException("The image holds NaN values")


def requireFinite(*images: Image) -> None:
    """Raise if a pixel is NaN or infinite, where differences of pixels must be numbers."""
    if not all(np.isfinite(img.getDoubleArray()).all() for img in images):
        raise GlobalException("The image holds NaN or infinite values")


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
        raise GlobalException("The arguments must have the same dimensions")


def neighbourhood(connectivity: int) -> list:
    """The offsets to the 4 or 8 neighbours of a pixel."""
    from .util.Tools import Tools

    if connectivity not in (4, 8):
        raise GlobalException(f"connectivity must be 4 or 8, got {connectivity}")
    return Tools.N[:connectivity]


def requireForeground(img: Image | np.ndarray) -> None:
    """Raise unless some pixel is foreground. Public ``invoke`` methods of the features that
    normalise by the image's content call this; composite features that meet an empty
    intermediate image call ``preprocess`` and keep the NaN for that entry."""
    # ``invoke`` arguments are images by the time it runs: arrays are converted on the way in.
    if not cast(Image, img).getBooleanArray().any():
        raise GlobalException("Empty image: there is no foreground to measure")


def requireAtLeast(name: str, value: float, minimum: float) -> None:
    """Raise unless ``value >= minimum``."""
    if value < minimum:
        raise GlobalException(f"{name} must be at least {minimum}, got {value}")

"""Openings and closings by discs that make a granulometry.

The disc of radius ``r`` is the dilation of ``r`` small elements, alternately the cross and the
square, which gives an octagon. Every disc is therefore open with respect to the smaller ones,
as Maragos (1989) requires; discs drawn by Euclidean distance are not. The elementary steps
are applied one after another, so that this also holds at the border of the image.
"""

from __future__ import annotations

from ...Image import Image
from ...util.se.FlatSE import FlatSE
from ..mm.gray.GDilation import GDilation
from ..mm.gray.GErosion import GErosion


def _steps(radius: int) -> list[FlatSE]:
    return [FlatSE.cross(3) if k % 2 == 0 else FlatSE.square(3) for k in range(radius)]


def _apply(image: Image, radius: int, first, second) -> Image:
    # A disc this large covers the image from every pixel, so a larger one gives the same result.
    steps = _steps(min(radius, 2 * (image.getXDim() + image.getYDim())))
    for se in steps:
        image = first.invoke(image, se)
    for se in reversed(steps):
        image = second.invoke(image, se)
    return image


def discOpening(image: Image, radius: int) -> Image:
    return _apply(image, radius, GErosion, GDilation)


def discClosing(image: Image, radius: int) -> Image:
    return _apply(image, radius, GDilation, GErosion)

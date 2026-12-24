"""A structuring element whose coordinates are real-valued rather than snapped to the pixel grid,
so that the ``mm/gray/floating`` operators interpolate the image bilinearly between its pixels.
"""

from __future__ import annotations

import math

from typing import cast
from ..._typing import UNSET
from ..._numerics import Point2D, det_cos, det_sin, round_half_up

TWO_PI = math.tau


class FloatingFlatSE:
    __slots__ = ("center", "coords")

    def __init__(self):
        self.center: Point2D = UNSET
        self.coords: list[Point2D] = UNSET

    @staticmethod
    def circle(radius: int, perimeter: int) -> "FloatingFlatSE":
        """``perimeter`` points equally spaced on a circle, between pixels, without its centre."""
        se = FloatingFlatSE()
        se.center = Point2D(0.0, 0.0)
        se.coords = cast("list[Point2D]", [None] * perimeter)
        for i in range(perimeter):
            x = -1 * radius * det_sin(TWO_PI * i / perimeter)
            if abs(round_half_up(x) - x) <= 1.0e-8:
                x = float(round_half_up(x))
            y = radius * det_cos(TWO_PI * i / perimeter)
            if abs(round_half_up(y) - y) <= 1.0e-8:
                y = float(round_half_up(y))
            se.coords[i] = Point2D(x, y)
        return se

    def reflection(self) -> "FloatingFlatSE":
        """The element reflected through its centre."""
        se = FloatingFlatSE()
        se.center = Point2D(-self.center.x, -self.center.y)
        se.coords = [Point2D(-p.x, -p.y) for p in self.coords]
        return se

    def getCoords(self):
        """The offsets of the points from the centre."""
        return self.coords

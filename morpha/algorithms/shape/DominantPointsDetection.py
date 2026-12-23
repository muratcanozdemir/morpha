"""Dominant contour points by Ramer-Douglas-Peucker simplification.

References:

- Ramer (1972), https://doi.org/10.1016/S0146-664X(72)80017-0
- Douglas and Peucker (1973), https://doi.org/10.3138/FM57-6770-U75U-7727
"""

from __future__ import annotations

from ..._validate import requireAtLeast
from ..._typing import UNSET
from ...DoubleImage import DoubleImage

import math

import numpy as np

from ..._numerics import Point
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ..mm.binary.BOpening import BOpening
from ..segmentation.Threshold import Threshold
from ._util import boundary


class DominantPointsDetection(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[Point] = UNSET
        self.input: Image = UNSET
        self.epsilon: float = UNSET
        self.inputFields = "input, epsilon"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        requireAtLeast("epsilon", self.epsilon, 0)
        mask = BOpening.invoke(
            Threshold.invoke(self.input, DoubleImage.byteToDouble), FlatSE.square(3)
        )
        contour = boundary(mask)
        if len(contour) < 3:
            self.output = [Point(x, y) for x, y in contour]
            return
        points = np.array(contour, dtype=np.float64)
        # Split the closed curve at the point farthest from the start, then simplify both halves.
        far = int(np.argmax((np.square(points - points[0])).sum(axis=1)))
        closed = np.vstack([points, points[:1]])
        keep = {0, far}
        stack = [(0, far), (far, len(points))]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            chord = closed[b] - closed[a]
            offset = closed[a + 1 : b] - closed[a]
            length = math.sqrt(chord[0] * chord[0] + chord[1] * chord[1])
            if length > 0.0:
                distance = np.abs(chord[0] * offset[:, 1] - chord[1] * offset[:, 0]) / length
            else:
                distance = np.sqrt(offset[:, 0] * offset[:, 0] + offset[:, 1] * offset[:, 1])
            i = int(np.argmax(distance))
            if distance[i] >= self.epsilon:
                split = a + 1 + i
                keep.add(split)
                stack += [(a, split), (split, b)]
        self.output = [Point(*contour[i]) for i in sorted(keep)]

    @staticmethod
    def invoke(img: Image | np.ndarray, epsilon: float) -> list[Point]:
        return DominantPointsDetection().preprocess(img, epsilon)

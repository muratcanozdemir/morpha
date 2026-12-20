"""Regions whose area stays stable across successive (alpha, omega) quasi-flat-zone scales."""

from __future__ import annotations

import numpy as np

from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..flatzones.gray.GrayQFZSoille import GrayQFZSoille
from ..shape.GrayConnectedComponents2 import GrayConnectedComponents2

_SCALE_COUNT = 15
_MIN_AREA = 250
_SUCCESSIVE = 9
_AREA_DIFF = 0.2


class QFZBasedStableRegions(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        self.cdim = self.input.getCDim()
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if self.cdim != 1:
            raise GlobalException("Sorry, only grayscale images for now...")

        scales = [
            GrayQFZSoille.invoke(self.input, i * 10, i * 10) for i in range(1, _SCALE_COUNT + 1)
        ]

        zones = [GrayConnectedComponents2.invoke(s) for s in scales]

        # area[s, x, y] = size of pixel (x, y)'s component at scale s.
        area = np.array(
            [[[len(zone) for zone in column] for column in z] for z in zones], dtype=np.int64
        )

        # Sizes[s] = 1 + how many consecutive scales t = s, s-1, ..., 0 keep
        # relativeAreaDiff(area[s], area[t]) < 0.2.
        sizes = np.empty_like(area)
        for s in range(_SCALE_COUNT - 1, -1, -1):
            alive = np.ones(area.shape[1:], dtype=bool)
            run = np.zeros(area.shape[1:], dtype=np.int64)
            for t in range(s, -1, -1):
                alive &= np.abs(area[s] - area[t]) / area[s] < _AREA_DIFF
                run += alive
            sizes[s] = run

        # First index of the maximum.
        maxIndex = np.argmax(sizes, axis=0)
        m = np.take_along_axis(sizes, maxIndex[None], axis=0)[0]
        maxArea = np.take_along_axis(area, maxIndex[None], axis=0)[0]
        keep = (m >= _SUCCESSIVE) & (maxArea >= _MIN_AREA)

        # Each zone object is shared by all its pixels, so after its first visit it always
        # hits the skip -- visit each one once.
        painted = np.zeros((self.ydim, self.xdim), dtype=bool)
        seen: set[int] = set()
        for x, y in zip(*np.nonzero(keep)):
            zone = zones[maxIndex[x, y]][x][y]
            if id(zone) in seen:
                continue
            seen.add(id(zone))
            if not painted[zone[0].y, zone[0].x]:
                for pt in zone:
                    painted[pt.y, pt.x] = True

        self.output = BooleanImage(self.input, False)
        self.output.setBooleanArray(painted.reshape(-1))

    @staticmethod
    def invoke(image: Image) -> Image:
        return QFZBasedStableRegions().preprocess(image)

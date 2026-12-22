"""Regions whose area stays stable across successive (alpha, omega) quasi-flat-zone scales."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._validate import requireLabels
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image
from ..flatzones.gray.GrayQFZ import GrayQFZ

_SCALE_COUNT = 15
_MIN_AREA = 250
_SUCCESSIVE = 9
_AREA_DIFF = 0.2


class QFZBasedStableRegions(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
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
            raise GlobalException("Only grayscale images are supported")

        # zones[s] = the flat zone of each pixel at scale s; area[s] = that zone's size.
        zones = [
            requireLabels(GrayQFZ.invoke(self.input, i * 10, i * 10))
            .getIntArray()
            .reshape(self.ydim, self.xdim)
            for i in range(1, _SCALE_COUNT + 1)
        ]
        area = np.array([np.bincount(z.ravel())[z] for z in zones], dtype=np.int64)

        # Sizes[s] = how many consecutive scales t = s, s-1, ..., 0 keep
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

        painted = np.zeros((self.ydim, self.xdim), dtype=bool)
        for scale in np.unique(maxIndex[keep]):
            chosen = zones[scale][keep & (maxIndex == scale)]
            painted |= np.isin(zones[scale], chosen)

        self.output = BooleanImage(self.input, False)
        self.output.setBooleanArray(painted.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return QFZBasedStableRegions().preprocess(image)

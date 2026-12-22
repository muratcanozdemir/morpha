"""The 8-connected component containing a seed pixel."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import neighbourhood
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image


class ConnectedComponentFromSeed(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.output: list[Point] = UNSET
        self.input: Image = UNSET
        self.seed: Point = UNSET
        self.xdim = 0
        self.ydim = 0
        self.temp: Image = UNSET
        self.temp2: Image = UNSET
        self.s: list[Point] = UNSET
        self.list2: list[Point] = UNSET
        self.inputFields = "input, seed"
        self.outputFields = "output"

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if not (0 <= self.seed.x < self.xdim and 0 <= self.seed.y < self.ydim):
            raise GlobalException("The seed lies outside the image")

        self.output = []

        self.temp = BooleanImage(self.input, False)
        self.temp.fill(False)

        self.temp2 = BooleanImage(self.input, False)
        self.temp2.fill(False)

        self.s = []

        self.list2 = []

        self.output = (
            self._extractCC(self.seed, self.input)
            if self.input.getXYBoolean(self.seed.x, self.seed.y)
            else []
        )

    def _extractCC(self, r: Point, img: Image) -> list[Point]:
        self.s.clear()
        self.s.append(r)
        self.temp.setXYBoolean(r.x, r.y, True)
        self.list2.append(r)

        pixels: list[Point] = []
        while self.s:
            tmp = self.s.pop()

            x = tmp.x
            y = tmp.y
            pixels.append(tmp)

            self.temp2.setXYBoolean(x, y, True)

            for n in neighbourhood(self.connectivity):
                _x = x + n.x
                _y = y + n.y
                if _x >= 0 and _x < self.xdim and _y >= 0 and _y < self.ydim:
                    if not self.temp.getXYBoolean(_x, _y):
                        q = img.getXYBoolean(_x, _y)
                        if q:
                            t = Point(_x, _y)
                            self.s.append(t)

                            self.temp.setXYBoolean(t.x, t.y, True)
                            self.list2.append(t)

        for t in self.list2:
            self.temp.setXYBoolean(t.x, t.y, False)
        self.list2.clear()

        return pixels

    @staticmethod
    def invoke(img: Image | np.ndarray, seed: Point, connectivity: int = 8) -> list[Point]:
        algorithm = ConnectedComponentFromSeed()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, seed)

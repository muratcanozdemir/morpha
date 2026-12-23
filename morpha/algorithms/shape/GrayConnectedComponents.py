"""8-connected regions of equal value."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ... import _accel
from ..._validate import neighbourhood
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image
from ._components import componentsNative


class GrayConnectedComponents(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.output: list[list[Point]] = UNSET
        self.input: Image = UNSET
        self.xdim = 0
        self.ydim = 0
        self._temp: BooleanImage = UNSET
        self._temp2: BooleanImage = UNSET
        self._stack: list[Point] = []
        self._list2: list[Point] = []
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only single-channel images are supported")
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        if _accel.native is not None:
            native = componentsNative(
                np.array(
                    [self.input.getXYInt(x, y) for y in range(self.ydim) for x in range(self.xdim)]
                ),
                self.xdim,
                self.ydim,
                neighbourhood(self.connectivity),
                None,
            )
            assert native is not None
            self.output = native
            return

        self.output = []

        self._temp = BooleanImage(self.input, False)
        self._temp.fill(False)

        self._temp2 = BooleanImage(self.input, False)
        self._temp2.fill(False)

        self._stack = []

        self._list2 = []
        for y in range(self.ydim):
            for x in range(self.xdim):
                if not self._temp2.getXYBoolean(x, y):
                    cc = self._extractCC(Point(x, y), self.input, self.input.getXYInt(x, y))

                    self.output.append(cc)

    def _extractCC(self, r: Point, img: Image, label: int) -> list[Point]:
        self._stack.clear()
        self._stack.append(r)
        self._temp.setXYBoolean(r.x, r.y, True)
        self._list2.append(r)

        pixels: list[Point] = []
        while self._stack:
            tmp = self._stack.pop()

            x = tmp.x
            y = tmp.y
            pixels.append(tmp)

            self._temp2.setXYBoolean(x, y, True)

            for n in neighbourhood(self.connectivity):
                _x = x + n.x
                _y = y + n.y
                if _x >= 0 and _x < self.xdim and _y >= 0 and _y < self.ydim:
                    if not self._temp.getXYBoolean(_x, _y):
                        if img.getXYInt(_x, _y) == label:
                            t = Point(_x, _y)
                            self._stack.append(t)

                            self._temp.setXYBoolean(t.x, t.y, True)
                            self._list2.append(t)

        for t in self._list2:
            self._temp.setXYBoolean(t.x, t.y, False)
        self._list2.clear()

        return pixels

    @staticmethod
    def invoke(img: Image | np.ndarray, connectivity: int = 8) -> list[list[Point]]:
        algorithm = GrayConnectedComponents()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img)

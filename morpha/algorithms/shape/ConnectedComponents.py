"""8-connected components of the foreground."""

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


class ConnectedComponents(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.output: list[list[Point]] = UNSET
        self.input: Image = UNSET
        self.inputFields = "input"
        self.outputFields = "output"
        self.xdim = 0
        self.ydim = 0
        self._temp: BooleanImage = UNSET
        self._temp2: BooleanImage = UNSET
        self._stack: list[Point] = []
        self._list2: list[Point] = []

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")

        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        if _accel.native is not None:
            native = componentsNative(
                self.input.getBooleanArray(),
                self.xdim,
                self.ydim,
                neighbourhood(self.connectivity),
                0,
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
                if self.input.getXYBoolean(x, y) and not self._temp2.getXYBoolean(x, y):
                    cc = self._extractCC(Point(x, y), self.input)
                    self.output.append(cc)

    def _extractCC(self, r: Point, img: Image) -> list[Point]:
        self._stack.clear()
        self._stack.append(r)
        self._temp.setXYBoolean(r.x, r.y, True)
        self._list2.append(r)

        pixels: list[Point] = []
        while self._stack:
            tmp = self._stack.pop()
            x, y = tmp.x, tmp.y
            pixels.append(tmp)

            self._temp2.setXYBoolean(x, y, True)

            for n in neighbourhood(self.connectivity):
                _x = x + n.x
                _y = y + n.y
                if (
                    0 <= _x < self.xdim
                    and 0 <= _y < self.ydim
                    and not self._temp.getXYBoolean(_x, _y)
                ):
                    if img.getXYBoolean(_x, _y):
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
        algorithm = ConnectedComponents()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img)

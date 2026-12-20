"""Flat zones: 8-connected regions of identical colour."""

from __future__ import annotations

from ...._validate import neighbourhood
from ...._numerics import Point
from ....Algorithm import Algorithm
from ....BooleanImage import BooleanImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage


class ColorFZRGB(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image | None = None
        self.output: IntegerImage | None = None
        self.inputFields = "input"
        self.outputFields = "output"

        self._list2: list = []
        self._stack: list = []
        self.xdim = 0
        self.ydim = 0
        self._temp: BooleanImage | None = None

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        if self.input.getCDim() != 3:
            raise GlobalException("This implementation is only for color images")

        self.output = IntegerImage(self.xdim, self.ydim, 1)
        self.output.fill(0)

        self._temp = BooleanImage(self.xdim, self.ydim, 1)
        self._temp.fill(False)

        label = 1
        for x in range(self.xdim):
            for y in range(self.ydim):
                if self.output.getXYInt(x, y) <= 0:
                    t = Point(x, y)

                    self._createFZ(t, label)
                    label += 1

    def _createFZ(self, r: Point, label: int) -> None:
        self._stack.clear()
        self._stack.append(r)
        self._temp.setXYBoolean(r.x, r.y, True)
        self._list2.append(r)

        while self._stack:
            tmp = self._stack.pop()

            x = tmp.x
            y = tmp.y

            p = self.input.getVXYByte(x, y)
            self.output.setXYInt(x, y, label)

            for n in neighbourhood(self.connectivity):
                _x = x + n.x
                _y = y + n.y
                if 0 <= _x < self.xdim and 0 <= _y < self.ydim:
                    if not self._temp.getXYBoolean(_x, _y):
                        q = self.input.getVXYByte(_x, _y)
                        if q[0] == p[0] and q[1] == p[1] and q[2] == p[2]:
                            t = Point(_x, _y)
                            self._stack.append(t)

                            self._temp.setXYBoolean(t.x, t.y, True)
                            self._list2.append(t)

        for t in self._list2:
            self._temp.setXYBoolean(t.x, t.y, False)
        self._list2.clear()

    @staticmethod
    def invoke(img: Image, connectivity: int = 8) -> Image:
        algorithm = ColorFZRGB()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img)

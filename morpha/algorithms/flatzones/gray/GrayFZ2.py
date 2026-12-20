"""Flat zones as a list of pixel lists."""

from __future__ import annotations

from ...._validate import neighbourhood
from ...._numerics import Point
from ....Algorithm import Algorithm
from ....BooleanImage import BooleanImage
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage


class GrayFZ2(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image | None = None
        self.output: list[list[Point]] | None = None
        self.inputFields = "input"
        self.outputFields = "output"

        self._tempOutput: IntegerImage | None = None
        self._stack: list = []
        self.xdim = 0
        self.ydim = 0
        self._temp: BooleanImage | None = None

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()

        if self.input.getCDim() != 1:
            raise GlobalException("This implementation is only for grayscale images.")

        self.output = []

        self._tempOutput = IntegerImage(self.xdim, self.ydim, 1)
        self._tempOutput.fill(0)

        self._temp = BooleanImage(self.xdim, self.ydim, 1)
        self._temp.fill(False)

        label = 1
        for x in range(self.xdim):
            for y in range(self.ydim):
                if self._tempOutput.getXYInt(x, y) <= 0:
                    t = Point(x, y)

                    self._createFZ(t, label)
                    label += 1

    def _createFZ(self, r: Point, label: int) -> None:
        self._stack.clear()
        self._stack.append(r)
        self._temp.setXYBoolean(r.x, r.y, True)
        list2: list[Point] = [r]

        while self._stack:
            tmp = self._stack.pop()

            x = tmp.x
            y = tmp.y

            p = self.input.getXYByte(x, y)
            self._tempOutput.setXYInt(x, y, label)

            for n in neighbourhood(self.connectivity):
                _x = x + n.x
                _y = y + n.y
                if 0 <= _x < self.xdim and 0 <= _y < self.ydim:
                    if not self._temp.getXYBoolean(_x, _y):
                        q = self.input.getXYByte(_x, _y)
                        if q == p:
                            t = Point(_x, _y)
                            self._stack.append(t)

                            self._temp.setXYBoolean(t.x, t.y, True)
                            list2.append(t)

        self.output.append(list2)
        for t in list2:
            self._temp.setXYBoolean(t.x, t.y, False)

    @staticmethod
    def invoke(img: Image, connectivity: int = 8) -> list[list[Point]]:
        algorithm = GrayFZ2()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img)

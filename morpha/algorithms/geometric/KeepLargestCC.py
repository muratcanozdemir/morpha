"""Keep the largest 8-connected component."""

from __future__ import annotations

from collections import deque

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import neighbourhood
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...GlobalException import GlobalException
from ...Image import Image


class KeepLargestCC(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.temp: Image = UNSET
        self.fifo: deque = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        neighbourhood(self.connectivity)
        cdim = self.input.getCDim()
        xdim = self.input.getXDim()
        ydim = self.input.getYDim()
        if cdim != 1:
            raise GlobalException("Only single-channel images are supported")

        self.output = BooleanImage(self.input, False)
        self.output.fill(False)

        mask = BooleanImage(self.input, False)
        mask.fill(False)

        self.fifo = deque()

        self.temp = BooleanImage(xdim, ydim, 1)
        self.temp.fill(False)

        CCs = []
        for x in range(xdim):
            for y in range(ydim):
                if self.input.getXYBoolean(x, y):
                    if not mask.getXYBoolean(x, y):
                        newCC: list[Point] = []
                        CCs.append(newCC)

                        r = Point(x, y)

                        self.fifo.clear()
                        self.fifo.append(r)
                        self.temp.setXYBoolean(x, y, True)

                        list2 = [r]
                        while self.fifo:
                            p = self.fifo.popleft()
                            mask.setXYBoolean(p.x, p.y, True)
                            newCC.append(p)

                            for n in neighbourhood(self.connectivity):
                                _x = p.x + n.x
                                _y = p.y + n.y
                                if _x >= 0 and _x < xdim and _y >= 0 and _y < ydim:
                                    if self.input.getXYBoolean(_x, _y):
                                        if not self.temp.getXYBoolean(_x, _y):
                                            t = Point(_x, _y)
                                            self.fifo.append(t)

                                            self.temp.setXYBoolean(t.x, t.y, True)
                                            list2.append(t)

                        for t in list2:
                            self.temp.setXYBoolean(t.x, t.y, False)

        if not CCs:
            return
        maxSize = 0
        index = 0
        for i in range(len(CCs)):
            if len(CCs[i]) > maxSize:
                maxSize = len(CCs[i])
                index = i

        largestCC = CCs[index]
        for i in range(len(largestCC)):
            p = largestCC[i]
            self.output.setXYBoolean(p.x, p.y, True)

    @staticmethod
    def invoke(image: AnyImage, connectivity: int = 8) -> AnyImage:
        algorithm = KeepLargestCC()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(image)

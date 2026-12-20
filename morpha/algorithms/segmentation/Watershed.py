"""Vincent-Soille immersion watershed; watershed lines are labelled 0.

References:

- Vincent and Soille (1991), https://doi.org/10.1109/34.87344
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ... import _accel
from ..._validate import neighbourhood, requireByteRange
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...Image import Image
from ...IntegerImage import IntegerImage

WSHED = 0
INIT = -3
MASK = -2
INQUEUE = -1


class Watershed(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image | None = None
        self.output: Image | None = None
        self.xDim = 0
        self.yDim = 0
        self.cDim = 0
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        requireByteRange(self.input)
        self.xDim = self.input.getXDim()
        self.yDim = self.input.getYDim()
        self.cDim = self.input.getCDim()
        neighbourhood(self.connectivity)

        self.output = IntegerImage(self.xDim, self.yDim, self.cDim)
        self.output.fill(INIT)
        native = _accel.native
        for c in range(self.cDim):
            if native is not None:
                levels = self.input.getByteArray()[c :: self.cDim].astype(np.uint8)
                result = native.watershed_channel(
                    levels.tobytes(), self.xDim, self.yDim, self.connectivity
                )
                self.output.getPixels()[c :: self.cDim] = np.frombuffer(result, dtype="<i4")
                continue

            flag = False

            fifo = deque()

            currentLabel = 0

            distro = self._calculateInputPixelDistro(c)
            for i in range(256):
                size = len(distro[i])
                for j in range(size):
                    p = distro[i][j]

                    x = p.x
                    y = p.y

                    self.output.setXYCInt(x, y, c, MASK)
                    if self._areThereLabelledNeighbours(x, y, c):
                        self.output.setXYCInt(x, y, c, INQUEUE)
                        fifo.append(p)

                while fifo:
                    p = fifo.popleft()
                    x = p.x
                    yq = p.y

                    for j in range(yq - 1, yq + 2):
                        for k in range(x - 1, x + 2):
                            if (
                                k >= 0
                                and k < self.xDim
                                and j >= 0
                                and j < self.yDim
                                and self._adjacent(k - x, j - yq)
                            ):
                                if (j != yq or k != x) and self.output.getXYCInt(k, j, c) > 0:
                                    if self.output.getXYCInt(x, yq, c) == INQUEUE or (
                                        self.output.getXYCInt(x, yq, c) == WSHED and flag
                                    ):
                                        self.output.setXYCInt(
                                            x, yq, c, self.output.getXYCInt(k, j, c)
                                        )
                                    elif self.output.getXYCInt(
                                        x, yq, c
                                    ) > 0 and self.output.getXYCInt(
                                        x, yq, c
                                    ) != self.output.getXYCInt(k, j, c):
                                        self.output.setXYCInt(x, yq, c, WSHED)
                                        flag = False
                                elif (
                                    self.output.getXYCInt(k, j, c) == WSHED
                                    and self.output.getXYCInt(x, yq, c) == INQUEUE
                                ):
                                    self.output.setXYCInt(x, yq, c, WSHED)
                                    flag = True
                                elif self.output.getXYCInt(k, j, c) == MASK:
                                    self.output.setXYCInt(k, j, c, INQUEUE)
                                    fifo.append(Point(k, j))

                size = len(distro[i])
                for j in range(size):
                    p = distro[i][j]

                    x = p.x
                    y = p.y
                    if self.output.getXYCInt(x, y, c) == MASK:
                        currentLabel += 1
                        fifo.append(p)
                        self.output.setXYCInt(x, y, c, currentLabel)

                        while fifo:
                            p = fifo.popleft()
                            x = p.x
                            y = p.y

                            for m in range(y - 1, y + 2):
                                for k in range(x - 1, x + 2):
                                    if (
                                        k >= 0
                                        and k < self.xDim
                                        and m >= 0
                                        and m < self.yDim
                                        and (k != x or m != y)
                                        and self._adjacent(k - x, m - y)
                                        and self.output.getXYCInt(k, m, c) == MASK
                                    ):
                                        fifo.append(Point(k, m))
                                        self.output.setXYCInt(k, m, c, currentLabel)

    def _adjacent(self, dx: int, dy: int) -> bool:
        """Whether an offset within the 3x3 window is in the neighbourhood."""
        return self.connectivity == 8 or dx == 0 or dy == 0

    def _calculateInputPixelDistro(self, c: int) -> list[list[Point]]:
        distro: list[list[Point]] = [[] for _ in range(256)]
        for x in range(self.xDim):
            for y in range(self.yDim):
                distro[self.input.getXYCByte(x, y, c)].append(Point(x, y))
        return distro

    def _areThereLabelledNeighbours(self, x: int, y: int, c: int) -> bool:
        for j in range(y - 1, y + 2):
            for i in range(x - 1, x + 2):
                if (
                    i >= 0
                    and i < self.xDim
                    and j >= 0
                    and j < self.yDim
                    and self._adjacent(i - x, j - y)
                ):
                    if (i != x or j != y) and self.output.getXYCInt(i, j, c) >= 0:
                        return True
        return False

    @staticmethod
    def invoke(input: Image, connectivity: int = 8) -> Image:
        algorithm = Watershed()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(input)

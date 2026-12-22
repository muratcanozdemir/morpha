"""Vincent-Soille immersion watershed; watershed lines are labelled 0.

References:

- Vincent and Soille (1991), https://doi.org/10.1109/34.87344
"""

from __future__ import annotations

from collections import deque

import numpy as np

from typing import cast
from ..._typing import AnyImage
from ..._typing import UNSET
from ... import _accel
from ..._validate import neighbourhood, requireByteRange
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
        self.input: Image = UNSET
        self.output: Image = UNSET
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

        output = IntegerImage(self.xDim, self.yDim, self.cDim)
        self.output = output
        self.output.fill(INIT)
        native = _accel.native
        for c in range(self.cDim):
            if native is not None:
                levels = self.input.getByteArray()[c :: self.cDim].astype(np.uint8)
                result = native.watershed_channel(
                    levels.tobytes(), self.xDim, self.yDim, self.connectivity
                )
                cast(IntegerImage, self.output).getPixels()[c :: self.cDim] = np.frombuffer(
                    result, dtype="<i4"
                )
                continue

            self._flood(c)

    def _flood(self, c: int) -> None:
        """Floods channel ``c`` level by level. On a plateau the basins advance one pixel
        of geodesic distance at a time, and a pixel only looks at neighbours that are
        closer to the basins than itself.
        """
        n = self.xDim * self.yDim
        levels = self.input.getByteArray()[c :: self.cDim].tolist()
        neighbours = [self._neighbours(p) for p in range(n)]
        out = [INIT] * n
        distance = [0] * n
        buckets: list[list[int]] = [[] for _ in range(256)]
        for x in range(self.xDim):
            for y in range(self.yDim):
                p = x + self.xDim * y
                buckets[levels[p]].append(p)

        label = 0
        for bucket in buckets:
            fifo: deque[int] = deque()
            for p in bucket:
                out[p] = MASK
                if any(out[q] >= 0 for q in neighbours[p]):
                    out[p] = INQUEUE
                    distance[p] = 1
                    fifo.append(p)

            current = 1
            while fifo:
                for _ in range(len(fifo)):  # the pixels at this distance
                    p = fifo.popleft()
                    flag = False  # p is on a line only because a neighbour is
                    for q in neighbours[p]:
                        if distance[q] < current and out[q] >= 0:
                            if out[q] > 0:
                                if out[p] == INQUEUE or (out[p] == WSHED and flag):
                                    out[p] = out[q]
                                elif out[p] > 0 and out[p] != out[q]:
                                    out[p] = WSHED
                                    flag = False
                            elif out[p] == INQUEUE:
                                out[p] = WSHED
                                flag = True
                        elif out[q] == MASK:
                            out[q] = INQUEUE
                            distance[q] = current + 1
                            fifo.append(q)
                current += 1

            # What no basin reached are new minima.
            for start in bucket:
                distance[start] = 0
                if out[start] != MASK:
                    continue
                label += 1
                out[start] = label
                fifo.append(start)
                while fifo:
                    for q in neighbours[fifo.popleft()]:
                        if out[q] == MASK:
                            out[q] = label
                            fifo.append(q)

        cast(IntegerImage, self.output).getPixels()[c :: self.cDim] = np.array(out, dtype=np.int32)

    def _neighbours(self, p: int) -> list[int]:
        """The in-image neighbours of the flat index ``p``, row by row."""
        y, x = divmod(p, self.xDim)
        return [
            i + self.xDim * j
            for j in range(max(y - 1, 0), min(y + 2, self.yDim))
            for i in range(max(x - 1, 0), min(x + 2, self.xDim))
            if (i, j) != (x, y) and (self.connectivity == 8 or i == x or j == y)
        ]

    @staticmethod
    def invoke(input: AnyImage, connectivity: int = 8) -> AnyImage:
        algorithm = Watershed()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(input)

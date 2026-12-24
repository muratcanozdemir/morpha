"""Watershed by priority flooding from markers (the zero-valued regions of the input)."""

from __future__ import annotations

import heapq

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._validate import neighbourhood, requireByteRange
from ...Algorithm import Algorithm
from ...Image import Image
from ...IntegerImage import IntegerImage


class MarkerBasedWatershed(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.inputImage: Image = UNSET
        self.outputImage: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "outputImage"

    def execute(self) -> None:
        cdim, xdim, ydim = (
            self.inputImage.getCDim(),
            self.inputImage.getXDim(),
            self.inputImage.getYDim(),
        )
        requireByteRange(self.inputImage)
        levels = self.inputImage.getByteArray().reshape(ydim, xdim, cdim)
        steps = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        neighbourhood(self.connectivity)
        if self.connectivity == 4:
            steps = [(dx, dy) for dx, dy in steps if dx == 0 or dy == 0]
        labels = np.zeros((ydim, xdim, cdim), dtype=np.int64)

        def neighbours(x, y):
            for dx, dy in steps:
                if 0 <= x + dx < xdim and 0 <= y + dy < ydim:
                    yield x + dx, y + dy

        for c in range(cdim):
            out = labels[:, :, c]
            queue: list[tuple[int, int, int, int]] = []  # (level, arrival order, x, y)
            arrival = 0
            current = 0
            # Every connected region of zeros is a marker with its own label.
            label = 0
            for x in range(xdim):
                for y in range(ydim):
                    if levels[y, x, c] != 0 or out[y, x]:
                        continue
                    label += 1
                    out[y, x] = label
                    region = [(x, y)]
                    for px, py in region:
                        for u, v in neighbours(px, py):
                            if levels[v, u, c] == 0 and not out[v, u]:
                                out[v, u] = label
                                region.append((u, v))
                    for px, py in region:
                        heapq.heappush(queue, (0, arrival, px, py))
                        arrival += 1
            # Flood from the markers, lowest grey level first and first-in first-out within one.
            while queue:
                current, _, x, y = heapq.heappop(queue)
                for u, v in neighbours(x, y):
                    if not out[v, u]:
                        out[v, u] = out[y, x]
                        heapq.heappush(queue, (max(int(levels[v, u, c]), current), arrival, u, v))
                        arrival += 1
        self.outputImage = IntegerImage(xdim, ydim, cdim)
        self.outputImage.setIntArray(labels.reshape(-1))

    @staticmethod
    def invoke(input: AnyImage, connectivity: int = 8) -> AnyImage:
        algorithm = MarkerBasedWatershed()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(input)

"""Morphological amoebas (Lerallut, Decenciere and Meyer). A step costs
``1 + weight * |difference of grey levels|`` (``weight`` is the paper's lambda), and the amoeba of
a pixel holds every pixel whose cheapest path from it costs at most ``size``. Each element's
offsets point from its pixel to the pixels of its amoeba.

References:

- Lerallut, Decenciere and Meyer (2007), https://doi.org/10.1016/j.imavis.2006.04.018
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from typing import cast
from ....._typing import UNSET
from ..... import _accel
from ....._validate import requireAtLeast, requireNoNaN
from .....Algorithm import Algorithm
from .....GlobalException import GlobalException
from .....Image import Image
from .....util.se import FlatSE
from .....util.Tools import Tools


class ComputeSEs(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[list[FlatSE]] = UNSET
        self.input: Image = UNSET
        self.size: int = UNSET
        self.weight: float = UNSET
        self.inputFields = "input,size,weight"
        self.outputFields = "output"

        self.xdim = 0
        self.ydim = 0
        self.cdim = 0

    def execute(self) -> None:
        self.xdim = self.input.getXDim()
        self.ydim = self.input.getYDim()
        self.cdim = self.input.getCDim()
        requireAtLeast("size", self.size, 1)

        if not (math.isfinite(self.weight) and self.weight >= 0):
            raise GlobalException("weight must be a finite number, at least 0")

        if self.cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        requireNoNaN(self.input)

        # filled in below, one element per pixel
        self.output = cast("list[list[FlatSE]]", [[None] * self.ydim for _ in range(self.xdim)])
        if self._executeNative():
            return
        for y in range(self.ydim):
            for x in range(self.xdim):
                self.output[x][y] = self._computeAmoeba(x, y)

    def _executeNative(self) -> bool:
        """Every pixel's amoeba from the Rust kernel, when available. Each ``FlatSE`` is still
        built here exactly as ``_computeAmoeba`` builds it -- ``FlatSE.square`` then
        ``fill(False)`` -- and gets the kernel's mask as its pixels. Returns False to fall
        back to the Python.
        """
        native = _accel.native
        if native is None or type(self.size) is not int:
            return False
        n = self.xdim * self.ydim
        # getXYByte(x, y) reads flat index x + xdim * y; getByteArray agrees
        # with getByte element for element on every image type.
        pixels = np.ascontiguousarray(self.input.getByteArray()[:n], dtype="<i8")
        raw = native.amoeba_masks(
            pixels.tobytes(), self.xdim, self.ydim, _accel.clamp_i64(self.size), float(self.weight)
        )
        masks = np.frombuffer(raw, dtype=np.uint8).astype(bool)
        if n:
            masks = masks.reshape((n, -1))
        for y in range(self.ydim):
            for x in range(self.xdim):
                adaptedSE = FlatSE.square(self.size * 2 + 1)
                adaptedSE.fill(False)
                adaptedSE.BOX = False
                adaptedSE.setBooleanArray(masks[x + self.xdim * y])
                self.output[x][y] = adaptedSE
        return True

    def _computeAmoeba(self, x0: int, y0: int) -> FlatSE:
        adaptedSE = FlatSE.square(self.size * 2 + 1)
        adaptedSE.fill(False)
        adaptedSE.BOX = False

        # Dijkstra's shortest paths from (x0, y0), as far as ``size``.
        cost = {(x0, y0): 0.0}
        queue = [(0.0, x0, y0)]
        while queue:
            d, x, y = heapq.heappop(queue)
            if d > cost[(x, y)]:
                continue
            adaptedSE.setXYBoolean(self.size + x - x0, self.size + y - y0, True)
            p = int(self.input.getXYByte(x, y))
            for n in Tools.N:
                _x, _y = x + n.x, y + n.y
                if 0 <= _x < self.xdim and 0 <= _y < self.ydim:
                    step = 1.0 + self.weight * abs(p - int(self.input.getXYByte(_x, _y)))
                    total = d + step
                    if total <= self.size and total < cost.get((_x, _y), math.inf):
                        cost[(_x, _y)] = total
                        heapq.heappush(queue, (total, _x, _y))

        return adaptedSE

    # ------------------------------------------------------------------
    @staticmethod
    def invoke(image: Image | np.ndarray, size: int, weight: float = 0.25) -> list[list[FlatSE]]:
        return ComputeSEs().preprocess(image, size, weight)

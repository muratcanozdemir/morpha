"""Mean-shift clustering of RGB colours with a flat kernel.

References:

- Comaniciu and Meer (2002), https://doi.org/10.1109/34.1000236
"""

from __future__ import annotations

import numpy as np

from ..._numerics import round_half_up_arr
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image


class MeanShift(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.band: float | None = None
        self.inputFields = "input, band"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 3:
            raise GlobalException("Sorry, only color images are accepted !")
        if self.band <= 0.0:
            raise GlobalException("The bandwidth must be positive")
        xdim, ydim = self.input.getXDim(), self.input.getYDim()
        pixels = self.input.getByteArray().reshape(xdim * ydim, 3)
        bytes_, inverse, counts = np.unique(pixels, axis=0, return_inverse=True, return_counts=True)
        colors = bytes_ / 255.0
        assigned = np.full(len(colors), -1)
        modes: list[np.ndarray] = []
        # Most frequent colours first, so that the result does not depend on chance.
        for start in np.argsort(-counts, kind="stable"):
            if assigned[start] >= 0:
                continue
            mean = colors[start]
            visited = np.zeros(len(colors), dtype=bool)
            visited[start] = True
            for _ in range(300):
                window = np.sqrt((np.square(colors - mean)).sum(axis=1)) <= self.band
                if not window.any():
                    break
                visited |= window
                shifted = np.average(colors[window], axis=0, weights=counts[window])
                moved = float(np.sqrt((np.square(shifted - mean)).sum()))
                mean = shifted
                if moved < 1e-3 * self.band:
                    break
            for label, mode in enumerate(modes):
                if float(np.sqrt((np.square(mean - mode)).sum())) < self.band / 2.0:
                    break
            else:
                label = len(modes)
                modes.append(mean)
            assigned[visited & (assigned < 0)] = label
        self.output = ByteImage(xdim, ydim, 3)
        palette = round_half_up_arr(np.array(modes) * 255.0)
        self.output.setByteArray(palette[assigned[inverse.reshape(-1)]].reshape(-1))

    @staticmethod
    def invoke(image: Image, band: float) -> Image:
        return MeanShift().preprocess(image, band)

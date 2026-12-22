"""Per-channel min-max stretch to [0, 1]; constant channels are unchanged."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...Image import Image


class ContrastStretch(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.inputImage: Image = UNSET
        self.inputFields = "inputImage"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.inputImage.newInstance(True)

        xdim = self.output.getXDim()
        ydim = self.output.getYDim()
        cdim = self.output.getCDim()

        # Each output pixel is an independent (pixel-min)/(max-min) formula (no cross-pixel
        # accumulation).
        doubles = self.output.getDoubleArray().reshape(ydim, xdim, cdim)
        changed = False
        for c in range(cdim):
            p = self.output.getXYCMaximum(c)
            maximum = self.output.getXYCDouble(p.x, p.y, c)

            p = self.output.getXYCMinimum(c)
            minimum = self.output.getXYCDouble(p.x, p.y, c)

            if maximum != minimum:
                doubles[:, :, c] = (doubles[:, :, c] - minimum) / (maximum - minimum)
                changed = True

        if changed:
            self.output.setDoubleArray(doubles.reshape(-1))

    @staticmethod
    def invoke(image: AnyImage) -> AnyImage:
        return ContrastStretch().preprocess(image)

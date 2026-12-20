"""Draw the zero-labelled (watershed) pixels on an image in a given colour."""

from __future__ import annotations

import numpy as np

from ..._validate import requireLabels
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

WSHED = 0


class SuperposeBorders(Algorithm):
    def __init__(self):
        super().__init__()
        self.labelImage: Image | None = None
        self.baseImage: Image | None = None
        self.outputImage: Image | None = None
        self.color: list[int] | None = None
        self.inputFields = "labelImage,baseImage,color"
        self.outputFields = "outputImage"

    def execute(self) -> None:
        requireLabels(self.labelImage)
        if (
            self.labelImage.getCDim() != 1
            or self.labelImage.getXDim() != self.baseImage.getXDim()
            or self.labelImage.getYDim() != self.baseImage.getYDim()
        ):
            raise GlobalException("The labels must be a single channel of the image's size")
        self.outputImage = self.baseImage.newInstance(True)

        xDim = self.outputImage.getXDim()
        yDim = self.outputImage.getYDim()
        cDim = self.outputImage.getCDim()
        if cDim > 3:
            raise GlobalException("Only color or gray images can be processed.")
        if cDim != len(self.color):
            raise GlobalException(
                "Color dimensions do not correspond to the original image's channel number."
            )
        # labelImage is single-channel (a label map); getIntArray reshaped to
        # (yDim, xDim) matches getXYInt elementwise.
        labels = self.labelImage.getIntArray().reshape(yDim, xDim)
        mask = labels == WSHED

        colorFill = self.outputImage.newInstance(False)
        colorFill.setByteArray(np.tile(np.asarray(self.color, dtype=np.int64), xDim * yDim))
        outView = self.outputImage.view3d()
        outView[mask] = colorFill.view3d()[mask]

    @staticmethod
    def invoke(labels: Image, original: Image, color: list[int]) -> Image:
        return SuperposeBorders().preprocess(labels, original, color)

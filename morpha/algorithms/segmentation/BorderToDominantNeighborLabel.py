"""Give each unlabelled (0) pixel the most frequent label among its 8 neighbours."""

from __future__ import annotations

import numpy as np

from ..._validate import requireLabels
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class BorderToDominantNeighborLabel(Algorithm):
    def __init__(self):
        super().__init__()
        self.labelImage: Image | None = None
        self.outputImage: Image | None = None
        self.inputFields = "labelImage"
        self.outputFields = "outputImage"

    def execute(self) -> None:
        xDim, yDim = self.labelImage.getXDim(), self.labelImage.getYDim()
        if self.labelImage.getCDim() != 1:
            raise GlobalException("Only single-channel label images are supported")
        requireLabels(self.labelImage)
        if not hasattr(self.labelImage, "setIntArray"):
            kind = type(self.labelImage).__name__
            raise GlobalException(f"Expected a label image (IntegerImage), got {kind}")
        self.outputImage = self.labelImage.newInstance(True)
        labels = self.labelImage.getIntArray().reshape(yDim, xDim)
        result = labels.copy()
        for y, x in zip(*np.nonzero(labels == 0)):
            window = labels[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2]
            values, counts = np.unique(window[window != 0], return_counts=True)
            if values.size:
                result[y, x] = values[counts.argmax()]
        self.outputImage.setIntArray(result.reshape(-1))

    @staticmethod
    def invoke(labels: Image) -> Image:
        return BorderToDominantNeighborLabel().preprocess(labels)

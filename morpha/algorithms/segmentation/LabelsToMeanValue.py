"""Paint each labelled region with its mean value."""

from __future__ import annotations

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import fdiv_arr
from ..._validate import requireLabels
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image


class LabelsToMeanValue(Algorithm):
    def __init__(self):
        super().__init__()
        self.labelImage: Image = UNSET
        self.baseImage: Image = UNSET
        self.outputImage: Image = UNSET
        self.inputFields = "labelImage,baseImage"
        self.outputFields = "outputImage"

    def execute(self) -> None:
        labelled = requireLabels(self.labelImage)
        if (self.labelImage.getXDim(), self.labelImage.getYDim()) != (
            self.baseImage.getXDim(),
            self.baseImage.getYDim(),
        ):
            raise GlobalException("The label and base images must have the same width and height")
        self.outputImage = self.baseImage.newInstance(False)

        xDim = self.outputImage.getXDim()
        yDim = self.outputImage.getYDim()
        cDim = self.outputImage.getCDim()

        labelsArr = labelled.getIntArray().reshape(yDim, xDim).T.ravel()
        # Renumber from 0, so negative or very large labels cost no extra memory.
        values, labelsArr = np.unique(labelsArr, return_inverse=True)
        nLabels = values.size

        counts = np.bincount(labelsArr, minlength=nLabels).astype(np.float64)
        base = self.baseImage.getDoubleArray().reshape(yDim, xDim, cDim)
        means = np.empty((nLabels, cDim), dtype=np.float64)
        for c in range(cDim):
            chan = base[:, :, c].T.ravel()
            sums = np.bincount(labelsArr, weights=chan, minlength=nLabels)
            means[:, c] = fdiv_arr(sums, counts)

        out = means[labelsArr].reshape(xDim, yDim, cDim).transpose(1, 0, 2)
        self.outputImage.setDoubleArray(out.reshape(-1))

    @staticmethod
    def invoke(labels: AnyImage, original: AnyImage) -> AnyImage:
        return LabelsToMeanValue().preprocess(labels, original)

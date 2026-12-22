"""Paint each labelled region with its circular mean hue."""

from __future__ import annotations

import math

import numpy as np

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import det_atan2_arr, det_cos_arr, det_sin_arr
from ..._validate import requireLabels, requireSameDimensions
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image

TWO_PI = math.tau


class LabelsToMeanHue(Algorithm):
    def __init__(self):
        super().__init__()
        self.labelImage: Image = UNSET
        self.original: Image = UNSET
        self.output: Image = UNSET
        self.inputFields = "labelImage,original"
        self.outputFields = "output"

    def execute(self) -> None:
        xDim = self.original.getXDim()
        yDim = self.original.getYDim()
        if self.original.getCDim() != 1 or self.labelImage.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")

        labelled = requireLabels(self.labelImage)
        requireSameDimensions(self.labelImage, self.original)
        self.output = self.original.newInstance(False)

        labelsArr = labelled.getIntArray().reshape(yDim, xDim).T.ravel()
        # Renumber from 0, so negative or very large labels cost no extra memory.
        values, labelsArr = np.unique(labelsArr, return_inverse=True)
        nLabels = values.size

        angles = self.original.getDoubleArray().reshape(yDim, xDim).T.ravel() * np.pi * 2.0
        sinSums = np.bincount(labelsArr, weights=det_sin_arr(angles), minlength=nLabels)
        cosSums = np.bincount(labelsArr, weights=det_cos_arr(angles), minlength=nLabels)

        hue = det_atan2_arr(sinSums, cosSums) / TWO_PI
        hue = np.where(hue < 0.0, hue + 1.0, hue)

        out = hue[labelsArr].reshape(xDim, yDim).T
        self.output.setDoubleArray(out.reshape(-1))

    @staticmethod
    def invoke(labelImage: AnyImage, original: AnyImage) -> AnyImage:
        return LabelsToMeanHue().preprocess(labelImage, original)

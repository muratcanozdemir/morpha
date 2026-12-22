"""Sorted spectral volumes of angular sectors of the quasi-flat-zone simplification of an image."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.Tools import Tools
from ..flatzones.gray.GrayQFZ import GrayQFZ
from ..frequential.FFT import FFT
from ..segmentation.LabelsToMeanValue import LabelsToMeanValue


class OrderedAngularVolumesHistogram(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.howManyAngles: int = UNSET
        self.inputFields = "input, howManyAngles"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        requireAtLeast("howManyAngles", self.howManyAngles, 1)
        self.output = [0.0] * self.howManyAngles

        labels = GrayQFZ.invoke(self.input, 10, 10)
        self.input = LabelsToMeanValue.invoke(labels, self.input)

        fft: list[DoubleImage] = FFT.invoke(self.input, True, 2)

        normalizer = Tools.volume(fft[0], 0) / 2.0
        for i in range(self.howManyAngles):
            self.output[i] = fdiv(
                Tools.regularAngularVolumes(fft[0], i, self.howManyAngles), normalizer
            )
        self.output.sort()

    @staticmethod
    def invoke(image: Image | np.ndarray, howManyAngles: int) -> list[float]:
        requireForeground(image)
        return OrderedAngularVolumesHistogram().preprocess(image, howManyAngles)

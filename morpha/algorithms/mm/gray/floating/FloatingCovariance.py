"""Volume ratio of erosions by circles of increasing radius."""

from __future__ import annotations

import numpy as np
from ....._validate import requireAtLeast
from ....._typing import UNSET
from .....GlobalException import GlobalException
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FloatingFlatSE
from .....util.Tools import Tools
from .GFloatingErosion import GFloatingErosion
from ....texture._background import erodeOnBackground


class FloatingCovariance(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.len: int = UNSET
        self.step: int = UNSET
        self.inputFields = "input,len,step"
        self.outputFields = "output"

    def execute(self) -> None:
        requireAtLeast("length", self.len, 1)
        requireAtLeast("step", self.step, 1)
        cdim = self.input.getCDim()
        size = self.len * cdim
        self.output = [0.0] * size

        originalVolumes = [0.0] * cdim
        for c in range(cdim):
            originalVolumes[c] = Tools.volume(self.input, c)
            if originalVolumes[c] == 0:
                raise GlobalException("Empty shape: a channel has no foreground")

        for i in range(1, self.len + 1):
            se = FloatingFlatSE.circle((i - 1) * self.step + 1, ((i - 1) * self.step + 1) * 8)

            tmp = erodeOnBackground(GFloatingErosion, self.input, se, (i - 1) * self.step + 1)
            for c in range(cdim):
                self.output[c * self.len + i - 1] = Tools.volume(tmp, c) / originalVolumes[c]

    @staticmethod
    def invoke(image: Image | np.ndarray, length: int, step: int) -> list[float]:
        return FloatingCovariance().preprocess(image, length, step)

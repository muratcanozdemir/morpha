"""Path-opening profile of the vein network at increasing lengths."""

from __future__ import annotations

import numpy as np
from ..._typing import UNSET
from ...DoubleImage import DoubleImage

from ..._validate import requireAtLeast, requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..arithmetic.Minimum import Minimum
from ..mm.binary.BGradient import BGradient
from ..mm.gray.geo.GClosingByReconstruction import GClosingByReconstruction
from ..mm.gray.geo.GOpeningByReconstruction import GOpeningByReconstruction
from ..mm.gray.GInternGradient import GInternGradient
from ..mm.gray.path.GPathOpening import GPathOpening
from ..point.Inversion import Inversion
from ..segmentation.Threshold import Threshold


class VeinProfile(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] = UNSET
        self.input: Image = UNSET
        self.size: int = UNSET
        self.initialLength: int = UNSET
        self.step: int = UNSET
        self.inputFields = "input, size, initialLength, step"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only single-channel images are supported")
        requireAtLeast("size", self.size, 1)
        requireAtLeast("initialLength", self.initialLength, 1)
        requireAtLeast("step", self.step, 0)

        mask = Threshold.invoke(self.input, DoubleImage.byteToDouble)

        outerBorders = BGradient.invoke(mask, FlatSE.square(7))
        outerBorders = Inversion.invoke(outerBorders)

        self.input = GOpeningByReconstruction.invoke(self.input, FlatSE.square(3))
        self.input = GClosingByReconstruction.invoke(self.input, FlatSE.square(3))

        veins = GInternGradient.invoke(self.input, FlatSE.cross(3))

        veins = Minimum.invoke(veins, outerBorders)
        originalVol = Tools.volume(veins, 0)

        self.output = [0.0] * self.size
        for i in range(self.size):
            tmp = GPathOpening.invoke(veins, self.initialLength + self.step * i)
            self.output[i] = fdiv(Tools.volume(tmp, 0), originalVol)

    @staticmethod
    def invoke(img: Image | np.ndarray, size: int, initialLen: int, step: int) -> list[float]:
        requireForeground(img)
        return VeinProfile().preprocess(img, size, initialLen, step)

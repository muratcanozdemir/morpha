"""``area / (4 n^2)``, where ``n`` erosions remove the shape."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._validate import requireForeground
from ..._numerics import fdiv
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...util.se import FlatSE
from ...util.Tools import Tools
from ..mm.binary.BErosion import BErosion


class MorphologicalElongation(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: float = UNSET
        self.input: Image = UNSET
        self.se: FlatSE = UNSET
        self.inputFields = "input, se"
        self.outputFields = "output"

    def execute(self) -> None:
        cdim = self.input.getCDim()
        if cdim != 1:
            raise GlobalException("Only grayscale images are supported")

        tmp = self.input.newInstance(True)

        area = Tools.volume(self.input, 0)
        syc = 0
        while not tmp.isEmpty(0):
            syc += 1
            eroded = BErosion.invoke(tmp, self.se, False)
            if np.array_equal(eroded.getBooleanArray(), tmp.getBooleanArray()):
                raise GlobalException("The shape does not shrink under this element")
            tmp = eroded

        self.output = fdiv(area, 4 * syc * syc)

    @staticmethod
    def invoke(img: Image | np.ndarray, se: FlatSE) -> float:
        requireForeground(img)
        return MorphologicalElongation().preprocess(img, se)

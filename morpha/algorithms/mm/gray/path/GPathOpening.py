"""Grey-level path opening by threshold decomposition.

References:

- Heijmans, Buckley and Talbot (2005), https://doi.org/10.1007/s10851-005-4885-3
"""

from __future__ import annotations

import numpy as np

from ....._typing import AnyImage
from ....._typing import UNSET
from ....._validate import grayLevels
from .....Algorithm import Algorithm
from .....BooleanImage import BooleanImage
from .....Image import Image
from ...binary.path.BPathOpening import BPathOpening


class GPathOpening(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.length: int = UNSET
        self.inputFields = "input,length"
        self.outputFields = "output"

    def execute(self) -> None:
        pixels = grayLevels(self.input, 256)
        # Threshold decomposition: the highest level at which a pixel survives wins.
        out = np.zeros(pixels.shape, dtype=np.int64)
        stackLevel = BooleanImage(self.input, False)
        for t in range(1, 256):
            stackLevel.setBooleanArray(pixels >= t)
            out[BPathOpening.invoke(stackLevel, self.length).getBooleanArray()] = t
        self.output = self.input.newInstance(False)
        self.output.setByteArray(out)

    @staticmethod
    def invoke(image: AnyImage, length: int) -> AnyImage:
        return GPathOpening().preprocess(image, length)

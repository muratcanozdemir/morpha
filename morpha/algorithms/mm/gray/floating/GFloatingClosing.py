"""Dilation followed by erosion."""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from .....util.se import FloatingFlatSE
from .GFloatingDilation import GFloatingDilation
from .GFloatingErosion import GFloatingErosion


class GFloatingClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.se: FloatingFlatSE = UNSET
        self.inputFields = "input,se"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = GFloatingDilation.invoke(self.input, self.se)
        self.output = GFloatingErosion.invoke(self.output, self.se)

    @staticmethod
    def invoke(image: AnyImage, se: FloatingFlatSE) -> AnyImage:
        return GFloatingClosing().preprocess(image, se)

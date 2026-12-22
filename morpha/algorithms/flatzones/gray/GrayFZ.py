"""Flat zones: connected regions of constant grey level, as a label image. Values are compared
exactly; labels count from 1 in column-major order of first appearance.
"""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ....IntegerImage import IntegerImage
from .._exact import exact_zones


class GrayFZ(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image = UNSET
        self.output: IntegerImage = UNSET
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")
        self.output = exact_zones(self.input, self.connectivity)

    @staticmethod
    def invoke(img: AnyImage, connectivity: int = 8) -> AnyImage:
        algorithm = GrayFZ()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img)

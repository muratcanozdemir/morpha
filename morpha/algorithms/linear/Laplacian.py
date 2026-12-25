"""4-neighbour Laplacian."""

from __future__ import annotations

from ..._typing import AnyImage
from ..._typing import UNSET
from ..._numerics import Point
from ...Algorithm import Algorithm
from ...Image import Image
from ...util.se import NonFlatSE
from ..histogram.ContrastStretch import ContrastStretch
from .Convolution import Convolution


class Laplacian(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.input: Image = UNSET
        self.normalized: bool = UNSET
        self.inputFields = "input,normalized"
        self.outputFields = "output"

    def execute(self) -> None:
        kernel = NonFlatSE(
            Point(1, 1),
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        )
        self.output = Convolution.invoke(self.input, kernel)
        if self.normalized:
            self.output = ContrastStretch.invoke(self.output)

    @staticmethod
    def invoke(image: AnyImage, normalized: bool = False) -> AnyImage:
        return Laplacian().preprocess(image, normalized)

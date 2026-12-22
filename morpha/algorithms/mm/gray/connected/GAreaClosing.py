"""Area closing.

References:

- Vincent (1994), https://doi.org/10.1007/978-3-662-03039-4_13
"""

from __future__ import annotations

from ....._typing import AnyImage
from ....._typing import UNSET
from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .GAreaOpening import GAreaOpening, areaFilter


class GAreaClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.levels = 256
        self.input: Image = UNSET
        self.area: int = UNSET
        self.output: Image = UNSET
        self.inputFields = "input,area"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.levels != 256:
            self.output = areaFilter(self.input, self.area, self.levels, closing=True)
            return
        self.output = Inversion.invoke(GAreaOpening.invoke(Inversion.invoke(self.input), self.area))

    @staticmethod
    def invoke(image: AnyImage, area: int, levels: int = 256) -> AnyImage:
        algorithm = GAreaClosing()
        algorithm.levels = levels
        return algorithm.preprocess(image, area)

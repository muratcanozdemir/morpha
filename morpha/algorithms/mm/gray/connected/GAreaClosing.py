"""Area closing.

References:

- Vincent (1994), https://doi.org/10.1007/978-3-662-03039-4_13
"""

from __future__ import annotations

from .....Algorithm import Algorithm
from .....Image import Image
from ....point.Inversion import Inversion
from .GAreaOpening import GAreaOpening


class GAreaClosing(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.area: int | None = None
        self.output: Image | None = None
        self.inputFields = "input,area"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = Inversion.invoke(GAreaOpening.invoke(Inversion.invoke(self.input), self.area))

    @staticmethod
    def invoke(image: Image, area: int) -> Image:
        return GAreaClosing().preprocess(image, area)

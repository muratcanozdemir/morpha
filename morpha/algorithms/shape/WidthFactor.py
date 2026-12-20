"""Width of each horizontal band relative to the width of the shape."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ._util import bands, booleanBBox


class WidthFactor(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: list[float] | None = None
        self.input: Image | None = None
        self.slides: int | None = None
        self.inputFields = "input, slides"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Sorry, only grayscale images for now...")
        _, _, left, right = booleanBBox(self.input)
        self.output = []
        for band in bands(self.input, self.slides):
            _, _, lo, hi = booleanBBox(band)
            self.output.append(max(hi - lo + 1, 0) / max(right - left + 1, 1))

    @staticmethod
    def invoke(img: Image, slides: int) -> list[float]:
        return WidthFactor().preprocess(img, slides)

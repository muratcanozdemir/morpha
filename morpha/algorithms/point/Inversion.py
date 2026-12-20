"""``1 - pixel``."""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...Image import Image


class Inversion(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        self.output = self.input.newInstance(True)
        self.output.setDoubleArray(1.0 - self.output.getDoubleArray())

    @staticmethod
    def invoke(image: Image) -> Image:
        return Inversion().preprocess(image)

"""Otsu's threshold, as a grey level.

References:

- Otsu (1979), https://doi.org/10.1109/TSMC.1979.4310076
"""

from __future__ import annotations

from ...Algorithm import Algorithm
from ...Image import Image
from ..histogram.Histogram import Histogram


class Otsu(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: int | None = None
        self.input: Image | None = None
        self.inputFields = "input"
        self.outputFields = "output"

    def execute(self) -> None:
        variances = [0.0] * 255

        histo = Histogram.invoke(self.input, False)
        for i in range(1, 256):
            n1 = 0.0
            n2 = 0.0

            mean1 = 0.0
            mean2 = 0.0
            for j in range(i):
                n1 += histo[j]
                mean1 += histo[j] * j
            for j in range(i, 256):
                n2 += histo[j]
                mean2 += histo[j] * j

            if n1 != 0.0 and n2 != 0.0:
                mean1 /= n1
                mean2 /= n2

                variances[i - 1] = n1 * n2 * (mean1 - mean2) * (mean1 - mean2)

        maximum = 0
        for i in range(1, len(variances)):
            if variances[i] > variances[maximum]:
                maximum = i
        self.output = maximum + 1

    @staticmethod
    def invoke(input: Image) -> int:
        return Otsu().preprocess(input)

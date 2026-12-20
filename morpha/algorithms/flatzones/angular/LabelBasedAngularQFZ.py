"""Grey-level quasi-flat zones of the distance to a reference hue."""

from __future__ import annotations

from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ...conversion.Hue2Distance import Hue2Distance
from ..gray.GrayQFZ import GrayQFZ


class LabelBasedAngularQFZ(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image | None = None
        self.output: Image | None = None
        self.alpha: int | None = None
        self.omega: int | None = None
        self.refHue: float | None = None
        self.inputFields = "input,alpha,omega,refHue"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException(
                "This implementation is only for monochannel angular data images."
            )
        if self.alpha <= 0 or self.alpha >= 255 or self.omega <= 0 or self.omega >= 255:
            raise GlobalException("Arguments out of range.")

        dist = Hue2Distance.invoke(self.input.getChannel(0), self.refHue)
        self.output = GrayQFZ.invoke(dist, self.alpha, self.omega)

    @staticmethod
    def invoke(img: Image, alpha: int, omega: int, refHue: float) -> Image:
        return LabelBasedAngularQFZ().preprocess(img, alpha, omega, refHue)

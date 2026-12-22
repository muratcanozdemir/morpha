"""Grey-level quasi-flat zones of the distance to a reference hue."""

from __future__ import annotations

from ...._typing import AnyImage
from ...._typing import UNSET
from ....Algorithm import Algorithm
from ....GlobalException import GlobalException
from ....Image import Image
from ...conversion.Hue2Distance import Hue2Distance
from ..gray.GrayQFZ import GrayQFZ


class LabelBasedAngularQFZ(Algorithm):
    def __init__(self):
        super().__init__()
        self.connectivity = 8
        self.input: Image = UNSET
        self.output: Image = UNSET
        self.alpha: int = UNSET
        self.omega: int = UNSET
        self.refHue: float = UNSET
        self.inputFields = "input,alpha,omega,refHue"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException(
                "This implementation is only for monochannel angular data images."
            )
        if not (0 <= self.alpha <= 255 and 0 <= self.omega <= 255):
            raise GlobalException("Arguments out of range.")

        dist = Hue2Distance.invoke(self.input.getChannel(0), self.refHue)
        self.output = GrayQFZ.invoke(dist, self.alpha, self.omega, self.connectivity)

    @staticmethod
    def invoke(
        img: AnyImage, alpha: int, omega: int, refHue: float, connectivity: int = 8
    ) -> AnyImage:
        algorithm = LabelBasedAngularQFZ()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega, refHue)

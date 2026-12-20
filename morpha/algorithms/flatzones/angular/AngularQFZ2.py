"""Alias of ``AngularQFZ``."""

from __future__ import annotations

from ....Image import Image
from .AngularQFZ import AngularQFZ


class AngularQFZ2(AngularQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega, connectivity: int = 8) -> Image:
        algorithm = AngularQFZ2()
        algorithm.connectivity = connectivity
        return algorithm.preprocess(img, alpha, omega)

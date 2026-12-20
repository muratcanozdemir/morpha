"""Alias of ``AngularQFZ``."""

from __future__ import annotations

from ....Image import Image
from .AngularQFZ import AngularQFZ


class AngularQFZ2(AngularQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega) -> Image:
        return AngularQFZ2().preprocess(img, alpha, omega)

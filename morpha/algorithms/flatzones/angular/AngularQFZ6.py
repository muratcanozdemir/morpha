"""Alias of ``AngularQFZ``."""

from __future__ import annotations

from ....Image import Image
from .AngularQFZ import AngularQFZ


class AngularQFZ6(AngularQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega) -> Image:
        return AngularQFZ6().preprocess(img, alpha, omega)

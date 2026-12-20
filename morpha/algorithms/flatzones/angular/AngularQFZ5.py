"""Alias of ``AngularQFZ``."""

from __future__ import annotations

from ....Image import Image
from .AngularQFZ import AngularQFZ


class AngularQFZ5(AngularQFZ):
    @staticmethod
    def invoke(img: Image, alpha, omega) -> Image:
        return AngularQFZ5().preprocess(img, alpha, omega)

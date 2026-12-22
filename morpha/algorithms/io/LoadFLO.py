"""Read a Middlebury ``.flo`` flow field as an image of flow directions in [0, 1]."""

from __future__ import annotations

import math
import struct

from ..._typing import UNSET
from ..._numerics import det_atan2
from ...Algorithm import Algorithm
from ...DoubleImage import DoubleImage
from ...GlobalException import GlobalException
from ...Image import Image


class LoadFLO(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.path: str = UNSET
        self.inputFields = "path"
        self.outputFields = "output"

    def execute(self) -> None:
        with open(self.path, "rb") as file:
            data = file.read()
        if len(data) < 12 or self._bytes2Float(data, 0) != 202021.25:
            raise GlobalException("Sanity check failed")

        width = self._bytes2Integer(data, 4)
        height = self._bytes2Integer(data, 8)
        if width <= 0 or height <= 0:
            raise GlobalException("Invalid image size")
        if len(data) != 12 + 8 * width * height:
            raise GlobalException("The file length does not match the image size")

        self.output = DoubleImage(width, height, 1)
        self.output.fill(0.0)

        x = 0
        y = 0
        i = 12
        while i < len(data):
            u = self._bytes2Float(data, i)
            v = self._bytes2Float(data, i + 4)

            self.output.setXYDouble(x, y, (det_atan2(v, u) + math.pi) / (2.0 * math.pi))

            x = (x + 1) % width
            if x % width == 0:
                y += 1

            i += 8

    @staticmethod
    def _bytes2Float(data: bytes, index: int) -> float:
        return struct.unpack_from("<f", data, index)[0]

    @staticmethod
    def _bytes2Integer(data: bytes, index: int) -> int:
        return struct.unpack_from("<i", data, index)[0]

    @staticmethod
    def invoke(path: str) -> Image:
        return LoadFLO().preprocess(path)

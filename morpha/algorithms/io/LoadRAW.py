"""Read a text file of comma-separated grey levels, one image row per line."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image


class LoadRAW(Algorithm):
    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.path: str = UNSET
        self.inputFields = "path"
        self.outputFields = "output"

    def execute(self) -> None:
        with open(self.path) as file:
            try:
                rows = [
                    [int(t) for t in line.strip().split(",") if t] for line in file if line.strip()
                ]
            except ValueError as error:
                raise GlobalException("Not a table of integer pixel values") from error
        if not rows or any(len(row) != len(rows[0]) for row in rows):
            raise GlobalException("Not a rectangular table of pixel values")
        if any(not 0 <= value <= 255 for row in rows for value in row):
            raise GlobalException("Pixel values must be from 0 to 255")
        self.output = ByteImage(len(rows[0]), len(rows))
        self.output.setByteArray(np.array(rows, dtype=np.int64).reshape(-1))

    @staticmethod
    def invoke(path: str) -> Image:
        return LoadRAW().preprocess(path)

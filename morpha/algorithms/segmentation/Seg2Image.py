"""Read a Berkeley segmentation ``.seg`` file as a label image."""

from __future__ import annotations

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ...IntegerImage import IntegerImage


class Seg2Image(Algorithm):
    def __init__(self):
        super().__init__()
        self.path: str = UNSET
        self.output: Image = UNSET
        self.inputFields = "path"
        self.outputFields = "output"

    def execute(self) -> None:
        try:
            with open(self.path) as file:
                width = -1
                height = -1
                for line in file:
                    line = line.rstrip("\n").rstrip("\r")
                    tags = line.split()
                    if not tags:
                        continue
                    if tags[0] == "width":
                        width = int(tags[1])
                    elif tags[0] == "height":
                        height = int(tags[1])
                    elif tags[0] == "data":
                        break

                if width == -1 or height == -1:
                    raise GlobalException("Could not find either width or height")

                self.output = IntegerImage(width, height, 1)

                self.output.fill(0)

                covered = [False] * (width * height)
                for line in file:
                    line = line.rstrip("\n").rstrip("\r")
                    tags = line.split()
                    if not tags:
                        continue

                    segmentId = int(tags[0])
                    row = int(tags[1])
                    col1 = int(tags[2])
                    col2 = int(tags[3])

                    if not (0 <= row < height and 0 <= col1 <= col2 < width):
                        raise GlobalException("A run lies outside the image")

                    for x in range(col1, col2 + 1):
                        self.output.setXYInt(x, row, segmentId)
                        covered[x + width * row] = True

                if not all(covered):
                    raise GlobalException("The runs do not cover every pixel")
        except GlobalException:
            raise
        except Exception as e:
            raise GlobalException("Malformed segmentation file") from e

    @staticmethod
    def invoke(path: str) -> Image:
        return Seg2Image().preprocess(path)

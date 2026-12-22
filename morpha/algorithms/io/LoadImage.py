"""Reads PNG, JPEG, TIFF and the other formats Pillow knows. Needs ``morpha[io]``."""

from __future__ import annotations

import numpy as np

from ..._typing import UNSET
from ..._interop import from_numpy
from ...Algorithm import Algorithm
from ...Image import Image
from ._pillow import pillow

# Modes whose pixels are taken as they are.
_DIRECT = ("1", "L", "LA", "RGB", "RGBA", "I", "F")


class LoadImage(Algorithm):
    """The first frame of an image file, turned upright by its EXIF orientation.

    1-bit files give a ``BooleanImage``; 8-bit gray, gray with alpha, RGB and
    RGBA give a ``ByteImage``; palette and other colour spaces are converted to
    RGB or RGBA. 16-bit gray gives a ``DoubleImage`` scaled to [0, 1], 32-bit
    integer an ``IntegerImage`` and floating point a ``DoubleImage``.

    With ``labels`` a single-channel integer file gives an ``IntegerImage`` of
    the stored sample values instead, or of the palette indices, as wanted for
    label maps.

    Pillow reads 16-bit colour files at 8 bits per channel.
    """

    def __init__(self):
        super().__init__()
        self.output: Image = UNSET
        self.path: str = UNSET
        self.labels: bool = UNSET
        self.inputFields = "path, labels"
        self.outputFields = "output"

    def execute(self) -> None:
        PILImage, ImageOps = pillow()
        with PILImage.open(self.path) as file:
            sixteen = file.mode.startswith("I;16") or (file.mode == "I" and file.format == "PNG")
            picture = ImageOps.exif_transpose(file)
            mode = picture.mode
            if mode == "P" and self.labels:
                pass  # the palette indices are the labels
            elif mode == "P":
                picture = picture.convert("RGBA" if "transparency" in picture.info else "RGB")
            elif mode == "PA":
                picture = picture.convert("RGBA")
            elif mode not in _DIRECT and not sixteen:
                picture = picture.convert("RGB")
            array = np.asarray(picture)

        if self.labels and array.ndim == 2 and mode != "F":
            array = array.astype(np.int32)
        elif sixteen:
            array = array / 65535.0
        self.output = from_numpy(array)

    @staticmethod
    def invoke(path: str, labels: bool = False) -> Image:
        return LoadImage().preprocess(path, labels)

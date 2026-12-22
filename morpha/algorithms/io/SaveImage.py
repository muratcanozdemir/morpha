"""Writes an image to a file whose format follows the extension. Needs ``morpha[io]``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..._typing import UNSET
from ...Algorithm import Algorithm
from ...BooleanImage import BooleanImage
from ...ByteImage import ByteImage
from ...GlobalException import GlobalException
from ...Image import Image
from ...IntegerImage import IntegerImage
from ._pillow import pillow

_TIFF = (".tif", ".tiff")


class SaveImage(Algorithm):
    """Saves without rescaling.

    - ``BooleanImage``, one channel: 1-bit.
    - ``ByteImage``, one to four channels: 8-bit gray, gray with alpha, RGB or
      RGBA, as far as the format allows. JPEG is lossy.
    - ``IntegerImage``, one channel: 16-bit PNG or TIFF for values in
      [0, 65535], otherwise 32-bit TIFF. Read a 16-bit label map back with
      ``LoadImage.invoke(path, labels=True)``.
    - ``DoubleImage``, one channel: 32-bit float TIFF, which rounds to single
      precision. For other formats convert to a ``ByteImage`` first.
    """

    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.path: str = UNSET
        self.outputFields = ""
        self.inputFields = "input, path"

    def execute(self) -> None:
        PILImage, _ = pillow()
        image = self.input
        suffix = Path(self.path).suffix.lower()
        channels = image.getCDim()
        array = image.to_numpy()

        if isinstance(image, ByteImage):
            if channels > 4:
                raise GlobalException("8-bit files hold at most four channels")
        elif channels != 1:
            raise GlobalException("Only a ByteImage can be saved with several channels")
        elif isinstance(image, IntegerImage):
            fits = array.min() >= 0 and array.max() <= 65535
            if suffix not in (".png", *_TIFF) or not (fits or suffix in _TIFF):
                raise GlobalException(
                    "save an IntegerImage as TIFF, or as PNG if its values are in [0, 65535]"
                )
            if fits:
                array = array.astype(np.uint16)
        elif not isinstance(image, BooleanImage):
            if suffix not in _TIFF:
                raise GlobalException("save a DoubleImage as TIFF, or convert it to a ByteImage")
            array = array.astype(np.float32)

        PILImage.fromarray(array).save(self.path)

    @staticmethod
    def invoke(image: Image | np.ndarray, path: str) -> None:
        SaveImage().preprocess(image, path)

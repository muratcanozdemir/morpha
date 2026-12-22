"""Conversion between NumPy arrays and images."""

from __future__ import annotations

import numpy as np

from ._numerics import INT_MAX, INT_MIN
from .BooleanImage import BooleanImage
from .ByteImage import ByteImage
from .DoubleImage import DoubleImage
from .GlobalException import GlobalException
from .Image import Image
from .IntegerImage import IntegerImage


def from_numpy(array) -> Image:
    """A new image holding a copy of ``array``, shaped ``(height, width)`` or
    ``(height, width, channels)``.

    The dtype picks the image class, and values are stored unchanged:

    - ``bool``: ``BooleanImage``
    - ``uint8``: ``ByteImage``
    - other integers: ``IntegerImage``; every value must fit in int32
    - floating point: ``DoubleImage``

    ``IntegerImage`` suits label maps. Algorithms that read it as intensities
    spread the whole int32 range over [0, 1], so pass 16-bit intensities as
    floats instead, for instance ``array / 65535``.
    """
    array = np.asarray(array)
    if array.ndim not in (2, 3) or array.size == 0:
        raise GlobalException(
            f"expected a non-empty (height, width[, channels]) array, got shape {array.shape}"
        )
    height, width = array.shape[:2]
    cdim = array.shape[2] if array.ndim == 3 else 1
    flat = array.ravel(order="C")

    image: Image
    if array.dtype == np.bool_:
        image = BooleanImage(width, height, cdim)
        image.setBooleanArray(flat)
    elif array.dtype == np.uint8:
        image = ByteImage(width, height, cdim)
        image.setByteArray(flat)
    elif np.issubdtype(array.dtype, np.integer):
        if int(flat.min()) < INT_MIN or int(flat.max()) > INT_MAX:
            raise GlobalException("integer values must fit in int32")
        image = IntegerImage(width, height, cdim)
        image.setIntArray(flat.astype(np.int64))
    elif np.issubdtype(array.dtype, np.floating):
        image = DoubleImage(width, height, cdim)
        image.setDoubleArray(flat.astype(np.float64))
    else:
        raise GlobalException(f"unsupported dtype {array.dtype}")
    return image

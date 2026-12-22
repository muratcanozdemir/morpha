"""What a type checker infers from ``invoke``. ``mypy`` checks this; pytest does not run it."""

from typing import assert_type

import numpy as np

from morpha.BooleanImage import BooleanImage
from morpha.ByteImage import ByteImage
from morpha.algorithms.mm.gray import GErosion
from morpha.algorithms.segmentation import OtsuThreshold
from morpha.util.se.FlatSE import FlatSE


def check(image: ByteImage, array: np.ndarray, se: FlatSE) -> None:
    assert_type(OtsuThreshold.invoke(image), BooleanImage)
    assert_type(OtsuThreshold.invoke(array), np.ndarray)
    GErosion.invoke(image, se).getXDim()
    GErosion.invoke(array, se).astype(np.uint8)

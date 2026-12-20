"""Inputs an algorithm cannot handle raise GlobalException, not an internal error."""

import importlib

import numpy as np
import pytest

from morpha import ByteImage, DoubleImage, GlobalException, IntegerImage, from_numpy
from morpha.util.se.FlatSE import FlatSE


def algorithm(path):
    return getattr(importlib.import_module(f"morpha.algorithms.{path}"), path.rsplit(".", 1)[1])


GRAY = from_numpy(np.arange(64, dtype=np.uint8).reshape(8, 8))
RGB = from_numpy(np.arange(192, dtype=np.uint8).reshape(8, 8, 3))
BLANK = from_numpy(np.zeros((8, 8), np.uint8))
SQUARE = from_numpy(np.pad(np.full((20, 20), 255, np.uint8), 20))
LABELS = IntegerImage(8, 8)


@pytest.mark.parametrize(
    "path, args",
    [
        ("plants.Angles", (BLANK,)),
        ("plants.Angles", (SQUARE,)),
        ("geometric.ImageCentroid", (BLANK,)),
        ("shape.BasicShapeStatistics", (BLANK,)),
        ("shape.Dispersion", (BLANK,)),
        ("shape.MeanDistanceToCentroid", (BLANK,)),
        ("shape.VarianceOfDistanceToCentroid", (BLANK,)),
        ("color.AutoCorrelogramHSY733", (RGB,)),
        ("color.AutoCorrelogramHSY733", (GRAY,)),
        ("histogram.HSY733Histogram", (RGB, False)),
        ("histogram.HSY744Histogram", (RGB, False)),
        ("histogram.HSY833Histogram", (RGB, False)),
        ("mm.multi.MHSYMaxGradient", (GRAY, FlatSE.square(3))),
        ("mm.multi.MSaturationWeightedColorGradient", (GRAY, FlatSE.square(3))),
        ("segmentation.BorderToDominantNeighborLabel", (GRAY,)),
        ("segmentation.LabelsToMeanHue", (GRAY, GRAY)),
        ("segmentation.LabelsToMeanValue", (GRAY, GRAY)),
        ("segmentation.MP", (GRAY, LABELS)),
        ("segmentation.MP", (LABELS, GRAY)),
        ("segmentation.NumberOfSingletons", (GRAY,)),
        ("segmentation.OSR", (GRAY, LABELS)),
        ("segmentation.SuperposeBorders", (GRAY, GRAY, [255])),
        ("frequential.IDFT2D", (DoubleImage(8, 8, 3), DoubleImage(8, 8, 3))),
        ("frequential.IFFT", (DoubleImage(8, 8), DoubleImage(4, 4))),
        ("shape.FPFT", (ByteImage(1, 1),)),
    ],
)
def test_bad_input_raises_global_exception(path, args):
    with pytest.raises(GlobalException):
        algorithm(path).invoke(*args)

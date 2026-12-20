"""Inputs an algorithm cannot handle raise GlobalException, not an internal error."""

import importlib

import numpy as np
import pytest

from morpha import BooleanImage, ByteImage, DoubleImage, GlobalException, IntegerImage, from_numpy
from morpha.algorithms.histogram.CustomHistogram import CustomHistogram
from morpha.algorithms.linear.Gabor import Gabor
from morpha.algorithms.linear.RotationInvariantGabor import RotationInvariantGabor
from morpha.algorithms.mm.gray.GLambdaLeveling import GLambdaLeveling
from morpha.algorithms.mm.gray.geo.FastGrayReconstruction import FastGrayReconstruction
from morpha.algorithms.mm.multi.MLambdaLeveling import MLambdaLeveling
from morpha.algorithms.mm.multi.geo.MFastReconstruction import MFastReconstruction
from morpha.algorithms.plants.DominantPointsCharacterization import DominantPointsCharacterization
from morpha.algorithms.segmentation.BorderToDominantNeighborLabel import BorderToDominantNeighborLabel
from morpha.algorithms.shape.AngleCodeHistogram import AngleCodeHistogram
from morpha.algorithms.shape.EdgeBackForeRatioHistogram import EdgeBackForeRatioHistogram
from morpha.algorithms.shape.FourierDescriptor import FourierDescriptor
from morpha.algorithms.shape.MultiScaleCCCount import MultiScaleCCCount
from morpha.algorithms.statistical.ContrastRatio import ContrastRatio
from morpha.algorithms.texture.CCBasedAreaProfile import CCBasedAreaProfile
from morpha.algorithms.texture.ExtendedMorphologicalCovariance import ExtendedMorphologicalCovariance
from morpha.util.ordering.Lexico import Lexico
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
        ("mm.gray.adaptive.AClosing", (GRAY, FlatSE.square(3))),
        ("mm.gray.adaptive.ADilation", (GRAY, FlatSE.square(3))),
        ("mm.gray.adaptive.AErosion", (GRAY, [[FlatSE.square(3)]])),
        ("mm.gray.adaptive.AOpening", (GRAY, FlatSE.square(3))),
        ("mm.gray.floating.FloatingCovariance", (BLANK, 3, 1)),
        ("mm.gray.floating.FloatingOpeningBasedCovariance", (BLANK, 3, 1)),
        ("shape.AngleCodeHistogram", (from_numpy(np.full((1, 1), 255, np.uint8)), 8, 1.0)),
        ("statistical.ReversePCA", (RGB, [[1.0]], [0.0])),
    ],
)
def test_bad_input_raises_global_exception(path, args):
    with pytest.raises(GlobalException):
        algorithm(path).invoke(*args)


@pytest.mark.parametrize("variant", ["733", "744", "833"])
def test_hsy_histograms_accept_every_quantised_colour(variant):
    rgb = np.random.default_rng(0).integers(0, 256, (64, 64, 3)).astype(np.uint8)
    hsy = algorithm("conversion.RGB2HSY").invoke(from_numpy(rgb))
    quantised = algorithm(f"conversion.NonUniformHSY{variant}").invoke(hsy)
    histogram = algorithm(f"histogram.HSY{variant}Histogram").invoke(quantised, False)
    assert sum(histogram) == 64 * 64


@pytest.mark.parametrize("other", [(5, 4), (12, 9), (9, 11)])
def test_second_image_must_have_the_same_dimensions(other):
    image, wrong = ByteImage(9, 12), ByteImage(*other)
    mask = BooleanImage(*other)
    se, order = FlatSE.square(3), Lexico()
    for call in (
        lambda: ContrastRatio.invoke(image, mask),
        lambda: GLambdaLeveling.invoke(image, wrong, se, 8),
        lambda: MLambdaLeveling.invoke(image, wrong, se, order, 8),
        lambda: FastGrayReconstruction.invoke(image, wrong, 1, False),
        lambda: MFastReconstruction.invoke(image, wrong, 1, False, order),
    ):
        with pytest.raises(GlobalException, match="same dimensions"):
            call()


@pytest.mark.parametrize(
    "call",
    [
        lambda i: AngleCodeHistogram.invoke(i, 0, 0.1),
        lambda i: CCBasedAreaProfile.invoke(i, 0),
        lambda i: MultiScaleCCCount.invoke(i, 0, 1, 3),
        lambda i: EdgeBackForeRatioHistogram.invoke(i, 0, 3),
        lambda i: DominantPointsCharacterization.invoke(i, 0),
        lambda i: CustomHistogram.invoke(i, False, -1),
        lambda i: FourierDescriptor.invoke(i, -1),
        lambda i: ExtendedMorphologicalCovariance.invoke(i, 0),
        lambda i: Gabor.invoke(i, 0.0, [0.0], 0.0, 0.5, 1.0, 3, 3),
        lambda i: Gabor.invoke(i, 1.0, [0.0], 0.0, 0.5, 0.0, 3, 3),
        lambda i: RotationInvariantGabor.invoke(i, 1.0, [0.0], 0.0, 0.5, 1.0, 0, 3),
        lambda i: i.getChannel(1),
        lambda i: i.getChannel(-1),
        lambda i: BorderToDominantNeighborLabel.invoke(i),
        lambda i: BorderToDominantNeighborLabel.invoke(DoubleImage(i.getXDim(), i.getYDim())),
    ],
)
def test_out_of_range_arguments_are_rejected(call):
    with pytest.raises(GlobalException):
        call(ByteImage(8, 8))

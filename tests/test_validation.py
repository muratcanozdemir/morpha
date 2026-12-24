"""Inputs an algorithm cannot handle raise GlobalException, not an internal error."""

import importlib
import struct

import numpy as np
import pytest

from morpha import (
    BooleanImage,
    ByteImage,
    DoubleImage,
    GlobalException,
    IntegerImage,
    Point,
    from_numpy,
)
from morpha.algorithms.arithmetic.Equal import Equal
from morpha.algorithms.geometric import Crop, Resample, ToPolar
from morpha.algorithms.histogram import Equalization, Histogram, Histogram2Image
from morpha.algorithms.histogram.CustomHistogram import CustomHistogram
from morpha.algorithms.io import LoadFLO, LoadRAW
from morpha.algorithms.mm.gray.connected.maxtree import MaxTree
from morpha.algorithms.mm.multi.geo import MReconstructionByDilation
from morpha.algorithms.segmentation import LabelsToMeanValue, OtsuThreshold, Seg2Image, Watershed
from morpha.algorithms.linear.Gabor import Gabor
from morpha.algorithms.mm.gray.GLambdaLeveling import GLambdaLeveling
from morpha.algorithms.mm.gray.geo.FastGrayReconstruction import FastGrayReconstruction
from morpha.algorithms.mm.gray.GMedianImage import GMedianImage
from morpha.algorithms.mm.gray.geo.GReconstructionByDilation import GReconstructionByDilation
from morpha.algorithms.mm.gray.geo.GReconstructionByErosion import GReconstructionByErosion
from morpha.algorithms.mm.multi.MLambdaLeveling import MLambdaLeveling
from morpha.algorithms.mm.multi.geo.MFastReconstruction import MFastReconstruction
from morpha.algorithms.plants.DominantPointsCharacterization import DominantPointsCharacterization
from morpha.algorithms.segmentation.BorderToDominantNeighborLabel import (
    BorderToDominantNeighborLabel,
)
from morpha.algorithms.shape.AngleCodeHistogram import AngleCodeHistogram
from morpha.algorithms.shape.EdgeBackForeRatioHistogram import EdgeBackForeRatioHistogram
from morpha.algorithms.shape.FourierDescriptor import FourierDescriptor
from morpha.algorithms.shape.MultiScaleCCCount import MultiScaleCCCount
from morpha.algorithms.geometric.Rotation import Rotation
from morpha.algorithms.mm.gray.adaptive import ComputeSEs
from morpha.algorithms.segmentation.HysteresisThreshold import HysteresisThreshold
from morpha.algorithms.noise import Gaussian, SaltAndPepper
from morpha.algorithms.mm.gray import GDilation
from morpha.algorithms.segmentation.Threshold import Threshold
from morpha.algorithms.texture.OrientationHistogram import OrientationHistogram
from morpha.algorithms.texture.OrientationMap import OrientationMap
from morpha.util.se.FlatSE import FlatSE
from morpha.util.Tools import Tools
from morpha.algorithms.plants import Angles, VeinProfile
from morpha.algorithms.texture.OrderedAngularVolumesHistogram import (
    OrderedAngularVolumesHistogram,
)
from morpha.algorithms.statistical.ContrastRatio import ContrastRatio
from morpha.algorithms.texture.CCBasedAreaProfile import CCBasedAreaProfile
from morpha.algorithms.texture.ExtendedMorphologicalCovariance import (
    ExtendedMorphologicalCovariance,
)
from morpha.util.ordering.Lexico import Lexico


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
        lambda: FastGrayReconstruction.invoke(image, wrong, 8, False),
        lambda: MFastReconstruction.invoke(image, wrong, 8, False, order),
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
        lambda i: i.getChannel(1),
        lambda i: i.getChannel(-1),
        lambda i: BorderToDominantNeighborLabel.invoke(i),
        lambda i: BorderToDominantNeighborLabel.invoke(DoubleImage(i.getXDim(), i.getYDim())),
    ],
)
def test_out_of_range_arguments_are_rejected(call):
    with pytest.raises(GlobalException):
        call(ByteImage(8, 8))


@pytest.mark.parametrize(
    "invoke",
    [
        lambda img: Histogram.invoke(img, False),
        OtsuThreshold.invoke,
        Equalization.invoke,
        MaxTree.invoke,
        Watershed.invoke,
    ],
)
def test_values_outside_the_byte_range(invoke):
    with pytest.raises(GlobalException, match="byte range"):
        invoke(from_numpy(np.array([[-0.5, 0.25], [0.75, 1.5]])))


def test_reconstruction_rejects_nan_instead_of_looping():
    image = from_numpy(np.array([[0.0, np.nan], [0.0, 0.0]]))
    with pytest.raises(GlobalException, match="NaN"):
        MReconstructionByDilation.invoke(image, FlatSE.square(3), image, Lexico())


@pytest.mark.parametrize("labels", [np.zeros((2, 2)), np.zeros((2, 2, 3), np.int32)])
def test_label_images_must_be_single_channel_integers(labels):
    with pytest.raises(GlobalException, match="label image"):
        LabelsToMeanValue.invoke(from_numpy(labels), from_numpy(np.zeros((2, 2))))


def test_negative_and_large_labels():
    labels = from_numpy(np.array([[-7, -7], [2**31 - 1, 2**31 - 1]], np.int32))
    image = from_numpy(np.array([[0.0, 1.0], [0.25, 0.75]]))
    means = LabelsToMeanValue.invoke(labels, image).to_numpy()
    assert means.tolist() == [[0.5, 0.5], [0.5, 0.5]]


def test_get_channel_keeps_integer_values():
    values = np.array([[-2560, -5], [65535, 2**31 - 1]], np.int32)
    assert np.array_equal(from_numpy(values).getChannel(0).to_numpy(), values)


def test_set_channel_keeps_double_values_and_checks_its_arguments():
    image, channel = DoubleImage(2, 2, 3), from_numpy(np.full((2, 2), 0.5))
    image.setChannel(channel, 1)
    assert image.to_numpy()[0, 0].tolist() == [0.0, 0.5, 0.0]
    with pytest.raises(GlobalException):
        image.setChannel(channel, -1)
    with pytest.raises(GlobalException):
        image.setChannel(DoubleImage(3, 2), 0)


def test_interpolated_read_just_below_a_pixel():
    image = from_numpy(np.arange(9.0).reshape(3, 3))
    assert image.pgetXYCDouble(1 - 1e-9, 0, 0) == 1.0


@pytest.mark.parametrize(
    "invoke",
    [
        lambda img: Resample.invoke(img, 0.1, 1.0, 0),
        ToPolar.invoke,
        lambda img: Crop.invoke(img, Point(0, 0), Point(0, 1)),
    ],
)
def test_empty_outputs(invoke):
    with pytest.raises(GlobalException):
        invoke(ByteImage(1, 1))


def test_histogram_to_image_needs_whole_channels():
    with pytest.raises(GlobalException):
        Histogram2Image.invoke([1.0] * 255)


@pytest.mark.parametrize(
    "reader, content",
    [
        (LoadRAW, b"1,2\n3,300\n"),
        (LoadRAW, b"1,x\n"),
        (LoadFLO, struct.pack("<fii", 202021.25, 2, 1) + bytes(8)),
        (LoadFLO, struct.pack("<fii", 202021.25, 1, 1) + bytes(16)),
        (LoadFLO, b"PIEH"),
        (Seg2Image, b"width 2\nheight 2\ndata\n0 0 0 2\n1 1 1 1\n"),
    ],
)
def test_damaged_files(tmp_path, reader, content):
    path = tmp_path / "file"
    path.write_bytes(content)
    with pytest.raises(GlobalException):
        reader.invoke(str(path))


def test_seg_file_with_blank_lines(tmp_path):
    path = tmp_path / "file.seg"
    path.write_text("width 2\nheight 1\ndata\n3 0 0 1\n\n")
    assert Seg2Image.invoke(str(path)).to_numpy().tolist() == [[3, 3]]


def test_histogram_to_image_takes_an_array():
    assert Histogram2Image.invoke(np.ones(256)).getXDim() == 256


def test_non_finite_arguments_and_pixels_raise():
    mask = ByteImage(9, 9)
    mask.fill(255)
    holed = DoubleImage(5, 5)
    holed.fill(np.nan)
    for call in (
        lambda: Rotation.invoke(mask, float("nan"), Rotation.NEAREST_NEIGHBOR),
        lambda: AngleCodeHistogram.invoke(mask, 4, float("nan")),
        lambda: OrientationHistogram.invoke(holed, 4, 3),
    ):
        with pytest.raises(GlobalException):
            call()


def test_thresholding_a_colour_image_needs_one_channel_at_a_time():
    with pytest.raises(GlobalException, match="single-channel"):
        OtsuThreshold.invoke(from_numpy(np.zeros((3, 3, 3), np.uint8)))


@pytest.mark.parametrize(
    "call",
    [
        lambda img: Gaussian.invoke(img, -0.1),
        lambda img: Gaussian.invoke(img, float("nan")),
        lambda img: SaltAndPepper.invoke(img, 1.5),
        lambda img: SaltAndPepper.invoke(img, float("nan")),
        lambda img: VeinProfile.invoke(img, 0, 3, 1),
        lambda img: VeinProfile.invoke(img, 2, 0, 1),
        lambda img: VeinProfile.invoke(img, 2, 3, -1),
        lambda img: OrderedAngularVolumesHistogram.invoke(img, 0),
        lambda img: EdgeBackForeRatioHistogram.invoke(img, 4, 0),
        lambda img: ComputeSEs.invoke(img, 0),
    ],
)
def test_arguments_out_of_range_raise(call):
    img = ByteImage(8, 8)
    img.setByteArray(np.full(64, 255))
    with pytest.raises(GlobalException):
        call(img)


def test_leaf_angles_need_something_besides_the_stalk():
    line = np.zeros((50, 80), dtype=bool)
    line[25, 5:75] = True
    img = BooleanImage(80, 50)
    img.setBooleanArray(line.ravel())
    with pytest.raises(GlobalException):
        Angles.invoke(img)


def test_infinite_pixels_are_equal_to_themselves():
    values = np.array([[0.5, np.inf, -np.inf]])
    assert Equal.invoke(values, values.copy())
    assert not Equal.invoke(values, -values)
    assert not Equal.invoke(np.array([[np.nan]]), np.array([[np.nan]]))


@pytest.mark.parametrize(
    "invoke",
    [
        lambda img, mask: GReconstructionByDilation.invoke(img, FlatSE.square(3), mask),
        lambda img, mask: GReconstructionByErosion.invoke(img, FlatSE.square(3), mask),
        GMedianImage.invoke,
    ],
)
def test_iterations_end_on_infinite_pixels(invoke):
    img = np.zeros((5, 5))
    img[2, 2] = np.inf
    assert invoke(img, img.copy()).shape == img.shape


@pytest.mark.parametrize(
    "path",
    [
        "linear.Sobel",
        "statistical.Mean",
        "frequential.FFT",
        "mm.gray.geo.GFillHole",
        "mm.gray.connected.maxtree.MaxTree",
        "flatzones.gray.GrayQFZ",
    ],
)
def test_images_without_pixels_raise(path):
    invoke = algorithm(path).invoke
    arguments = (5,) if path.endswith("QFZ") else ()
    with pytest.raises(GlobalException, match="no pixels"):
        invoke(ByteImage(0, 0), *arguments)


@pytest.mark.parametrize("ratio", [0.0, -1.0, float("nan"), float("inf")])
def test_resample_needs_finite_positive_ratios(ratio):
    for ratios in ((ratio, 1.0), (1.0, ratio)):
        with pytest.raises(GlobalException, match="ratio"):
            Resample.invoke(GRAY, *ratios, 0)


@pytest.mark.parametrize(
    "path, arguments",
    [
        ("texture.LineGranulometry", (-1, 1)),
        ("texture.AreaGranulometry", (2, 0, 1)),
        ("texture.CircularGranulometry", (0, 1, 1)),
        ("texture.MorphologicalCovariance", (-1,)),
        ("texture.MultiCircleFFTCovariance", (2, 1, 0)),
        ("texture.SmoothnessFactor", (0,)),
        ("mm.gray.floating.FloatingCovariance", (2, -1)),
        ("shape.CircularWidthFactor", (0,)),
        ("shape.MultiScaleCCCount", (2, -1, 3)),
    ],
)
def test_sizes_and_counts_out_of_range_raise(path, arguments):
    with pytest.raises(GlobalException, match="must be at least"):
        algorithm(path).invoke(GRAY, *arguments)


def test_image_with_no_channels_is_rejected():
    with pytest.raises(GlobalException, match="no pixels"):
        GDilation.invoke(ByteImage(3, 3, 0), FlatSE.square(3))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinity_equals_itself(value):
    assert Tools.cmpr(value, value) == 0
    assert Threshold.invoke(np.array([[value]]), value)[0, 0]


@pytest.mark.parametrize("operator", [OrientationMap, OrientationHistogram])
def test_orientations_need_finite_pixels(operator):
    pixels = np.zeros((5, 5))
    pixels[2, 2] = np.inf
    args = (pixels, 3) if operator is OrientationMap else (pixels, 4, 3)
    with pytest.raises(GlobalException, match="infinite"):
        operator.invoke(*args)


def test_a_size_too_large_to_hold_raises_memory_error():
    """The native kernel must report this, not abort the interpreter."""
    with pytest.raises(MemoryError):
        ComputeSEs.invoke(np.zeros((11, 13), np.uint8), 100_000_000)


@pytest.mark.parametrize(
    "path, arguments, name",
    [
        ("statistical.Moment", (-1, 0), "momentX"),
        ("statistical.CentralMoment", (0, -1), "momentY"),
        ("statistical.Normalize", (0.5, -0.1), "sdev"),
        ("shape.DominantPointsDetection", (-1.0,), "epsilon"),
        ("shape.AngleCodeHistogram", (8, -0.5), "fractionOfPerimeter"),
    ],
)
def test_negative_orders_and_tolerances_raise(path, arguments, name):
    with pytest.raises(GlobalException, match=f"{name} must be at least"):
        algorithm(path).invoke(GRAY, *arguments)


def test_nan_inside_a_list_argument_is_rejected():
    with pytest.raises(GlobalException, match="orientations must not be NaN"):
        algorithm("linear.Gabor").invoke(GRAY, 4.0, [0.0, np.nan], 0.0, 0.5, 1.0, 5, 5)


@pytest.mark.parametrize("turns", [1, -2, 10**12])
def test_rotation_ignores_whole_turns(turns):
    rotate = algorithm("geometric.Rotation").invoke
    pixels = np.arange(30, dtype=np.uint8).reshape(5, 6)
    assert np.array_equal(rotate(pixels, 360.0 * turns + 30.0, 1), rotate(pixels, 30.0, 1))


def test_angle_code_histogram_takes_at_most_every_contour_point():
    histogram = algorithm("shape.AngleCodeHistogram").invoke
    pixels = np.zeros((9, 9), np.uint8)
    pixels[2:7, 2:7] = 255
    assert histogram(pixels, 8, 1e308) == histogram(pixels, 8, 1.0)


@pytest.mark.parametrize("scale", [1e101, 1e200, 1e308])
def test_orientations_do_not_depend_on_the_scale_of_huge_pixels(scale):
    pixels = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], (9, 9))
    pixels[0, 0] = 1.0
    np.testing.assert_allclose(
        OrientationMap.invoke(pixels * scale, 3), OrientationMap.invoke(pixels, 3), atol=1e-12
    )


@pytest.mark.parametrize(
    "path, arguments",
    [
        ("flatzones.gray.GrayQFZ", (0, 0)),
        ("flatzones.gray.GrayQFZLocalRanges", (0, 0)),
        ("segmentation.MarkerBasedWatershed", ()),
        ("logical.Quantization", (4,)),
        ("mm.gray.adaptive.ComputeSEs", (1,)),
        ("hough.HoughTransformLine", ()),
        ("hough.HoughTransformCircle", ()),
        ("histogram.Histogram", (False,)),
    ],
)
def test_byte_readers_reject_nan_pixels(path, arguments):
    pixels = np.array([[0.0, 0.5, np.nan, 1.0]])
    with pytest.raises(GlobalException, match="NaN"):
        algorithm(path).invoke(pixels, *arguments)


@pytest.mark.parametrize(
    "path, arguments",
    [
        ("flatzones.color.ColorQFZRGBMarginal", (0, 0)),
        ("conversion.RGB2XYZ", ()),
        ("conversion.RGB2RGB64", ()),
        ("conversion.NonUniformHSY733", ()),
        ("texture.MultiTextonHistogram", ()),
        ("segmentation.MeanShift", (2.0, 2.0)),
    ],
)
def test_colour_byte_readers_reject_pixels_outside_the_byte_range(path, arguments):
    with pytest.raises(GlobalException, match="byte range"):
        algorithm(path).invoke(np.full((3, 3, 3), 2.0), *arguments)


@pytest.mark.parametrize(
    "path, arguments, name",
    [
        ("histogram.Histogram", (False, 2.5), "levels"),
        ("mm.gray.GRankFilter", (FlatSE.square(3), 2.5), "rank"),
        ("shape.FourierDescriptor", (2.5,), "coeffs"),
        ("logical.Quantization", (2.5,), "bit"),
    ],
)
def test_fractions_are_rejected_where_an_integer_belongs(path, arguments, name):
    pixels = np.full((5, 5), 200, np.uint8)
    with pytest.raises(GlobalException, match=f"{name} must be an integer"):
        algorithm(path).invoke(pixels, *arguments)


def test_hysteresis_thresholds_may_lie_outside_the_unit_range():
    pixels = np.array([[0.0, 2.5, 3.5, 0.0, 2.5]])
    kept = HysteresisThreshold.invoke(pixels, 2.0, 3.0)
    assert kept.tolist() == [[0.0, 1.0, 1.0, 0.0, 0.0]]

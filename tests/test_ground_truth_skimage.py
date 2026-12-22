"""Results compared with scikit-image and SciPy."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import (
    bools,
    byte_image,
    double_image,
    doubles,
    ints,
    mask_image,
    pixels,
    same_partition,
)

from morpha import Point
from morpha.algorithms.conversion.RGB2XYZ import RGB2XYZ
from morpha.algorithms.conversion.RGB2YUV import RGB2YUV
from morpha.algorithms.conversion.XYZ2LAB import XYZ2LAB
from morpha.algorithms.conversion.XYZ2RGB import XYZ2RGB
from morpha.algorithms.conversion.YUV2RGB import YUV2RGB
from morpha.algorithms.flatzones.gray.GrayFZ import GrayFZ
from morpha.algorithms.geometric.ConvexHull import ConvexHull
from morpha.algorithms.geometric.Flip import Flip
from morpha.algorithms.geometric.ImageCentroid import ImageCentroid
from morpha.algorithms.geometric.KeepLargestCC import KeepLargestCC
from morpha.algorithms.geometric.Rotation import Rotation
from morpha.algorithms.histogram.ContrastStretch import ContrastStretch
from morpha.algorithms.histogram.Equalization import Equalization
from morpha.algorithms.histogram.Histogram import Histogram
from morpha.algorithms.hough.HoughTransformCircle import HoughTransformCircle
from morpha.algorithms.hough.HoughTransformLine import HoughTransformLine
from morpha.algorithms.linear.Canny import Canny
from morpha.algorithms.linear.Convolution import Convolution
from morpha.algorithms.linear.Laplacian import Laplacian
from morpha.algorithms.linear.MeanFilter import MeanFilter
from morpha.algorithms.linear.Sobel import Sobel
from morpha.algorithms.mm.binary import BClosing, BDilation, BErosion, BOpening
from morpha.algorithms.mm.binary.attribute.BAreaClosing import BAreaClosing
from morpha.algorithms.mm.binary.attribute.BAreaOpening import BAreaOpening
from morpha.algorithms.mm.binary.DistanceTransform import DistanceTransform
from morpha.algorithms.mm.binary.EuclideanDistanceTransform import EuclideanDistanceTransform
from morpha.algorithms.mm.binary.SignedEuclideanDistanceTransform import (
    SignedEuclideanDistanceTransform,
)
from morpha.algorithms.mm.binary.geo.BClearBorderObjects import BClearBorderObjects
from morpha.algorithms.mm.binary.geo.BFillHole import BFillHole
from morpha.algorithms.mm.gray import (
    GBotHat,
    GClosing,
    GDilation,
    GErosion,
    GGradient,
    GOpening,
    GRankFilter,
    GTopHat,
)
from morpha.algorithms.mm.gray.connected.GAreaClosing import GAreaClosing
from morpha.algorithms.mm.gray.connected.GAreaOpening import GAreaOpening
from morpha.algorithms.mm.gray.geo.GFillHole import GFillHole
from morpha.algorithms.mm.gray.geo.GHMinima import GHMinima
from morpha.algorithms.mm.gray.geo.GReconstructionByDilation import GReconstructionByDilation
from morpha.algorithms.mm.gray.geo.GReconstructionByErosion import GReconstructionByErosion
from morpha.algorithms.mm.gray.geo.GRegionalMaxima import GRegionalMaxima
from morpha.algorithms.mm.gray.geo.GRegionalMinima import GRegionalMinima
from morpha.algorithms.mm.gray.nonflat.GNFDilation import GNFDilation
from morpha.algorithms.mm.gray.nonflat.GNFErosion import GNFErosion
from morpha.algorithms.segmentation.HysteresisThreshold import HysteresisThreshold
from morpha.algorithms.segmentation.MarkerBasedWatershed import MarkerBasedWatershed
from morpha.algorithms.segmentation.Otsu import Otsu
from morpha.algorithms.segmentation.OtsuThreshold import OtsuThreshold
from morpha.algorithms.segmentation.Watershed import Watershed
from morpha.algorithms.shape.Compactness import Compactness
from morpha.algorithms.shape.ConnectedComponents import ConnectedComponents
from morpha.algorithms.shape.ConvexAreaRatio import ConvexAreaRatio
from morpha.algorithms.statistical.CentralMoment import CentralMoment
from morpha.algorithms.statistical.InvariantMoment import InvariantMoment
from morpha.algorithms.statistical.Kurtosis import Kurtosis
from morpha.algorithms.statistical.Mean import Mean
from morpha.algorithms.statistical.Moment import Moment
from morpha.algorithms.statistical.PCA import PCA
from morpha.algorithms.statistical.SDev import SDev
from morpha.algorithms.statistical.Skewness import Skewness
from morpha.algorithms.statistical.Variance import Variance
from morpha.algorithms.texture.AreaGranulometry import AreaGranulometry
from morpha.algorithms.texture.LineGranulometry import LineGranulometry
from morpha.util.se.FlatSE import FlatSE
from morpha.util.se.NonFlatSE import NonFlatSE

ndi = reference("scipy.ndimage")
stats = reference("scipy.stats")
morphology = reference("skimage.morphology")
measure = reference("skimage.measure")
color = reference("skimage.color")
exposure = reference("skimage.exposure")
filters = reference("skimage.filters")
segmentation = reference("skimage.segmentation")

RNG = np.random.default_rng(11)
feature = reference("skimage.feature")
CROSS = ndi.generate_binary_structure(2, 1)
SQUARE = np.ones((3, 3), dtype=bool)


def grey(shape=(17, 23), levels=256) -> np.ndarray:
    return RNG.integers(0, levels, shape).astype(np.uint8)


def smooth(shape=(24, 31)) -> np.ndarray:
    """Grey levels with extended plateaus, extrema and basins."""
    f = ndi.gaussian_filter(RNG.random(shape), 1.5)
    return (np.round((f - f.min()) / np.ptp(f) * 12) * 20).astype(np.uint8)


def blobs(shape=(25, 29), density=0.55) -> np.ndarray:
    return RNG.random(shape) < density


def footprint(se: FlatSE) -> np.ndarray:
    offsets = [(p.x, p.y) for p in se.getCoords()]
    r = max(max(abs(x), abs(y)) for x, y in offsets)
    out = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
    for x, y in offsets:
        out[y + r, x + r] = True
    return out


SES = [FlatSE.square(3), FlatSE.cross(3), FlatSE.square(5), FlatSE.disk(3)]


# -- morphology -------------------------------------------------------------


@pytest.mark.parametrize("se", SES)
def test_grey_morphology(se):
    f, fp = grey(), footprint(se)
    img = byte_image(f)

    def dilate(g):
        return ndi.grey_dilation(g.astype(int), footprint=fp, mode="constant", cval=0)

    def erode(g):
        return ndi.grey_erosion(g.astype(int), footprint=fp, mode="constant", cval=255)

    want = {
        GDilation: dilate(f),
        GErosion: erode(f),
        GOpening: dilate(erode(f)),
        GClosing: erode(dilate(f)),
        GGradient: dilate(f) - erode(f),
        GTopHat: f.astype(int) - dilate(erode(f)),
        GBotHat: erode(dilate(f)) - f.astype(int),
    }
    for op, expected in want.items():
        assert np.array_equal(pixels(op.invoke(img, se)), expected), op.__name__


@pytest.mark.parametrize("se", SES)
def test_binary_morphology(se):
    f, fp = blobs(), footprint(se)
    img = mask_image(f)

    def dilate(g):
        return ndi.binary_dilation(g, fp, border_value=0)

    def erode(g):
        return ndi.binary_erosion(g, fp, border_value=1)

    for op, expected in [
        (BDilation, dilate(f)),
        (BErosion, erode(f)),
        (BOpening, dilate(erode(f))),
        (BClosing, erode(dilate(f))),
    ]:
        assert np.array_equal(bools(op.invoke(img, se)), expected), op.__name__


@pytest.mark.parametrize("rank", [0, 3, 8])
def test_rank_filter(rank):
    f = grey()
    got = pixels(GRankFilter.invoke(byte_image(f), FlatSE.square(3), rank))
    assert np.array_equal(got, ndi.rank_filter(f, rank, size=3, mode="nearest"))


@pytest.mark.parametrize("se,fp", [(FlatSE.square(3), SQUARE), (FlatSE.cross(3), CROSS)])
def test_reconstruction(se, fp):
    mask = smooth()
    lower = np.where(blobs(mask.shape, 0.05), mask, 0).astype(np.uint8)
    upper = np.where(blobs(mask.shape, 0.05), mask, 255).astype(np.uint8)
    got = GReconstructionByDilation.invoke(byte_image(lower), se, byte_image(mask))
    want = morphology.reconstruction(lower, mask, method="dilation", footprint=fp)
    assert np.array_equal(pixels(got), want)
    got = GReconstructionByErosion.invoke(byte_image(upper), se, byte_image(mask))
    want = morphology.reconstruction(upper, mask, method="erosion", footprint=fp)
    assert np.array_equal(pixels(got), want)


def test_h_minima_and_regional_extrema():
    f = smooth()
    h = 40
    want = morphology.reconstruction(np.minimum(f.astype(int) + h, 255), f, method="erosion")
    assert np.array_equal(pixels(GHMinima.invoke(byte_image(f), h)), want)
    for op, find in [
        (GRegionalMaxima, morphology.local_maxima),
        (GRegionalMinima, morphology.local_minima),
    ]:
        got = pixels(op.invoke(byte_image(f))) > 0
        assert np.array_equal(got, find(f, connectivity=2)), op.__name__


@pytest.mark.parametrize("area", [2, 9, 40])
def test_area_opening_and_closing(area):
    f = smooth()
    opened = morphology.area_opening(f, area, connectivity=2)
    closed = morphology.area_closing(f, area, connectivity=2)
    assert np.array_equal(pixels(GAreaOpening.invoke(byte_image(f), area)), opened)
    assert np.array_equal(pixels(GAreaClosing.invoke(byte_image(f), area)), closed)


@pytest.mark.parametrize("area", [2, 7, 30])
def test_binary_area_opening_and_closing(area):
    f = blobs(density=0.45)
    opened = morphology.area_opening(f.astype(np.uint8), area, connectivity=2)
    closed = morphology.area_closing(f.astype(np.uint8), area, connectivity=2)
    assert np.array_equal(bools(BAreaOpening.invoke(mask_image(f), area)), opened.astype(bool))
    assert np.array_equal(bools(BAreaClosing.invoke(mask_image(f), area)), closed.astype(bool))


def test_fill_holes_and_clear_border():
    f = blobs(density=0.6)
    filled = bools(BFillHole.invoke(mask_image(f)))
    # Background is 4- or 8-connected according to which neighbourhood floods it.
    assert any(np.array_equal(filled, ndi.binary_fill_holes(f, s)) for s in (CROSS, SQUARE))
    cleared = bools(BClearBorderObjects.invoke(mask_image(f)))
    assert np.array_equal(cleared, segmentation.clear_border(f))
    g = smooth()
    seed = np.full(g.shape, 255, dtype=np.uint8)
    seed[0], seed[-1], seed[:, 0], seed[:, -1] = g[0], g[-1], g[:, 0], g[:, -1]
    got = pixels(GFillHole.invoke(byte_image(g)))
    assert any(
        np.array_equal(got, morphology.reconstruction(seed, g, method="erosion", footprint=s))
        for s in (CROSS, SQUARE)
    )


@pytest.mark.parametrize(
    "kind,metric",
    [(DistanceTransform.CHESSBOARD, "chessboard"), (DistanceTransform.CITYBLOCK, "taxicab")],
)
def test_distance_transform(kind, metric):
    f = blobs(density=0.9)
    f[:2], f[-2:], f[:, :2], f[:, -2:] = False, False, False, False
    got = pixels(DistanceTransform.invoke(mask_image(f), kind))
    assert np.array_equal(got, ndi.distance_transform_cdt(f, metric=metric))


def test_euclidean_distance_transform():
    f = blobs(density=0.9)
    f[:2], f[-2:], f[:, :2], f[:, -2:] = False, False, False, False
    got = doubles(EuclideanDistanceTransform.invoke(mask_image(f)))
    np.testing.assert_allclose(got, ndi.distance_transform_edt(f), rtol=0, atol=1e-12)


def test_signed_euclidean_distance_transform():
    f = blobs(density=0.9)
    f[:2], f[-2:], f[:, :2], f[:, -2:] = False, False, False, False
    got = doubles(SignedEuclideanDistanceTransform.invoke(mask_image(f)))
    expected = ndi.distance_transform_edt(f) - ndi.distance_transform_edt(~f)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


# -- connectivity and segmentation ------------------------------------------


def test_flat_zones():
    f = grey((19, 21), 4)
    want = measure.label(f, connectivity=2, background=-1)
    assert same_partition(ints(GrayFZ.invoke(byte_image(f))), want)


def test_largest_connected_component():
    f = blobs(density=0.35)
    labels = measure.label(f, connectivity=2)
    sizes = np.bincount(labels.ravel())[1:]
    got = bools(KeepLargestCC.invoke(mask_image(f)))
    assert got.sum() == sizes.max()
    assert np.unique(labels[got]).size == 1


def test_marker_based_watershed():
    # Distinct levels outside the markers, so that flooding order has no ties.
    f = np.zeros((14, 18), dtype=np.uint8)
    rest = RNG.permutation(14 * 18).reshape(14, 18) % 251 + 1
    f[:] = rest
    f[2:4, 2:4] = f[10:12, 13:16] = f[3:5, 12:14] = 0
    markers = measure.label(f == 0, connectivity=2)
    want = segmentation.watershed(f, markers, connectivity=2)
    got = ints(MarkerBasedWatershed.invoke(byte_image(f)))
    assert (got == want).mean() > 0.97
    assert np.array_equal(np.unique(got), np.unique(want))


def test_watershed_has_one_basin_per_regional_minimum():
    f = smooth()
    labels = ints(Watershed.invoke(byte_image(f)))
    minima = measure.label(morphology.local_minima(f, connectivity=2), connectivity=2)
    assert np.unique(labels[labels > 0]).size == minima.max()
    for i in range(1, minima.max() + 1):
        assert np.unique(labels[minima == i]).size == 1


@pytest.mark.parametrize(
    "f",
    [
        smooth(),
        grey(),
        np.array([[254, 254, 255, 255]], dtype=np.uint8),
        np.array([[0, 0, 1, 1]], dtype=np.uint8),
    ],
)
def test_otsu(f):
    t = filters.threshold_otsu(f, nbins=256)
    # scikit-image returns the last level of the lower class, morpha the first of the upper.
    assert Otsu.invoke(byte_image(f)) == int(t) + 1
    assert np.array_equal(bools(OtsuThreshold.invoke(byte_image(f))), f > t)


def test_hysteresis_threshold():
    f = RNG.random((30, 30))
    low, high = 0.6, 0.95
    want = morphology.reconstruction(
        (f >= high).astype(float), (f >= low).astype(float), footprint=SQUARE
    )
    got = doubles(HysteresisThreshold.invoke(double_image(f), low, high))
    assert np.array_equal(got, want)


# -- filtering, histograms, colour -------------------------------------------


def test_linear_filters():
    f = RNG.random((15, 18))
    img = double_image(f)
    for size in (3, 5):
        want = ndi.uniform_filter(f, size, mode="mirror")
        np.testing.assert_allclose(doubles(MeanFilter.invoke(img, size)), want, atol=1e-12)
    lap = ndi.laplace(f, mode="mirror")
    np.testing.assert_allclose(doubles(Laplacian.invoke(img, False)), -lap, atol=1e-12)
    gx, gy = ndi.sobel(f, 1, mode="mirror"), ndi.sobel(f, 0, mode="mirror")
    for kind, want in [(Sobel.GX, gx), (Sobel.GY, gy), (Sobel.GRAD, np.hypot(gx, gy))]:
        np.testing.assert_allclose(doubles(Sobel.invoke(img, kind, False)), want, atol=1e-12)
    # The direction of a vanishing gradient is rounding noise.
    steep = np.hypot(gx, gy) > 1e-9
    theta = doubles(Sobel.invoke(img, Sobel.THETA, False))
    np.testing.assert_allclose(theta[steep], np.arctan2(gy, gx)[steep], atol=1e-12)


def test_histogram_equalisation_and_stretch():
    f = (RNG.random((20, 25)) ** 3 * 200).astype(np.uint8)
    img = byte_image(f)
    assert Histogram.invoke(img, False) == np.bincount(f.ravel(), minlength=256).tolist()
    got = doubles(Equalization.invoke(img))
    np.testing.assert_allclose(got, exposure.equalize_hist(f), atol=1 / 255)
    g = RNG.random((20, 25)) * 0.5 + 0.2
    got = doubles(ContrastStretch.invoke(double_image(g)))
    np.testing.assert_allclose(got, exposure.rescale_intensity(g, out_range=(0.0, 1.0)))


def test_colour_conversions():
    f = RNG.integers(0, 256, (12, 13, 3)).astype(np.uint8)
    img = byte_image(f)
    xyz = RGB2XYZ.invoke(img)
    np.testing.assert_allclose(doubles(xyz), color.rgb2xyz(f), atol=1e-4)
    np.testing.assert_allclose(doubles(XYZ2LAB.invoke(xyz)), color.rgb2lab(f), atol=2e-2)
    yuv = RGB2YUV.invoke(img)
    np.testing.assert_allclose(doubles(yuv), color.rgb2yuv(f), atol=1e-3)
    assert np.abs(pixels(XYZ2RGB.invoke(xyz)).astype(int) - f).max() <= 1
    assert np.abs(pixels(YUV2RGB.invoke(yuv)).astype(int) - f).max() <= 1


# -- statistics --------------------------------------------------------------


def test_first_order_statistics():
    f = RNG.random((21, 16)) ** 2
    img = double_image(f)
    assert Mean.invoke(img) == pytest.approx(f.mean())
    assert Variance.invoke(img) == pytest.approx(f.var())
    assert SDev.invoke(img) == pytest.approx(f.std())
    assert Skewness.invoke(img) == pytest.approx(stats.skew(f.ravel()))
    assert Kurtosis.invoke(img) == pytest.approx(stats.kurtosis(f.ravel(), fisher=False))


def test_moments():
    f = RNG.random((11, 14))
    f[2:6, 3:12] += 2.0
    img = double_image(f)
    # morpha's raw moments use one-based coordinates.
    raw = measure.moments(np.pad(f, ((1, 0), (1, 0))), order=3)
    central = measure.moments_central(f, order=4)
    for p in range(3):
        for q in range(3):
            assert Moment.invoke(img, p, q)[0] == pytest.approx(raw[q, p])
            assert CentralMoment.invoke(img, p, q)[0] == pytest.approx(central[q, p], abs=1e-8)
    # scikit-image takes the first array axis as x.
    hu = measure.moments_hu(measure.moments_normalized(measure.moments_central(f.T, order=3)))
    got = [InvariantMoment.invoke(img, k)[0] for k in range(1, 8)]
    np.testing.assert_allclose(got, hu, rtol=1e-9, atol=1e-18)


def test_principal_components():
    f = RNG.random((9, 10, 3)) @ np.array([[2.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 0.2]])
    got = doubles(PCA.invoke(double_image(f))).reshape(-1, 3)
    centred = f.reshape(-1, 3) - f.reshape(-1, 3).mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    np.testing.assert_allclose(np.abs(got), np.abs(centred @ vt.T), atol=1e-10)


# -- geometry ----------------------------------------------------------------


def test_flip_rotation_centroid():
    f = grey((9, 13))
    img = byte_image(f)
    assert sorted([pixels(Flip.invoke(img, d)).tolist() for d in (0, 1)]) == sorted(
        [np.flipud(f).tolist(), np.fliplr(f).tolist()]
    )
    for k in (1, 2, 3):
        got = pixels(Rotation.invoke(img, 90.0 * k, Rotation.NEAREST_NEIGHBOR))
        assert any(np.array_equal(got, np.rot90(f, s * k)) for s in (1, -1))
    mask = blobs()
    centre = ImageCentroid.invoke(mask_image(mask))
    y, x = measure.centroid(mask)
    assert (centre.x, centre.y) == pytest.approx((x, y))


def test_convex_hull():
    f = np.zeros((40, 40), dtype=bool)
    for y, x in RNG.integers(4, 36, (9, 2)):
        f[y - 2 : y + 3, x - 2 : x + 3] = True
    got = bools(ConvexHull.invoke(mask_image(f), True))
    want = morphology.convex_hull_image(f, offset_coordinates=False)
    assert got[f].all()
    # The rasterised edges may add pixels that touch the exact hull, never remove any.
    assert not (want & ~got).any()
    assert not (got & ~ndi.binary_dilation(want, SQUARE)).any()


# -- non-flat morphology, edges, lines and circles ----------------------------


def test_nonflat_dilation_and_erosion():
    f = RNG.random((14, 15))
    weights = RNG.random((3, 5)) / 4
    se = NonFlatSE(Point(2, 1), weights.tolist())
    img = double_image(f)
    dilated = ndi.grey_dilation(f, structure=weights, mode="constant", cval=-np.inf)
    eroded = ndi.grey_erosion(f, structure=weights, mode="constant", cval=np.inf)
    np.testing.assert_allclose(doubles(GNFDilation.invoke(img, se)), dilated, atol=1e-12)
    np.testing.assert_allclose(doubles(GNFErosion.invoke(img, se)), eroded, atol=1e-12)


def test_convolution_with_an_asymmetric_kernel():
    f, weights = RNG.random((12, 16)), RNG.random((3, 5))
    got = doubles(Convolution.invoke(double_image(f), NonFlatSE(Point(2, 1), weights.tolist())))
    want = ndi.convolve(f, weights, mode="mirror") / weights.sum()
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_canny_finds_the_outline_of_a_square():
    f = np.zeros((40, 40))
    f[10:30, 10:30] = 1.0
    got = doubles(Canny.invoke(double_image(f), 0.2, 0.4)) > 0
    outline = f.astype(bool) & ~ndi.binary_erosion(f.astype(bool))
    near = ndi.binary_dilation(outline, SQUARE, iterations=2)
    assert not (got & ~near).any()
    assert (ndi.binary_dilation(got, SQUARE, iterations=2) & outline).sum() == outline.sum()


KERNEL = [
    [2.0, 4.0, 5.0, 4.0, 2.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [5.0, 12.0, 15.0, 12.0, 5.0],
    [4.0, 9.0, 12.0, 9.0, 4.0],
    [2.0, 4.0, 5.0, 4.0, 2.0],
]


def test_canny_suppresses_and_links_like_scikit_image():
    # Both get the same smoothed image; skimage's Sobel is four times Canny's.
    f = ndi.gaussian_filter(RNG.random((30, 37)), 1.0)
    f = (f - f.min()) / np.ptp(f)
    smoothed = doubles(Convolution.invoke(double_image(f), NonFlatSE(Point(2, 2), KERNEL)))
    got = doubles(Canny.invoke(double_image(f), 0.05, 0.15)) > 0
    want = feature.canny(smoothed, sigma=0, low_threshold=0.2, high_threshold=0.6, mode="nearest")
    assert got.sum() > 100
    assert np.array_equal(got[2:-2, 2:-2], want[2:-2, 2:-2])


def test_canny_thresholds_are_not_relative_to_the_image():
    noise = RNG.integers(100, 103, (30, 30)).astype(np.uint8)
    assert not doubles(Canny.invoke(byte_image(noise), 0.1, 0.2)).any()


def test_hough_line():
    f = np.zeros((60, 60))
    f[:, 37:] = 1.0  # a vertical step: normal angle 0, distance about 36.5
    got = ints(HoughTransformLine.invoke(double_image(f)))
    diag = got.shape[0] // 2
    row, angle = np.unravel_index(np.argmax(got), got.shape)
    assert min(angle, 180 - angle) <= 1
    assert abs(abs(int(row) - diag) - 36.5) <= 1.5


def test_hough_circle():
    y, x = np.mgrid[:61, :61]
    f = ((x - 33) ** 2 + (y - 27) ** 2 <= 15**2).astype(float)
    got = pixels(HoughTransformCircle.invoke(double_image(f)))
    row, col = np.unravel_index(np.argmax(got), got.shape)
    assert abs(row - 27) <= 2 and abs(col - 33) <= 2


# -- shapes and texture curves ------------------------------------------------


def test_connected_components_and_shape_ratios():
    f = blobs(density=0.4)
    labels = measure.label(f, connectivity=2)
    got = np.zeros_like(labels)
    for i, component in enumerate(ConnectedComponents.invoke(mask_image(f)), 1):
        for p in component:
            got[p.y, p.x] = i
    assert np.array_equal(got > 0, f) and same_partition(got, labels)
    border = f & ~ndi.binary_erosion(f, SQUARE, border_value=0)  # outside is background
    assert Compactness.invoke(mask_image(f)) == pytest.approx(border.sum() ** 2 / f.sum())
    square = np.zeros((20, 20), dtype=bool)
    square[4:15, 3:17] = True
    assert ConvexAreaRatio.invoke(mask_image(square)) == 0.0


def test_granulometry_curves():
    f = smooth()
    img = byte_image(f)
    total = f.sum() / 255.0
    got = LineGranulometry.invoke(img, 3, 0)
    for i in range(1, 4):
        line = np.ones((1, 2 * i + 1), dtype=bool)
        opened = morphology.dilation(
            morphology.erosion(f, line, mode="ignore"), line, mode="ignore"
        )
        closed = morphology.erosion(
            morphology.dilation(f, line, mode="ignore"), line, mode="ignore"
        )
        assert got[i - 1] == pytest.approx(opened.sum() / 255.0 / total)
        assert got[3 + i - 1] == pytest.approx(closed.sum() / 255.0 / total)
    got = AreaGranulometry.invoke(img, 2, 5, 0)
    for i in (1, 2):
        opened = morphology.area_opening(f, 5 * i, connectivity=2)
        assert got[i - 1] == pytest.approx(opened.sum() / 255.0 / total)

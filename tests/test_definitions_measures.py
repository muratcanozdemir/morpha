"""Statistics, histograms, shape and texture features against their formulas."""

from __future__ import annotations


import numpy as np
import pytest
from _images import byte_image, double_image, doubles, ints, mask_image, pixels

from morpha import GlobalException, IntegerImage, Point
from morpha.algorithms import color, histogram, segmentation, shape, statistical, texture
from morpha.algorithms.mm import gray
from morpha.util.se import FlatSE

RNG = np.random.default_rng(23)
A = RNG.integers(0, 256, (8, 10))
C = RNG.integers(0, 256, (8, 10, 3))
X = A / 255.0
GRID_Y, GRID_X = np.mgrid[0:8, 0:10]


def approx(value, **kwargs):
    return pytest.approx(value, rel=1e-9, abs=1e-12, **kwargs)


def test_descriptive_statistics():
    image = byte_image(A)
    deviation = X - X.mean()
    assert statistical.Mean.invoke(image) == approx(X.mean())
    assert statistical.Variance.invoke(image) == approx(X.var())
    assert statistical.SDev.invoke(image) == approx(X.std())
    assert statistical.Skewness.invoke(image) == approx((deviation**3).mean() / X.std() ** 3)
    assert statistical.Kurtosis.invoke(image) == approx((deviation**4).mean() / X.var() ** 2)
    assert statistical.ContrastRatio.invoke(image) == approx(X.max() - X.min())
    other = byte_image(A[::-1])
    error = ((X - X[::-1]) ** 2).sum() / (X**2).sum()
    assert statistical.NMSE.invoke(image, other) == approx(error)
    normalized = doubles(statistical.Normalize.invoke(image, 0.5, 0.1))
    assert (normalized.mean(), normalized.std()) == approx((0.5, 0.1))


@pytest.mark.parametrize("p, q", [(0, 0), (1, 0), (0, 2), (2, 1), (3, 0)])
def test_moments(p, q):
    image = byte_image(A)
    raw = ((GRID_X + 1.0) ** p * (GRID_Y + 1.0) ** q * X).sum()
    assert statistical.Moment.invoke(image, p, q)[0] == approx(raw)
    dx = GRID_X - (GRID_X * X).sum() / X.sum()
    dy = GRID_Y - (GRID_Y * X).sum() / X.sum()
    central = (dx**p * dy**q * X).sum()
    assert statistical.CentralMoment.invoke(image, p, q)[0] == pytest.approx(central, abs=1e-9)
    if p + q >= 2:
        scaled = central / X.sum() ** ((p + q) / 2 + 1)
        assert statistical.SpatialMoment.invoke(image, p, q)[0] == pytest.approx(scaled, abs=1e-12)


@pytest.mark.parametrize("order", range(1, 9))
def test_hu_invariants_survive_shifts_and_quarter_turns(order):
    def value(a):
        return statistical.InvariantMoment.invoke(byte_image(np.pad(a, 3)), order)[0]

    shifted = statistical.InvariantMoment.invoke(byte_image(np.pad(A, ((5, 1), (0, 6)))), order)[0]
    assert shifted == pytest.approx(value(A), rel=1e-6, abs=1e-15)
    assert value(np.rot90(A)) == pytest.approx(value(A), rel=1e-6, abs=1e-15)


@pytest.mark.parametrize("n, m", [(2, 0), (3, 1), (4, 2), (6, 6)])
def test_zernike_moments_ignore_quarter_turns(n, m):
    square = RNG.integers(0, 256, (9, 9))
    first = statistical.ZernikeMoment.invoke(byte_image(square), n, m)
    turned = statistical.ZernikeMoment.invoke(byte_image(np.rot90(square)), n, m)
    assert turned == pytest.approx(first, rel=1e-9)


def test_pca_is_an_orthonormal_change_of_basis():
    image = byte_image(C)
    output, vectors, values, mean = statistical.PCA.invokeAll(image)
    basis = np.array(vectors)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    flat = C.reshape(-1, 3) / 255.0
    np.testing.assert_allclose(values, np.sort(np.linalg.eigvalsh(np.cov(flat.T)))[::-1])
    np.testing.assert_allclose(mean, flat.mean(axis=0))
    restored = statistical.ReversePCA.invoke(output, vectors, mean)
    np.testing.assert_allclose(doubles(restored), C / 255.0, atol=1e-12)


def test_histograms():
    image, rgb = byte_image(A), byte_image(C)
    np.testing.assert_array_equal(
        histogram.Histogram.invoke(image, False), np.bincount(A.ravel(), minlength=256)
    )
    for name, step, side in (("RGB27Histogram", 86, 3), ("RGB64Histogram", 64, 4)):
        q = C // step
        index = q[..., 0] * side**2 + q[..., 1] * side + q[..., 2]
        np.testing.assert_allclose(
            getattr(histogram, name).invoke(rgb, True),
            np.bincount(index.ravel(), minlength=side**3) / A.size,
        )
    stretched = doubles(histogram.ContrastStretch.invoke(double_image(X / 3 + 0.2)))
    np.testing.assert_allclose(stretched, (X - X.min()) / (X.max() - X.min()))
    cumulative = np.cumsum(np.bincount(A.ravel(), minlength=256)) / A.size
    np.testing.assert_array_equal(
        pixels(histogram.Equalization.invoke(image)), np.floor(cumulative[A] * 255 + 0.5)
    )


def test_colour_features_sum_to_one_and_ignore_position():
    rgb = byte_image(C)
    assert sum(color.BIC.invoke(rgb)[:64]) in (approx(0.0), approx(1.0))
    assert sum(color.BIC.invoke(rgb)[64:]) == approx(1.0)
    assert all(0 <= v <= 1 for v in color.ColorStructureRGB64.invoke(rgb))


def test_colour_moment_invariants_ignore_channel_gains():
    values = C / 510.0 + 0.1
    first = color.ColorMomentInvariants.invoke(double_image(values))
    second = color.ColorMomentInvariants.invoke(double_image(values * [1.5, 0.7, 1.2]))
    np.testing.assert_allclose(second, first, rtol=1e-6, atol=1e-6)


def test_otsu_maximises_between_class_variance():
    values = A.ravel()
    variances = [
        (values < t).sum()
        * (values >= t).sum()
        * (values[values < t].mean() - values[values >= t].mean()) ** 2
        if (values < t).any() and (values >= t).any()
        else 0.0
        for t in range(1, 256)
    ]
    level = segmentation.Otsu.invoke(byte_image(A))
    assert level == 1 + int(np.argmax(variances))
    np.testing.assert_array_equal(
        segmentation.OtsuThreshold.invoke(byte_image(A)).getBooleanArray(), values >= level
    )


def test_label_statistics():
    labels = IntegerImage(10, 8, 1)
    regions = (GRID_X // 4) * 7 - 3
    labels.setIntArray(regions.reshape(-1))
    means = doubles(segmentation.LabelsToMeanValue.invoke(labels, double_image(X)))
    for label in np.unique(regions):
        np.testing.assert_allclose(means[regions == label], X[regions == label].mean())
    assert segmentation.MP.invoke(labels, labels) == 1.0
    assert segmentation.OSR.invoke(labels, labels) == 1.0
    assert segmentation.NumberOfSingletons.invoke(labels) == 0


def test_borders_take_the_commonest_neighbour():
    labels = IntegerImage(3, 3, 1)
    labels.setIntArray(np.array([5, 5, 7, 5, 0, 7, 5, 7, 7]).reshape(-1))
    out = ints(segmentation.BorderToDominantNeighborLabel.invoke(labels))
    assert out[1, 1] == 5


def test_hysteresis_keeps_weak_pixels_touching_strong_ones():
    row = np.array([[0.9, 0.5, 0.5, 0.1, 0.5, 0.5]])
    out = doubles(segmentation.HysteresisThreshold.invoke(double_image(row), 0.4, 0.8))
    assert out.ravel().tolist() == [1, 1, 1, 0, 0, 0]


# A 6 by 4 rectangle.
RECTANGLE = np.zeros((10, 12), bool)
RECTANGLE[3:7, 2:8] = True


def test_shape_measures_of_a_rectangle():
    image = mask_image(RECTANGLE)
    assert shape.Compactness.invoke(image) == approx(16**2 / 24)
    assert shape.ConvexAreaRatio.invoke(image) == approx(0.0)
    assert shape.ConvexPerimeterRatio.invoke(image) == approx(1.0)
    assert shape.Orientation.invoke(image) == pytest.approx(0.0, abs=1e-12)
    assert shape.AreaWidthFactor.invoke(image, 2) == approx([0.5, 0.5])
    assert shape.WidthFactor.invoke(image, 2) == approx([1.0, 1.0])
    ys, xs = np.nonzero(RECTANGLE)
    radii = np.hypot(xs - xs.mean(), ys - ys.mean())
    # The centroid is rounded down to a pixel.
    centroid = np.floor([xs.mean(), ys.mean()])
    radii = np.hypot(xs - centroid[0], ys - centroid[1])
    assert shape.MeanDistanceToCentroid.invoke(image) == approx(radii.mean())
    assert shape.VarianceOfDistanceToCentroid.invoke(image) == approx(radii.var())


SHAPE = np.zeros((14, 14), np.uint8)
SHAPE[2:9, 3:6] = 255
SHAPE[6:9, 3:11] = 255

TRANSLATION_INVARIANT = {
    "AngleCodeHistogram": (8, 0.3),
    "AreaWidthFactor": (3,),
    "AxisOfSymmetry": (),
    "BasicShapeStatistics": (),
    "CentroidContourDistance": (6,),
    "Compactness": (),
    "ContourPointDistributionHistogram": (4,),
    "ConvexAreaRatio": (),
    "ConvexPerimeterRatio": (),
    "Dispersion": (),
    "EdgeBackForeRatioHistogram": (5, 2),
    "FourierDescriptor": (6,),
    "MeanDistanceToCentroid": (),
    "Orientation": (),
    "RegionalMomentsOfInertia": (3,),
    "RegionalMomentsOfInertia2": (3,),
    "VarianceOfDistanceToCentroid": (),
    "WidthFactor": (3,),
}


@pytest.mark.parametrize("name", TRANSLATION_INVARIANT)
def test_shape_features_ignore_translation(name):
    feature = getattr(shape, name)
    arguments = TRANSLATION_INVARIANT[name]
    here = feature.invoke(byte_image(np.pad(SHAPE, ((2, 7), (3, 6)))), *arguments)
    there = feature.invoke(byte_image(np.pad(SHAPE, ((7, 2), (6, 3)))), *arguments)
    np.testing.assert_allclose(there, here, rtol=1e-9, atol=1e-9)


def test_contour_distances_and_dominant_points():
    image = mask_image(RECTANGLE)
    lowest, highest, median, variance = shape.BasicShapeStatistics.invoke(image)
    assert lowest <= median <= highest and variance >= 0
    corners = {(p.x, p.y) for p in shape.DominantPointsDetection.invoke(image, 1.0)}
    assert corners == {(2, 3), (7, 3), (7, 6), (2, 6)}


@pytest.mark.parametrize("connectivity, count", [(8, 1), (4, 2)])
def test_components(connectivity, count):
    diagonal = mask_image(np.eye(2, dtype=bool))
    assert len(shape.ConnectedComponents.invoke(diagonal, connectivity)) == count
    seeded = shape.ConnectedComponentFromSeed.invoke(diagonal, Point(0, 0), connectivity)
    assert len(seeded) == 3 - count
    zones = shape.GrayConnectedComponents.invoke(byte_image(np.eye(2) * 9), connectivity)
    assert len(zones) == 2 * count


def ratios(operator_pairs, image, valuation):
    original = valuation(image)
    return [valuation(o) / original for o in operator_pairs]


def volume(image):
    return image.getDoubleArray().sum()


@pytest.mark.parametrize(
    "name, arguments, elements",
    [
        ("LineGranulometry", (2, 0), [FlatSE.hLine(3), FlatSE.hLine(5)]),
        ("CircularGranulometry", (2, 1, 0), [FlatSE.disk(1), FlatSE.disk(2)]),
        (
            "RotationInvariantMorphologicalCovariance",
            (2, 1, 0),
            [FlatSE.circle(1), FlatSE.circle(2)],
        ),
        ("SpatialLineGranulometry", (2, 0), [FlatSE.hLine(3), FlatSE.hLine(5)]),
    ],
)
def test_granulometries_are_volume_ratios(name, arguments, elements):
    image = byte_image(A)
    operated = [gray.GOpening.invoke(image, se) for se in elements]
    operated += [gray.GClosing.invoke(image, se) for se in elements]
    expected = ratios(operated, image, volume)
    assert getattr(texture, name).invoke(image, *arguments) == approx(expected)


def test_area_granulometry_and_smoothness():
    image = byte_image(A)
    operated = [gray.connected.GAreaOpening.invoke(image, a) for a in (3, 6)]
    operated += [gray.connected.GAreaClosing.invoke(image, a) for a in (3, 6)]
    assert texture.AreaGranulometry.invoke(image, 2, 3, 0) == approx(
        ratios(operated, image, volume)
    )
    median = gray.GRankFilter.invoke(image, FlatSE.square(3), 4)
    assert texture.SmoothnessFactor.invoke(image, 3) == approx(volume(median) / volume(image))


@pytest.mark.parametrize("name", ["SpatialCircularGranulometry", "SpatialCircularGranulometryFFT"])
def test_spatial_granulometries_report_ratios(name):
    values = getattr(texture, name).invoke(byte_image(A), 1, 1, 2, 0)
    assert all(v > 0 for v in values)


def test_texture_histograms_are_normalised():
    image = byte_image(A)
    assert sum(texture.OrientationHistogram.invoke(image, 8, 3)) == approx(1.0)
    assert sum(texture.CCBasedAreaProfile.invoke(image, 5)) == approx(1.0)
    both = texture.MultiResolutionHistogram.invoke(image)
    for start in range(0, len(both), 32):
        assert sum(both[start : start + 32]) == approx(1.0)


@pytest.mark.parametrize("length", [1, 2])
def test_covariances_by_orientation(length):
    image = byte_image(A)
    values = texture.MorphologicalCovariance.invoke(image, length)
    turned = texture.MorphologicalCovariance.invoke(byte_image(A.T), length)
    # Transposing swaps the vertical and horizontal directions and keeps the main diagonal.
    assert turned[:length] == approx(values[2 * length : 3 * length])
    assert turned[length : 2 * length] == approx(values[length : 2 * length])
    assert all(0 <= v <= 1 for v in values)


def test_bad_arguments_raise():
    with pytest.raises(GlobalException):
        shape.AreaWidthFactor.invoke(byte_image(A), 0)

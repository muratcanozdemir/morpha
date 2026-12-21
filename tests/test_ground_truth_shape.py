"""Shape descriptors, moments and label-map measures compared with NumPy, SciPy,
scikit-image and mahotas."""

from __future__ import annotations

import numpy as np
import pytest
from _ground_truth import reference
from _images import bools, byte_image, double_image, ints, mask_image, pixels, same_partition

from morpha import Point
from morpha.algorithms import segmentation, shape
from morpha.algorithms.statistical.SpatialMoment import SpatialMoment
from morpha.algorithms.statistical.ZernikeMoment import ZernikeMoment
from morpha.IntegerImage import IntegerImage
from morpha.util.se.FlatSE import FlatSE

ndi = reference("scipy.ndimage")
measure = reference("skimage.measure")

RNG = np.random.default_rng(41)
SQUARE = np.ones((3, 3), dtype=bool)
BOX = np.zeros((20, 24), dtype=bool)
BOX[4:15, 3:19] = True  # 11 rows by 16 columns


def close(got, want, atol=1e-12):
    np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def label_image(values: np.ndarray) -> IntegerImage:
    image = IntegerImage(values.shape[1], values.shape[0], 1)
    image.setIntArray(values.reshape(-1))
    return image


def blob() -> np.ndarray:
    """An irregular shape without symmetries."""
    y, x = np.mgrid[:31, :37]
    mask = ((x - 12) / 9) ** 2 + ((y - 14) / 6) ** 2 <= 1
    mask |= ((x - 22) / 5) ** 2 + ((y - 19) / 10) ** 2 <= 1
    return mask


def clockwise_outline(top, bottom, left, right) -> np.ndarray:
    """The border of a rectangle as ``(x, y)``, clockwise from the top left corner."""
    points = [(x, top) for x in range(left, right + 1)]
    points += [(right, y) for y in range(top + 1, bottom + 1)]
    points += [(x, bottom) for x in range(right - 1, left - 1, -1)]
    points += [(left, y) for y in range(bottom - 1, top, -1)]
    return np.array(points)


@pytest.mark.parametrize("n,m", [(2, 0), (3, 1), (4, 2), (5, 5), (8, 4), (10, 0)])
def test_zernike_moments_match_mahotas(n, m):
    mahotas = reference("mahotas")
    f = RNG.random((33, 33))
    radius = np.sqrt(2) * 16 * (1 + 1e-12)
    values = mahotas.features.zernike_moments(f, radius, degree=n, cm=(16, 16))
    orders = [(i, j) for i in range(n + 1) for j in range(i + 1) if (i - j) % 2 == 0]
    theirs = values[orders.index((n, m))]
    # mahotas divides by pi.
    assert ZernikeMoment.invoke(double_image(f), n, m) == pytest.approx(theirs * np.pi, rel=1e-9)


@pytest.mark.parametrize("p,q", [(2, 0), (1, 1), (0, 3), (2, 2)])
def test_normalised_moments(p, q):
    f = RNG.random((11, 14))
    want = measure.moments_normalized(measure.moments_central(f, order=4), order=4)
    assert SpatialMoment.invoke(double_image(f), p, q)[0] == pytest.approx(want[q, p])


def test_orientation_is_the_principal_axis():
    for mask in (blob(), blob().T, BOX, np.eye(9, dtype=bool)[:, ::-1]):
        y, x = np.nonzero(mask)
        values, vectors = np.linalg.eigh(np.cov(x, y, bias=True))
        major = vectors[:, values.argmax()]
        got = shape.Orientation.invoke(mask_image(mask))
        assert abs(np.cos(got) * major[0] + np.sin(got) * major[1]) == pytest.approx(1)


def test_centroid_distance_statistics():
    f = RNG.random((12, 15)) * blob()[8:20, 8:23]
    y, x = np.mgrid[0 : f.shape[0], 0 : f.shape[1]]
    cy, cx = ndi.center_of_mass(f)
    distance = np.hypot(x - cx, y - cy)
    mean = np.average(distance, weights=f)
    assert shape.MeanDistanceToCentroid.invoke(double_image(f)) == pytest.approx(mean)
    variance = np.average((distance - mean) ** 2, weights=f)
    assert shape.VarianceOfDistanceToCentroid.invoke(double_image(f)) == pytest.approx(variance)


def test_contour_descriptors_of_a_rectangle():
    outline = clockwise_outline(4, 14, 3, 18)
    image = mask_image(BOX)
    d = np.hypot(*(outline - [10.5, 9]).T)
    close(shape.BasicShapeStatistics.invoke(image), [d.min(), d.max(), np.median(d), d.var()], 0.3)
    close(shape.BasicShapeStatistics.invoke(image)[:2], [d.min(), d.max()])
    close(shape.FourierDescriptor.invoke(image, 12), np.abs(np.fft.fft(d, norm="ortho"))[:12])
    want = np.interp(np.arange(70) * d.size / 70, np.arange(d.size), d, period=d.size)
    close(shape.CentroidContourDistance.invoke(image, 70), want)
    counts, _ = np.histogram(d, bins=np.linspace(0, d.max(), 8))
    got = shape.ContourPointDistributionHistogram.invoke(image, 7)
    close(got, counts / d.size)
    assert sum(got) == pytest.approx(1)


@pytest.mark.parametrize("slides", [3, 7, 10])
def test_the_farthest_contour_point_is_counted(slides):
    for seed in range(40):
        mask = ndi.binary_opening(np.random.default_rng(seed).random((17, 19)) < 0.75)
        if mask.any():
            got = shape.ContourPointDistributionHistogram.invoke(mask_image(mask), slides)
            assert sum(got) == pytest.approx(1), seed


@pytest.mark.parametrize("slides", [1, 4, 6])
def test_width_factors(slides):
    mask = blob()
    rows = np.flatnonzero(mask.any(axis=1))
    edges = np.linspace(rows[0], rows[-1] + 1, slides + 1).round().astype(int)
    bands = [mask[a:b] for a, b in zip(edges[:-1], edges[1:])]
    image = mask_image(mask)
    close(shape.AreaWidthFactor.invoke(image, slides), [b.sum() / mask.sum() for b in bands])
    total = np.ptp(np.flatnonzero(mask.any(axis=0))) + 1
    widths = [(np.ptp(np.flatnonzero(b.any(axis=0))) + 1) / total for b in bands]
    close(shape.WidthFactor.invoke(image, slides), widths)

    y, x = np.nonzero(mask)
    distance = np.hypot(x - x.mean(), y - y.mean())
    radius = min(x.mean(), mask.shape[1] - 1 - x.mean(), y.mean(), mask.shape[0] - 1 - y.mean())
    discs = [(distance <= radius * (i + 1) / slides + 1e-9).mean() for i in range(slides)]
    close(shape.CircularWidthFactor.invoke(image, slides), discs)
    close(shape.CircularWidthFactor2.invoke(image, slides), np.diff(discs, prepend=0))


def test_components_of_masks_and_grey_images():
    mask = RNG.random((14, 17)) < 0.45
    labels = measure.label(mask, connectivity=2)
    y, x = np.argwhere(mask)[5]
    got = shape.ConnectedComponentFromSeed.invoke(mask_image(mask), Point(int(x), int(y)))
    assert {(p.y, p.x) for p in got} == set(map(tuple, np.argwhere(labels == labels[y, x])))

    f = RNG.integers(0, 3, (14, 17)).astype(np.uint8)
    want = measure.label(f, connectivity=2, background=-1)
    got = np.zeros_like(want)
    for i, component in enumerate(shape.GrayConnectedComponents.invoke(byte_image(f)), 1):
        for p in component:
            got[p.y, p.x] = i
    assert same_partition(got, want)
    table = shape.GrayConnectedComponents2.invoke(byte_image(f))
    sizes = np.bincount(want.ravel())[want]
    assert [[len(table[x][y]) for x in range(17)] for y in range(14)] == sizes.tolist()


@pytest.mark.parametrize("start,step", [(3, 2), (3, 0), (5, 2)])
def test_component_counts_after_openings(start, step):
    mask = ndi.binary_opening(RNG.random((30, 33)) < 0.8)
    want, opened = [], mask
    for i in range(3):
        se = np.ones((start + step * i,) * 2)
        eroded = ndi.binary_erosion(opened, se, border_value=1)
        opened = ndi.binary_dilation(eroded, se)
        want.append(ndi.label(opened, SQUARE)[1])
    got = shape.MultiScaleCCCount.invoke(mask_image(mask), 3, step, start)
    assert got == want


def test_elongation_counts_erosions():
    mask = blob()
    steps = ndi.distance_transform_cdt(mask, metric="chessboard").max()
    got = shape.MorphologicalElongation.invoke(mask_image(mask), FlatSE.square(3))
    assert got == pytest.approx(mask.sum() / (4 * steps**2))


def test_dispersion():
    mask = blob()
    y, x = np.nonzero(mask)
    border = mask & ~ndi.binary_erosion(mask, SQUARE, border_value=1)
    by, bx = np.nonzero(border)
    distance = np.hypot(bx - x.mean(), by - y.mean())
    got = shape.Dispersion.invoke(mask_image(mask))
    assert got == pytest.approx(distance.max() / distance.min())


def test_axis_of_symmetry():
    y, x = np.mgrid[:61, :61] - 30
    for degrees in (0, 30, 90, 137):
        theta = np.radians(degrees)
        along = x * np.cos(theta) + y * np.sin(theta)
        across = -x * np.sin(theta) + y * np.cos(theta)
        ellipse = (along / 26) ** 2 + (across / 7) ** 2 <= 1
        got = shape.AxisOfSymmetry.invoke(mask_image(ellipse))
        assert min((got - degrees) % 90, (degrees - got) % 90) <= 3, degrees


def test_over_segmentation_and_matching_pixels():
    found = measure.label(
        (RNG.random((13, 15)) < 0.5).astype(np.uint8), connectivity=2, background=-1
    )
    truth = measure.label(
        (RNG.random((13, 15)) < 0.8).astype(np.uint8), connectivity=2, background=-1
    )
    got = segmentation.OSR.invoke(label_image(found), label_image(truth))
    assert got == pytest.approx(found.max() / truth.max())
    hits = sum(np.bincount(truth[found == label]).max() for label in range(1, found.max() + 1))
    got = segmentation.MP.invoke(label_image(found), label_image(truth))
    assert got == pytest.approx(hits / found.size)


def test_singletons_and_borders():
    labels = RNG.integers(0, 6, (13, 15))
    alone = ndi.generic_filter(
        labels, lambda w: (w == w[4]).sum() == 1, size=3, mode="constant", cval=-1
    ).astype(bool)
    assert segmentation.NumberOfSingletons.invoke(label_image(labels)) == alone.sum()

    def vote(window):
        if window[4] != 0:
            return window[4]
        valid = window[window > 0].astype(int)
        return np.bincount(valid).argmax() if valid.size else 0

    want = ndi.generic_filter(labels, vote, size=3, mode="constant", cval=0)
    got = segmentation.BorderToDominantNeighborLabel.invoke(label_image(labels))
    assert np.array_equal(ints(got), want)

    f = RNG.integers(0, 256, (13, 15, 3)).astype(np.uint8)
    got = segmentation.SuperposeBorders.invoke(label_image(labels), byte_image(f), [9, 8, 7])
    assert np.array_equal(pixels(got), np.where(labels[..., None] == 0, [9, 8, 7], f))


def test_threshold_labels_match_numpy():
    f = RNG.random((9, 9))
    assert np.array_equal(bools(segmentation.Threshold.invoke(double_image(f), 0.5)), f >= 0.5)

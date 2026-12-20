"""Structuring elements, queues, orderings, distances and tools."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
from _images import byte_image, doubles, ints, mask_image, pixels

from morpha import BooleanImage, GlobalException, Point
from morpha.algorithms.io import LoadFLO, LoadRAW
from morpha.algorithms.segmentation import Seg2Image
from morpha.util import (
    Complex2DArray,
    ComplexNumber,
    Distance,
    HierarchicalQueue,
    HugeHierarchicalQueue,
    SortedList,
    Tools,
)
from morpha.util.ordering.EuclideanNorm import EuclideanNorm
from morpha.util.ordering.Lexico import Lexico
from morpha.util.ordering.ReverseLexico import ReverseLexico
from morpha.util.se import FlatSE, NonFlatSE


def offsets(se):
    return {(p.x, p.y) for p in se.getCoords()}


@pytest.mark.parametrize("size", [3, 5, 7])
def test_flat_shapes(size):
    r = size // 2
    span = range(-r, r + 1)
    assert offsets(FlatSE.square(size)) == {(x, y) for x in span for y in span}
    assert offsets(FlatSE.cross(size)) == {(x, y) for x in span for y in span if not x or not y}
    assert offsets(FlatSE.hLine(size)) == {(x, 0) for x in span}
    assert offsets(FlatSE.vLine(size)) == {(0, y) for y in span}


@pytest.mark.parametrize("radius", [1, 2, 4])
def test_disks_and_circles_are_round_and_symmetric(radius):
    for se in (FlatSE.disk(radius), FlatSE.circle(radius)):
        points = offsets(se)
        assert points == {(-x, y) for x, y in points} == {(y, x) for x, y in points}
        assert max(x for x, _ in points) == radius
    assert all(math.hypot(*p) <= radius + 0.5 for p in offsets(FlatSE.disk(radius)))
    assert all(abs(math.hypot(*p) - radius) <= 1 for p in offsets(FlatSE.circle(radius)) - {(0, 0)})


def test_reflection_and_decomposition():
    se = FlatSE.square(3, 0, 0)
    box = FlatSE.square(5)
    assert offsets(se.reflection()) == {(-x, -y) for x, y in offsets(se)}
    composed = {
        (a.x + b.x, a.y + b.y)
        for a in box.getHLine().getCoords()
        for b in box.getVLine().getCoords()
    }
    assert composed == offsets(box)


def test_nonflat_cylinder_weights():
    se = NonFlatSE.cylinder(2, 0.25)
    weights = {se.getXYDouble(p.x + se.center.x, p.y + se.center.y) for p in se.getCoords()}
    # -1 can never win on an image in [0, 1]: those pixels are outside the element.
    assert weights == {0.25, -1.0}
    assert len([p for p in se.getCoords() if se.getXYDouble(p.x + 2, p.y + 2) == 0.25]) == len(
        FlatSE.circle(2).getCoords()
    )


@pytest.mark.parametrize(
    "ordering, key",
    [
        (Lexico(), lambda v: tuple(v)),
        (ReverseLexico(), lambda v: tuple(v[::-1])),
        (EuclideanNorm(), lambda v: sum(c * c for c in v)),
    ],
)
def test_orderings(ordering, key):
    values = np.random.default_rng(5).random((9, 3)).tolist()
    ranked = sorted(values, key=key)
    assert list(ordering.min(values)) == ranked[0]
    assert list(ordering.max(values)) == ranked[-1]
    for rank in range(len(values)):
        assert list(ordering.rank(list(values), rank)) == ranked[rank]


def test_vector_distances():
    p, q = np.array([0.1, 0.6, 0.3]), np.array([0.4, 0.4, 0.2])
    expected = {
        "euclidean": np.linalg.norm(p - q),
        "manhattan": np.abs(p - q).sum(),
        "chebyshev": np.abs(p - q).max(),
        "intersection": 1 - np.minimum(p, q).sum(),
        "innerProduct": p @ q,
        "cosine": p @ q / np.linalg.norm(p) / np.linalg.norm(q),
        "spectralAngleDistance": math.acos(p @ q / np.linalg.norm(p) / np.linalg.norm(q)),
        "bhattacharyya": math.sqrt(1 - np.sqrt(p * q).sum() / math.sqrt(p.sum() * q.sum())),
        "chiSquare": ((p - q) ** 2 / (p + q)).sum(),
    }
    for name, value in expected.items():
        assert getattr(Distance, name)(list(p), list(q)) == pytest.approx(value), name
    with pytest.raises(ValueError):
        Distance.euclidean([1.0], [1.0, 2.0])
    assert Distance.EuclideanDistance(Point(1, 2), Point(4, 6)) == 5.0


def test_complex_numbers():
    x, y = complex(3, -2), complex(0.5, 4)
    a, b = ComplexNumber(x), ComplexNumber(y)
    for got, expected in [
        (ComplexNumber.cSum(a, b), x + y),
        (ComplexNumber.cDiff(a, b), x - y),
        (ComplexNumber.cMult(a, b), x * y),
        (ComplexNumber.cDiv(a, b), x / y),
        (ComplexNumber.cExp(a), np.exp(x)),
    ]:
        assert complex(got.real, got.imag) == pytest.approx(expected)
    assert (a.magnitude(), a.phaseAngle()) == pytest.approx((abs(x), math.atan2(-2, 3)))


def test_complex_arrays_pad_to_a_power_of_two():
    array = Complex2DArray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2)
    assert array.size == 4
    assert [c.real for c in array.getRow(0)] == [1, 2, 3, 0]
    assert [c.real for c in array.getColumn(1)] == [2, 5, 0, 0]


@pytest.mark.parametrize("queue", [HierarchicalQueue, HugeHierarchicalQueue])
def test_queues_are_first_in_first_out_per_level(queue):
    levels = queue(8)
    for value, level in [("a", 5), ("b", 2), ("c", 5)]:
        levels.add(value, level)
    assert [levels.get(5), levels.get(5), levels.get(2)] == ["a", "c", "b"]
    assert levels.isEmpty(5) and levels.isEmpty(7)


def test_sorted_list_keeps_order():
    items = SortedList(lambda a, b: a - b)
    for value in [5, 1, 4, 1, 3]:
        items.add(value)
    items.append(2)
    assert list(items) == [1, 1, 2, 3, 4, 5]
    assert (items.size(), items.get(0)) == (6, 1)


def test_tools():
    values = np.array([[10, 250], [0, 40]])
    assert Tools.volume(byte_image(values), 0) == pytest.approx(values.sum() / 255)
    assert Tools.volume(mask_image(values > 0), 0) == 3.0
    empty = BooleanImage(2, 2)
    empty.fill(False)
    assert Tools.volume(empty, 0) == 0.0
    np.testing.assert_array_equal(pixels(byte_image(values)), values)


FIXTURES = Path(__file__).parent / "fixtures"


def test_load_raw():
    np.testing.assert_array_equal(
        pixels(LoadRAW.invoke(str(FIXTURES / "test.raw"))), np.arange(1, 21).reshape(4, 5) * 10
    )


def test_seg2image_paints_runs(tmp_path):
    runs = [
        [int(v) for v in line.split()]
        for line in (FIXTURES / "test.seg").read_text().split("data\n")[1].splitlines()
    ]
    image = Seg2Image.invoke(str(FIXTURES / "test.seg"))
    out = ints(image)
    for label, row, first, last in runs:
        assert (out[row, first : last + 1] == label).all()
    short = tmp_path / "short.seg"
    short.write_text("width 2\nheight 1\ndata\n0 0 0 0\n")
    with pytest.raises(GlobalException):
        Seg2Image.invoke(str(short))


def test_load_flo_reads_flow_directions(tmp_path):
    flow = [(1.0, 0.0), (0.0, 1.0), (-1.0, -0.0), (0.0, -1.0)]
    path = tmp_path / "flow.flo"
    path.write_bytes(struct.pack("<fii8f", 202021.25, 2, 2, *np.ravel(flow)))
    np.testing.assert_allclose(
        doubles(LoadFLO.invoke(str(path))), [[0.5, 0.75], [0.0, 0.25]], atol=1e-12
    )
    assert doubles(LoadFLO.invoke(str(FIXTURES / "test.flo"))).shape
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(GlobalException):
        LoadFLO.invoke(str(path))

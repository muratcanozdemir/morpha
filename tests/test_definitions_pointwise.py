"""Arithmetic, point operators and colour conversions against their formulas."""

from __future__ import annotations

import colorsys
import math

import numpy as np
import pytest
from _images import byte_image, double_image, doubles, pixels

from morpha import ByteImage, DoubleImage, GlobalException, IntegerImage
from morpha.algorithms import arithmetic, conversion, logical, point
from morpha.util.ordering.Lexico import Lexico

RNG = np.random.default_rng(7)
A = RNG.integers(0, 256, (6, 7, 3))
B = RNG.integers(0, 256, (6, 7, 3))
X, Y = A / 255.0, B / 255.0


def close(image, expected, levels=0.5):
    """Equal to within ``levels`` byte steps of rounding."""
    got = doubles(image)
    np.testing.assert_allclose(got, expected, atol=levels / 255.0 + 1e-12)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Addition", np.clip(X + Y, 0, 1)),
        ("Subtraction", np.clip(X - Y, 0, 1)),
        ("Multiplication", X * Y),
        ("Average", (X + Y) / 2),
        ("AbsSubtraction", np.abs(X - Y)),
        ("Maximum", np.maximum(X, Y)),
        ("Minimum", np.minimum(X, Y)),
    ],
)
def test_binary_arithmetic(name, expected):
    operator = getattr(arithmetic, name)
    close(operator.invoke(byte_image(A), byte_image(B)), expected)
    close(operator.invoke(double_image(X), double_image(Y)), expected, 0)


@pytest.mark.parametrize("constant", [-0.7, -0.2, 0.0, 0.2, 0.7])
def test_constant_arithmetic_stays_in_range(constant):
    close(arithmetic.AdditionC.invoke(byte_image(A), constant), np.clip(X + constant, 0, 1))
    close(arithmetic.SubtractionC.invoke(byte_image(A), constant), np.clip(X - constant, 0, 1))


def test_byte_images_saturate():
    image = ByteImage(4, 1, 1)
    image.setDoubleArray(np.array([-3.0, -0.1, 1.1, np.inf]))
    assert image.getByteArray().tolist() == [0, 0, 255, 255]
    image.setDouble(0, 9.0)
    image.setDouble(2, -9.0)
    assert image.getByteArray().tolist() == [255, 0, 0, 255]
    image.fillDouble(2.0)
    assert image.getByteArray().tolist() == [255] * 4


@pytest.mark.parametrize("name", ["VectorialMaximum", "VectorialMinimum"])
def test_vector_extrema(name):
    pick = max if name == "VectorialMaximum" else min
    expected = np.array([[pick(tuple(p), tuple(q)) for p, q in zip(a, b)] for a, b in zip(A, B)])
    operator = getattr(arithmetic, name)
    np.testing.assert_array_equal(
        pixels(operator.invoke(byte_image(A), byte_image(B), Lexico())), expected
    )
    mixed = operator.invoke(byte_image(A), double_image(Y), Lexico())
    assert isinstance(mixed, DoubleImage)


def test_equal():
    assert arithmetic.Equal.invoke(byte_image(A), byte_image(A))
    assert not arithmetic.Equal.invoke(byte_image(A), byte_image(B))


def test_point_operators():
    close(point.Inversion.invoke(byte_image(A)), 1 - X)
    close(point.Log.invoke(double_image(X)), np.log10(1 + X), 1e-9)
    close(point.Power.invoke(double_image(X), 1.7), X**1.7, 1e-9)
    close(arithmetic.Absolute.invoke(double_image(X - 0.5)), np.abs(X - 0.5), 1e-9)


@pytest.mark.parametrize("bits", range(1, 9))
def test_quantization_keeps_the_high_bits(bits):
    step = 2 ** (8 - bits)
    np.testing.assert_array_equal(
        pixels(logical.Quantization.invoke(byte_image(A), bits)), A // step * step
    )


def test_gray_conversions():
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    close(conversion.RGB2Gray.invoke(byte_image(A)), 0.299 * r + 0.587 * g + 0.114 * b, 1e-9)
    close(conversion.RGB2AVG.invoke(byte_image(A)), X.mean(axis=2), 1e-9)


def test_chromaticity_and_64_colours():
    total = A.sum(axis=2, keepdims=True)
    close(conversion.RGB2cRGB.invoke(byte_image(A)), A / np.maximum(total, 1), 1e-9)
    np.testing.assert_array_equal(pixels(conversion.RGB2RGB64.invoke(byte_image(A))), A // 64 * 64)


def test_hsy():
    hsy = doubles(conversion.RGB2HSY.invoke(byte_image(A)))
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    alpha, beta = r - g / 2 - b / 2, math.sqrt(3) / 2 * (g - b)
    np.testing.assert_allclose(hsy[..., 0], np.arctan2(beta, alpha) / math.tau % 1.0, atol=1e-7)
    np.testing.assert_allclose(hsy[..., 1], X.max(axis=2) - X.min(axis=2), atol=1e-12)
    np.testing.assert_allclose(hsy[..., 2], 0.299 * r + 0.587 * g + 0.114 * b, atol=1e-12)


@pytest.mark.parametrize(
    "there, back",
    [("RGB2HSY", "HSY2RGB"), ("RGB2YUV", "YUV2RGB"), ("RGB2XYZ", "XYZ2RGB")],
)
def test_colour_round_trips(there, back):
    converted = getattr(conversion, there).invoke(byte_image(A))
    restored = getattr(conversion, back).invoke(converted)
    # The published inverse matrices are rounded to three or four digits.
    assert np.abs(pixels(restored).astype(int) - A).max() <= 1


def test_lab_round_trip_and_reference_white():
    xyz = conversion.RGB2XYZ.invoke(byte_image(A))
    again = conversion.LAB2XYZ.invoke(conversion.XYZ2LAB.invoke(xyz))
    np.testing.assert_allclose(doubles(again), doubles(xyz), atol=1e-4)
    white = conversion.XYZ2LAB.invoke(
        conversion.RGB2XYZ.invoke(byte_image(np.full((1, 1, 3), 255)))
    )
    np.testing.assert_allclose(white.getDoubleArray(), [100.0, 0.0, 0.0], atol=0.02)


def test_angle_to_colour_has_that_hue():
    hues = np.linspace(0.0, 0.99, 12).reshape(3, 4)
    rgb = pixels(conversion.Angular2Color.invoke(double_image(hues))) / 255.0
    got = np.array([[colorsys.rgb_to_hsv(*p)[0] for p in row] for row in rgb])
    # Angular2Color turns the wheel by a quarter; HSV and HSY hues differ by a few degrees.
    difference = np.abs((got - (hues - 0.25)) % 1.0)
    assert np.minimum(difference, 1 - difference).max() < 0.04


def test_colour_distances():
    reference = np.array([0.8, 0.5, 0.2])
    expected = np.linalg.norm(X - reference, axis=2) / math.sqrt(3)
    plain = conversion.EuclideanDistanceFromRGBColor.invoke(byte_image(A), *reference, False)
    close(plain, expected, 1e-9)
    bent = conversion.EuclideanDistanceFromRGBColor.invoke(byte_image(A), *reference, True)
    close(bent, 1 / (1 + np.exp(-5 * (expected - 0.5))), 1e-9)
    same = np.array([[[204, 127, 51]]])
    distance = conversion.EuclideanDistanceFromLABColor.invoke(
        byte_image(same), *(same[0, 0] / 255)
    )
    assert distance.getDoubleArray()[0] < 0.01


def test_hue_distance_is_circular():
    hues = np.linspace(0.0, 1.0, 21).reshape(3, 7)
    expected = np.abs((hues - 0.9 + 0.5) % 1.0 - 0.5) * 2
    close(conversion.Hue2Distance.invoke(double_image(hues), 0.9), expected, 1e-9)


@pytest.mark.parametrize(
    "name, bins",
    [
        ("NonUniformHSY733", (7, 3, 3)),
        ("NonUniformHSY744", (7, 4, 4)),
        ("NonUniformHSY833", (8, 3, 3)),
    ],
)
def test_non_uniform_quantisation_fills_its_levels(name, bins):
    values = np.random.default_rng(3).integers(0, 256, (40, 40, 3))
    out = pixels(getattr(conversion, name).invoke(byte_image(values)))
    for channel, count in enumerate(bins):
        assert set(np.unique(out[..., channel])) == set(range(count))


def test_integer_images_round_trip_bytes():
    image = IntegerImage(256, 1, 1)
    image.setDoubleArray(np.arange(256) / 255.0)
    assert image.getByteArray().tolist() == list(range(256))
    assert image.getDoubleArray()[[0, 255]].tolist() == [0.0, 1.0]


# Values outside [0, 1], which only a DoubleImage holds, show where each operator clips.
WIDE_X = np.array([[-1.5, -0.2, 0.25, 0.75, 1.5, 3.0]])
WIDE_Y = np.array([[0.5, -0.5, 0.5, 0.75, 1.5, -0.5]])


@pytest.mark.parametrize(
    "name, law",
    [
        ("Addition", lambda x, y: np.clip(x + y, 0, 1)),
        ("Subtraction", lambda x, y: np.clip(x - y, 0, 1)),
        ("Multiplication", lambda x, y: np.clip(x * y, 0, 1)),
        ("Average", lambda x, y: (x + y) / 2),
        ("AbsSubtraction", lambda x, y: np.abs(x - y)),
        ("Maximum", np.maximum),
        ("Minimum", np.minimum),
    ],
)
def test_binary_arithmetic_on_wide_and_mixed_images(name, law):
    operator = getattr(arithmetic, name)
    close(operator.invoke(double_image(WIDE_X), double_image(WIDE_Y)), law(WIDE_X, WIDE_Y), 0)
    # One DoubleImage, on either side, is enough for a double result that keeps every value.
    byte, wide = A[:1, :6, 0], WIDE_X
    for first, second, x, y in [
        (byte_image(byte), double_image(wide), byte / 255.0, wide),
        (double_image(wide), byte_image(byte), wide, byte / 255.0),
    ]:
        result = operator.invoke(first, second)
        assert isinstance(result, DoubleImage)
        close(result, law(x, y), 0)


@pytest.mark.parametrize("constant", [-0.5, 0.5])
def test_constant_arithmetic_clips_a_double_image(constant):
    image = double_image(WIDE_X)
    close(arithmetic.AdditionC.invoke(image, constant), np.clip(WIDE_X + constant, 0, 1), 0)
    close(arithmetic.SubtractionC.invoke(image, constant), np.clip(WIDE_X - constant, 0, 1), 0)


@pytest.mark.parametrize("bit", [0, 9])
def test_quantization_rejects_a_bit_count_outside_a_byte(bit):
    with pytest.raises(GlobalException):
        logical.Quantization.invoke(byte_image(A), bit)


def test_equal_allows_for_rounding_only():
    half = double_image(np.array([[0.5]]))
    assert arithmetic.Equal.invoke(half, double_image(np.array([[0.5 + 3e-9]])))
    assert not arithmetic.Equal.invoke(half, double_image(np.array([[0.5 + 3e-8]])))
    # Against anything but another IntegerImage, the tolerance applies to integers too.
    levels = IntegerImage(1, 1, 1)
    levels.setDoubleArray(np.array([0.5]))
    assert arithmetic.Equal.invoke(levels, double_image(np.array([[0.5 + 3e-9]])))
    assert arithmetic.Equal.invoke(double_image(np.array([[0.5 + 3e-9]])), levels)


def test_arithmetic_on_infinities_does_not_warn():
    # RuntimeWarning is an error under pytest, so an unguarded inf - inf fails here.
    x = double_image(np.array([[np.inf, np.inf, 0.0]]))
    y = double_image(np.array([[np.inf, -np.inf, np.inf]]))
    for name in ("Addition", "Subtraction", "AbsSubtraction", "Multiplication", "Average"):
        getattr(arithmetic, name).invoke(x, y)
    arithmetic.AdditionC.invoke(x, -np.inf)
    arithmetic.SubtractionC.invoke(x, np.inf)
    assert arithmetic.Equal.invoke(x, x)
    assert not arithmetic.Equal.invoke(x, y)

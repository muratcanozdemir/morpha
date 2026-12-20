"""NumPy conversion and image files."""

from __future__ import annotations

import numpy as np
import pytest

from morpha import (
    BooleanImage,
    ByteImage,
    DoubleImage,
    GlobalException,
    IntegerImage,
    from_numpy,
)
from morpha.algorithms.io import LoadImage, SaveImage


def ramp(dtype, shape=(3, 5)):
    return np.arange(int(np.prod(shape))).reshape(shape).astype(dtype)


@pytest.mark.parametrize(
    "array, cls, dtype",
    [
        (ramp(np.uint8) * 18, ByteImage, np.uint8),
        (ramp(np.int64) - 7, IntegerImage, np.int32),
        (ramp(np.uint16) * 4000, IntegerImage, np.int32),
        (ramp(np.float32) / 7, DoubleImage, np.float64),
        (ramp(np.int64) % 2 == 0, BooleanImage, np.bool_),
    ],
)
def test_numpy_round_trip(array, cls, dtype):
    image = from_numpy(array)
    assert type(image) is cls
    assert (image.getXDim(), image.getYDim(), image.getCDim()) == (5, 3, 1)
    out = image.to_numpy()
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, array)
    np.testing.assert_array_equal(np.asarray(image), array)


def test_layout_is_row_column_channel():
    array = ramp(np.uint8, (2, 3, 4))
    image = from_numpy(array)
    assert image.getXYCByte(2, 1, 3) == array[1, 2, 3]
    np.testing.assert_array_equal(image.to_numpy(), array)


def test_conversions_copy():
    array = ramp(np.float64)
    image = from_numpy(array)
    array[0, 0] = 99.0
    image.to_numpy()[0, 1] = 99.0
    assert image.getXYDouble(0, 0) == 0.0
    assert image.getXYDouble(1, 0) == 1.0
    with pytest.raises(ValueError):
        np.array(image, copy=False)


def test_non_contiguous_and_big_endian_input():
    array = ramp(np.int32, (4, 6))
    np.testing.assert_array_equal(from_numpy(array[::2, ::-1]).to_numpy(), array[::2, ::-1])
    np.testing.assert_array_equal(from_numpy(array.astype(">i4")).to_numpy(), array)


@pytest.mark.parametrize(
    "array",
    [
        np.zeros(4),
        np.zeros((0, 4)),
        np.zeros((2, 2, 2, 2)),
        np.zeros((2, 2), dtype=complex),
        np.array([[2**31]]),
        np.array([[-(2**31) - 1]]),
    ],
)
def test_from_numpy_rejects(array):
    with pytest.raises(GlobalException):
        from_numpy(array)


@pytest.mark.parametrize("suffix", [".png", ".tif"])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_byte_files_round_trip(tmp_path, suffix, channels):
    pytest.importorskip("PIL")
    shape = (3, 5) if channels == 1 else (3, 5, channels)
    array = ramp(np.uint8, shape) * 4
    path = str(tmp_path / f"a{suffix}")
    SaveImage.invoke(from_numpy(array), path)
    image = LoadImage.invoke(path)
    assert type(image) is ByteImage
    np.testing.assert_array_equal(image.to_numpy(), array)


def test_jpeg_loads_as_bytes(tmp_path):
    pytest.importorskip("PIL")
    path = str(tmp_path / "a.jpg")
    SaveImage.invoke(from_numpy(np.full((8, 8, 3), 128, np.uint8)), path)
    image = LoadImage.invoke(path)
    assert type(image) is ByteImage
    assert image.to_numpy().shape == (8, 8, 3)


def test_boolean_round_trip(tmp_path):
    pytest.importorskip("PIL")
    array = ramp(np.int64) % 3 == 0
    path = str(tmp_path / "a.png")
    SaveImage.invoke(from_numpy(array), path)
    image = LoadImage.invoke(path)
    assert type(image) is BooleanImage
    np.testing.assert_array_equal(image.to_numpy(), array)


@pytest.mark.parametrize("suffix", [".png", ".tif"])
def test_sixteen_bit(tmp_path, suffix):
    pytest.importorskip("PIL")
    array = ramp(np.int32) * 4000
    path = str(tmp_path / f"a{suffix}")
    SaveImage.invoke(from_numpy(array), path)
    image = LoadImage.invoke(path)
    assert type(image) is DoubleImage
    np.testing.assert_array_equal(image.to_numpy(), array / 65535)
    labels = LoadImage.invoke(path, labels=True)
    assert type(labels) is IntegerImage
    np.testing.assert_array_equal(labels.to_numpy(), array)


def test_wide_labels_need_tiff(tmp_path):
    pytest.importorskip("PIL")
    array = np.array([[-5, 70000]])
    with pytest.raises(GlobalException):
        SaveImage.invoke(from_numpy(array), str(tmp_path / "a.png"))
    path = str(tmp_path / "a.tif")
    SaveImage.invoke(from_numpy(array), path)
    image = LoadImage.invoke(path)
    assert type(image) is IntegerImage
    np.testing.assert_array_equal(image.to_numpy(), array)


def test_float_tiff(tmp_path):
    pytest.importorskip("PIL")
    array = np.array([[-1.5, 0.25, 3.0]])
    path = str(tmp_path / "a.tiff")
    SaveImage.invoke(from_numpy(array), path)
    image = LoadImage.invoke(path)
    assert type(image) is DoubleImage
    np.testing.assert_array_equal(image.to_numpy(), array)


@pytest.mark.parametrize(
    "array, name",
    [
        (np.zeros((2, 2)), "a.png"),
        (np.zeros((2, 2), np.int32), "a.jpg"),
        (np.zeros((2, 2, 3)), "a.tif"),
        (np.zeros((2, 2, 5), np.uint8), "a.tif"),
    ],
)
def test_save_rejects(tmp_path, array, name):
    pytest.importorskip("PIL")
    with pytest.raises(GlobalException):
        SaveImage.invoke(from_numpy(array), str(tmp_path / name))


def test_palette_and_exif_orientation(tmp_path):
    PILImage = pytest.importorskip("PIL.Image")
    paletted = PILImage.new("P", (2, 1))
    paletted.putpalette([10, 20, 30, 40, 50, 60])
    paletted.putpixel((1, 0), 1)
    path = str(tmp_path / "p.png")
    paletted.save(path)
    np.testing.assert_array_equal(LoadImage.invoke(path).to_numpy(), [[[10, 20, 30], [40, 50, 60]]])
    np.testing.assert_array_equal(LoadImage.invoke(path, labels=True).to_numpy(), [[0, 1]])

    exif = PILImage.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    path = str(tmp_path / "r.png")
    PILImage.new("L", (4, 2)).save(path, exif=exif)
    assert LoadImage.invoke(path).to_numpy().shape == (4, 2)

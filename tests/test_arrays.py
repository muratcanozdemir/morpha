"""``invoke`` takes NumPy arrays where it takes images."""

import importlib
import inspect
import pkgutil

import numpy as np
import pytest

import morpha.algorithms
from morpha import from_numpy
from morpha.algorithms.arithmetic import Addition
from morpha.algorithms.frequential import FFT
from morpha.algorithms.histogram import Histogram, Histogram2Image
from morpha.algorithms.mm.gray import GDilation
from morpha.util.se.FlatSE import FlatSE

PIXELS = np.arange(30, dtype=np.uint8).reshape(5, 6) * 8


def test_array_in_array_out():
    se = FlatSE.square(3)
    result = GDilation.invoke(PIXELS, se)
    assert isinstance(result, np.ndarray) and result.dtype == np.uint8
    assert np.array_equal(result, GDilation.invoke(from_numpy(PIXELS), se).to_numpy())
    assert np.array_equal(GDilation.invoke(se=se, image=PIXELS), result)


def test_mixed_arguments_and_list_results():
    assert isinstance(Addition.invoke(PIXELS, from_numpy(PIXELS)), np.ndarray)
    assert all(isinstance(part, np.ndarray) for part in FFT.invoke(PIXELS, False, 2))
    assert Histogram.invoke(PIXELS, False) == Histogram.invoke(from_numpy(PIXELS), False)


def test_arrays_that_are_not_images_are_left_alone():
    histogram = np.array(Histogram.invoke(PIXELS, False))
    assert not isinstance(Histogram2Image.invoke(histogram), np.ndarray)


def _algorithms():
    for info in pkgutil.walk_packages(morpha.algorithms.__path__, "morpha.algorithms."):
        for value in vars(importlib.import_module(info.name)).values():
            if inspect.isclass(value) and value.__module__ == info.name and "invoke" in vars(value):
                yield value


@pytest.mark.parametrize("cls", list(_algorithms()), ids=lambda cls: cls.__name__)
def test_every_invoke_is_wrapped(cls):
    assert hasattr(cls.invoke, "__wrapped__")

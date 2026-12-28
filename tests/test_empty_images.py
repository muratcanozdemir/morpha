"""Features that normalise by the image's content raise on an image with no foreground,
and keep NaN for a single scale that happens to be empty."""

import importlib
import inspect
import pkgutil

import numpy as np
import pytest

import morpha.algorithms
from morpha import GlobalException
from morpha.algorithms.texture import SpatialCircularGranulometry
from morpha.util.se.FlatSE import FlatSE

SQUARE = np.zeros((12, 12), np.uint8)
SQUARE[2:10, 3:9] = 200
ARGUMENTS = {"int": 2, "float": 0.5, "bool": False}


def _features():
    for info in pkgutil.walk_packages(morpha.algorithms.__path__, "morpha.algorithms."):
        for value in vars(importlib.import_module(info.name)).values():
            if inspect.isclass(value) and value.__module__ == info.name and "invoke" in vars(value):
                signature = inspect.signature(value.invoke)
                if signature.return_annotation in ("float", "list[float]", "list[int]"):
                    yield value


def _call(feature, image):
    arguments = []
    for parameter in inspect.signature(feature.invoke).parameters.values():
        annotation = str(parameter.annotation)
        if parameter.default is not parameter.empty:
            break
        if annotation in ("Image", "AnyImage", "Image | np.ndarray"):
            arguments.append(image)
        elif annotation == "FlatSE":
            arguments.append(FlatSE.square(3))
        elif annotation in ARGUMENTS:
            arguments.append(ARGUMENTS[annotation])
        else:
            pytest.skip(f"needs a {annotation}")
    return feature.invoke(*arguments)


@pytest.mark.parametrize("feature", list(_features()), ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("shape", [(12, 12), (12, 12, 3)], ids=["gray", "colour"])
def test_no_nan_from_an_empty_image(feature, shape):
    try:
        result = _call(feature, np.zeros(shape, np.uint8))
    except GlobalException:
        return
    assert not np.isnan(result).any()


def test_one_empty_scale_stays_nan():
    result = np.array(SpatialCircularGranulometry.invoke(SQUARE, 2, 2, 2, 2))
    assert np.isnan(result).any() and not np.isnan(result).all()

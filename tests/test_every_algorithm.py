"""Every algorithm, on several kinds of input: it gives a result or raises ``GlobalException``,
leaves its inputs alone and gives the same result twice.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import morpha.algorithms
from morpha import BooleanImage, ByteImage, DoubleImage, GlobalException, IntegerImage, Point
from morpha.algorithms.mm.gray.connected.attribute.Area import Area
from morpha.algorithms.mm.multi.connected.attribute.MultiArea import MultiArea
from morpha.Image import Image
from morpha.util.ordering.Lexico import Lexico
from morpha.util.se import FlatSE, NonFlatSE
from morpha.util.se.FloatingFlatSE import FloatingFlatSE

# Not run on images, or given arguments that are specific enough to have their own tests.
SKIPPED = {
    "ComponentTree",
    "LoadFLO",
    "LoadImage",
    "LoadRAW",
    "Seg2Image",
    "SaveImage",
    "IDFT2D",
    "IFFT",
    "Histogram2Image",
    "ReversePCA",
    "Attribute",
    "MultiAttribute",
    "Node",
    "MaxTreeNode",
}


def algorithms() -> dict[str, type]:
    found = {}
    for module in pkgutil.walk_packages(morpha.algorithms.__path__, "morpha.algorithms."):
        name = module.name.rsplit(".", 1)[1]
        cls = getattr(importlib.import_module(module.name), name, None)
        if inspect.isclass(cls) and hasattr(cls, "invoke") and name not in SKIPPED:
            found[module.name.removeprefix("morpha.algorithms.")] = cls
    return found


ALGORITHMS = algorithms()


def noise(kind: type, cdim: int, shape=(11, 13), seed=1) -> Image:
    ydim, xdim = shape
    values = np.random.default_rng(seed).integers(0, 256, size=ydim * xdim * cdim)
    image = kind(xdim, ydim, cdim)
    image.setByteArray(values)
    return image


def blob() -> ByteImage:
    pixels = np.zeros((11, 13), np.uint8)
    pixels[2:9, 3:10] = 255
    pixels[4:6, 5:7] = 0
    image = ByteImage(13, 11, 1)
    image.setByteArray(pixels.reshape(-1))
    return image


def infinite(cdim: int, seed: int) -> DoubleImage:
    values = np.random.default_rng(seed).random(11 * 13 * cdim)
    values[::5] = np.inf
    values[2::7] = -np.inf
    image = DoubleImage(13, 11, cdim)
    image.setDoubleArray(values)
    return image


def boolean(seed: int) -> BooleanImage:
    image = BooleanImage(13, 11, 1)
    image.setBooleanArray(np.random.default_rng(seed).random(11 * 13) < 0.5)
    return image


def doubles(cdim: int, seed: int, values) -> DoubleImage:
    image = DoubleImage(13, 11, cdim)
    image.setDoubleArray(values(np.random.default_rng(seed), 11 * 13 * cdim))
    return image


def with_nan(rng: np.random.Generator, size: int) -> np.ndarray:
    values = rng.random(size)
    values[::5] = np.nan
    return values


def outside_unit_range(rng: np.random.Generator, size: int) -> np.ndarray:
    return rng.random(size) * 20 - 10


def huge(rng: np.random.Generator, size: int) -> np.ndarray:
    return rng.choice([1e308, -1e308, 0.0, 1e-320], size)


def extremes(seed: int) -> IntegerImage:
    info = np.iinfo(np.int32)
    image = IntegerImage(13, 11, 1)
    values = np.random.default_rng(seed).choice([info.min, info.max, 0, -1, 5], 11 * 13)
    image.setIntArray(values)
    return image


INPUTS = {
    "byte": lambda seed: noise(ByteImage, 1, seed=seed),
    "colour": lambda seed: noise(ByteImage, 3, seed=seed),
    "double": lambda seed: noise(DoubleImage, 1, seed=seed),
    "integer": lambda seed: noise(IntegerImage, 1, seed=seed),
    "blob": lambda seed: blob(),
    "dot": lambda seed: noise(ByteImage, 1, (1, 1), seed),
    "line": lambda seed: noise(ByteImage, 1, (1, 7), seed),
    "zero": lambda seed: ByteImage(13, 11, 1),
    "infinite": lambda seed: infinite(1, seed),
    "infinite colour": lambda seed: infinite(3, seed),
    "boolean": boolean,
    "extreme integers": extremes,
    "nan": lambda seed: doubles(1, seed, with_nan),
    "nan colour": lambda seed: doubles(3, seed, with_nan),
    "outside [0, 1]": lambda seed: doubles(1, seed, outside_unit_range),
    "huge": lambda seed: doubles(1, seed, huge),
    "two channels": lambda seed: noise(ByteImage, 2, seed=seed),
    "column": lambda seed: noise(ByteImage, 1, (7, 1), seed),
}

VALUES = {
    "alpha": 0.5,
    "area": 3,
    "band": 0.2,
    "bandwidth": 1.0,
    "aspectRatio": 0.5,
    "attribute": "area",
    "bins": 8,
    "bit": 3,
    "blue": 0.2,
    "green": 0.5,
    "red": 0.8,
    "sigma": 1.0,
    "coeffs": 5,
    "color": [255, 0, 0],
    "connectivity": 8,
    "constant": 0.25,
    "deviation": 0.1,
    "direction": 0,
    "distance": 0,
    "epsilon": 1.0,
    "filteringStrategy": None,
    "filled": True,
    "flag": True,
    "inverse": True,
    "fractionOfPerimeter": 0.2,
    "h": 10,
    "height": 5,
    "width": 5,
    "highThreshold": 0.3,
    "lowThreshold": 0.1,
    "howManyAngles": 4,
    "howManyCircles": 2,
    "initialLen": 3,
    "interpolation": 1,
    "labels": False,
    "lambda_": 3,
    "len": 2,
    "levels": 256,
    "nonlinear": False,
    "length": 2,
    "llimit": 10,
    "ulimit": 200,
    "m": 1,
    "n": 3,
    "maskSize": 3,
    "mean": 0.5,
    "method": 1,
    "momentX": 2,
    "momentY": 0,
    "momentx": 2,
    "momenty": 0,
    "normalized": True,
    "offset": 0.0,
    "omega": 0.5,
    "or_": Lexico(),
    "vo": Lexico(),
    "order": 1,
    "orientations": [0.0, 1.5],
    "outputType": 2,
    "p1": Point(0, 0),
    "p2": Point(1, 1),
    "percent": 0.5,
    "phaseOffset": 0.0,
    "power": 2.0,
    "probability": 0.1,
    "rank": 1,
    "ratioX": 1.5,
    "ratioY": 0.5,
    "refHue": 0.3,
    "scales": 2,
    "sdev": 0.1,
    "seed": Point(0, 0),
    "shifted": False,
    "size": 3,
    "spatial": 2.0,
    "minimum": 1,
    "weight": 0.25,
    "slides": 4,
    "startSize": 3,
    "step": 1,
    "theta": 30.0,
    "threshold": 0.5,
    "type": 0,
    "valuation": 0,
    "wavelength": 4.0,
    "windowRadius": 2,
}


def argument(algorithm: str, parameter: inspect.Parameter, make, seed: int):
    name, annotation = parameter.name, str(parameter.annotation)
    if name == "se":
        if ".nonflat." in algorithm:
            return NonFlatSE.box(3, 3, 0.1)
        if algorithm == "linear.Convolution":
            return NonFlatSE.box(3, 3, 1.0)
        if ".floating." in algorithm:
            return FloatingFlatSE.circle(2, 8)
        return FlatSE.square(3)
    if name == "c":
        return MultiArea(3) if ".multi." in algorithm else Area(3)
    if name == "criteria":
        return [Area(3)]
    if name == "channel":
        return 0
    if algorithm.startswith("flatzones.") and name in ("alpha", "omega"):
        return 0.1 if "AngularQFZ" in annotation or "float" in annotation else 20
    # Masks and label maps, by name, where the annotation says only "Image".
    if name in ("labels", "labelImage") and "bool" not in annotation and "Image" in annotation:
        labels = IntegerImage(make(seed).getXDim(), make(seed).getYDim(), 1)
        labels.setIntArray(np.arange(labels.getSize()) // 3)
        return labels
    if "Image" in annotation:
        return make(seed + 1 if name in ("image2", "mask", "reference", "filtered") else seed)
    return VALUES[name]


def arguments(algorithm: str, make) -> list:
    signature = inspect.signature(ALGORITHMS[algorithm].invoke)
    return [argument(algorithm, p, make, 1) for p in signature.parameters.values()]


def snapshot(value):
    """A comparable copy of a result or an argument."""
    if isinstance(value, Image):
        return (
            type(value).__name__,
            value.getXDim(),
            value.getYDim(),
            value.getCDim(),
            value._pixels.tobytes(),
        )
    if isinstance(value, np.ndarray):
        return (value.shape, value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(snapshot(v) for v in value)
    if isinstance(value, Point):
        return (value.x, value.y)
    if isinstance(value, float):
        return "nan" if value != value else value
    return value if isinstance(value, (int, str, bool, type(None))) else type(value).__name__


def run(algorithm: str, args: list):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ALGORITHMS[algorithm].invoke(*args)
        except GlobalException as error:
            return f"raised: {error}"


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_algorithm(algorithm, kind):
    args = arguments(algorithm, INPUTS[kind])
    before = snapshot(args)
    first = run(algorithm, args)
    assert snapshot(args) == before, "an argument was changed"
    assert first is not None
    if not algorithm.startswith("noise."):
        assert snapshot(run(algorithm, arguments(algorithm, INPUTS[kind]))) == snapshot(first)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_result_has_the_annotated_type(algorithm):
    """The package is typed: what ``invoke`` returns is what it says it returns."""
    annotated = str(inspect.signature(ALGORITHMS[algorithm].invoke).return_annotation).strip("'")
    if annotated == "AnyImage":
        annotated = "Image"
    elif not annotated.startswith("list"):
        annotated = annotated.split(" | ")[0]  # images in, so not the array alternative
    for make in INPUTS.values():
        result = run(algorithm, arguments(algorithm, make))
        if isinstance(result, str) and result.startswith("raised: "):
            continue
        if annotated in ("float", "int", "bool"):
            assert type(result).__name__ == annotated
        elif annotated.startswith("list"):
            assert type(result) is list
            if annotated in ("list[float]", "list[int]"):
                assert {type(v).__name__ for v in result} <= {annotated[5:-1]}
        elif annotated.endswith("Image"):
            assert isinstance(result, Image)


def parameters(kind: str) -> list:
    """``(algorithm, position, name)`` for every argument annotated ``kind``."""
    return [
        pytest.param(name, i, p.name, id=f"{name}-{p.name}")
        for name, cls in ALGORITHMS.items()
        for i, p in enumerate(inspect.signature(cls.invoke).parameters.values())
        if str(p.annotation) == kind
    ]


@pytest.mark.parametrize("algorithm, position, name", parameters("float"))
def test_nan_arguments_are_rejected(algorithm, position, name):
    args = arguments(algorithm, INPUTS["byte"])
    for nan in (float("nan"), np.float32("nan")):
        args[position] = nan
        with pytest.raises(GlobalException, match=f"{name} must not be NaN"):
            ALGORITHMS[algorithm].invoke(*args)


@pytest.mark.parametrize("value", [-1e308, -1.0, 0.0, 1e308, np.inf, -np.inf])
@pytest.mark.parametrize("algorithm, position, name", parameters("float"))
def test_extreme_arguments(algorithm, position, name, value):
    args = arguments(algorithm, INPUTS["blob"])
    args[position] = value
    if algorithm == "geometric.Resample" and value == 1e308:
        pytest.skip("asks for billions of pixels, which some machines can allocate")
    assert run(algorithm, args) is not None


def test_every_module_is_covered():
    """A new algorithm is picked up here without anyone listing it."""
    root = Path(morpha.algorithms.__file__).parent
    assert len(ALGORITHMS) > 0.8 * sum(not p.name.startswith("_") for p in root.rglob("*.py"))

"""Base class of every algorithm.

Subclasses name their inputs and outputs in ``inputFields`` and ``outputFields``; ``preprocess``
binds the inputs, runs ``execute`` and returns the output.

Each subclass's static ``invoke`` also takes NumPy arrays where it takes images, converting them
as ``from_numpy`` does; if it was given one, the images it returns come back as arrays.
"""

from __future__ import annotations

import functools
import inspect
import numbers
from abc import ABC, abstractmethod

import numpy as np

from .GlobalException import GlobalException
from .Image import Image

_IMAGE_ANNOTATIONS = {
    "AnyImage",
    "Image",
    "BooleanImage",
    "ByteImage",
    "DoubleImage",
    "IntegerImage",
}


def _toArrays(result):
    if isinstance(result, Image):
        return result.to_numpy()
    if isinstance(result, (list, tuple)):
        return type(result)(_toArrays(item) for item in result)
    return result


def _holdsNaN(value) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_holdsNaN(item) for item in value)
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _requireIntegers(signature: inspect.Signature, names: list[str], args, kwargs) -> None:
    """Raise if one of the arguments ``names`` is given something other than an integer."""
    arguments = signature.bind(*args, **kwargs).arguments
    for name in names:
        if name in arguments and not isinstance(arguments[name], numbers.Integral):
            raise GlobalException(f"{name} must be an integer, got {arguments[name]!r}")


def _acceptingArrays(invoke):
    signature = inspect.signature(invoke)
    images = [
        name
        for name, parameter in signature.parameters.items()
        if str(parameter.annotation).split(" |")[0].strip("'") in _IMAGE_ANNOTATIONS
    ]
    integers = [
        name
        for name, parameter in signature.parameters.items()
        if str(parameter.annotation).strip("'") == "int"
    ]

    @functools.wraps(invoke)
    def wrapper(*args, **kwargs):
        for value in (*args, *kwargs.values()):
            if isinstance(value, Image) and not value.getSize():
                raise GlobalException("The image has no pixels")
        if any(_holdsNaN(value) for value in (*args, *kwargs.values())):
            bound = signature.bind(*args, **kwargs)
            name = next(n for n, v in bound.arguments.items() if _holdsNaN(v))
            raise GlobalException(f"{name} must not be NaN")
        converted = False
        if any(isinstance(value, np.ndarray) for value in (*args, *kwargs.values())):
            from ._interop import from_numpy

            bound = signature.bind(*args, **kwargs)
            for name in images:
                value = bound.arguments.get(name)
                if isinstance(value, np.ndarray):
                    bound.arguments[name] = from_numpy(value)
                    converted = True
            args, kwargs = bound.args, bound.kwargs
        try:
            result = invoke(*args, **kwargs)
        except (TypeError, IndexError, ValueError):
            # A float where a count or a size belongs; whole-number arguments are not at fault.
            _requireIntegers(signature, integers, args, kwargs)
            raise
        return _toArrays(result) if converted else result

    return wrapper


class Algorithm(ABC):
    """Abstract base class for all algorithms."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in ("invoke", "invokeAll"):
            method = cls.__dict__.get(name)
            if isinstance(method, staticmethod):
                setattr(cls, name, staticmethod(_acceptingArrays(method.__func__)))

    def __init__(self):
        self.inputFields = ""
        self.outputFields = ""
        self._output = None

    # ------------------------------------------------------------------
    @staticmethod
    def _getFields(s: str) -> list[str]:
        return [t.strip() for t in s.split(",") if t.strip()]

    def _setInputFields(self, params) -> None:
        inputFieldNames = self._getFields(self.inputFields)

        if len(inputFieldNames) != len(params):
            raise GlobalException(f"Requires {len(inputFieldNames)} parameters!")

        for name, value in zip(inputFieldNames, params):
            if not hasattr(self, name):
                raise GlobalException(
                    f"{type(self).__name__} declares input field '{name}' but has no such attribute"
                )
            setattr(self, name, value)

    def _getOutputFields(self) -> None:
        outputFieldNames = self._getFields(self.outputFields)

        if not outputFieldNames:
            return

        self._output = [getattr(self, name) for name in outputFieldNames]

    # ------------------------------------------------------------------
    def preprocess(self, *params):
        """Bind inputs, execute, and return the first declared output."""
        self._setInputFields(params)
        self.execute()
        self._getOutputFields()

        if not self._output:
            return None
        return self._output[0]

    def preprocessAll(self, *params):
        """Bind inputs, execute, and return the full list of outputs."""
        self._setInputFields(params)
        self.execute()
        self._getOutputFields()

        if not self._output:
            return None
        return self._output

    @abstractmethod
    def execute(self) -> None:
        """Run the algorithm, reading input fields and writing output fields."""

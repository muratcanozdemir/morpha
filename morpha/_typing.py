"""Typing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

if TYPE_CHECKING:
    from .Image import Image

# The value of an algorithm's input and output fields until ``preprocess`` or ``execute``
# assigns them, so that each can be declared with the type it has from then on.
UNSET: Any = None

# What ``invoke`` takes where it takes an image and returns one: an image gives an image, and a
# NumPy array gives an array.
AnyImage = TypeVar("AnyImage", "Image", np.ndarray)

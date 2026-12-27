"""Repeating a step until it changes nothing."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import blake2b

import numpy as np

from ...GlobalException import GlobalException
from ...Image import Image


def untilStable(image: Image, step: Callable[[Image], Image]) -> Image:
    """Apply ``step`` to ``image`` until the pixels stay exactly as they are.

    A vector ordering that is not transitive, such as ``CompositeOrdering``, can lead the steps
    round a cycle instead; that raises.
    """
    seen: set[bytes] = set()
    while True:
        following = step(image)
        pixels = following.getDoubleArray()
        if np.array_equal(pixels, image.getDoubleArray(), equal_nan=True):
            return following
        digest = blake2b(pixels.tobytes()).digest()
        if digest in seen:
            raise GlobalException("the steps go round in a cycle: the ordering is not transitive")
        seen.add(digest)
        image = following

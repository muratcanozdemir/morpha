"""Skip a ground-truth module where its reference library is not installed, unless
MORPHA_REQUIRE_GROUND_TRUTH says it must be."""

from __future__ import annotations

import importlib
import os

import pytest


def reference(name: str):
    if os.environ.get("MORPHA_REQUIRE_GROUND_TRUTH"):
        return importlib.import_module(name)
    return pytest.importorskip(name)

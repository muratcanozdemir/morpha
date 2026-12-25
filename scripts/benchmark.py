#!/usr/bin/env python3
"""Times common operators beside the same operation in another library.

    uv run --group test python scripts/benchmark.py [--size N] [--repeat N] [--only TEXT]

The image is the camera demo image, tiled or cropped to ``size`` x ``size``.
Each time is the fastest of ``repeat`` runs, after one run that is not counted.
A reference that is not installed, or has no such operator, shows as ``-``.
References compute the closest operation they have, not always the same result.
"""

from __future__ import annotations

import argparse
import importlib
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from morpha import _accel
from morpha.algorithms.hierarchy import AlphaTree, MaxTree, TreeOfShapes
from morpha.algorithms.linear import Canny, MeanFilter, Sobel
from morpha.algorithms.mm.gray import GDilation, GRankFilter
from morpha.algorithms.mm.gray.connected import GAreaOpening
from morpha.algorithms.segmentation import OtsuThreshold
from morpha.util.se.FlatSE import FlatSE

IMAGE = Path(__file__).resolve().parent.parent / "docs" / "demos" / "input" / "camera.png"

Run = Callable[[np.ndarray], object]


def reference(module: str, name: str, call: Callable[..., object]) -> Run | None:
    """``call(function, image)`` for ``module.name``, or None without the module."""
    try:
        function = getattr(importlib.import_module(module), name)
    except ImportError:
        return None
    return lambda image: call(function, image)


def cases() -> list[tuple[str, Run, Run | None]]:
    square3, square15 = FlatSE.square(3), FlatSE.square(15)
    return [
        (
            "dilation 15x15",
            lambda a: GDilation.invoke(a, square15),
            reference("scipy.ndimage", "grey_dilation", lambda f, a: f(a, size=15)),
        ),
        (
            "mean filter 15x15",
            lambda a: MeanFilter.invoke(a, 15),
            reference("scipy.ndimage", "uniform_filter", lambda f, a: f(a.astype(float), 15)),
        ),
        (
            "rank filter (median) 3x3",
            lambda a: GRankFilter.invoke(a, square3, 4),
            reference("scipy.ndimage", "median_filter", lambda f, a: f(a, 3)),
        ),
        (
            "sobel",
            lambda a: Sobel.invoke(a, 0, False),
            reference("skimage.filters", "sobel", lambda f, a: f(a)),
        ),
        (
            "canny",
            lambda a: Canny.invoke(a, 50, 100),
            reference("skimage.feature", "canny", lambda f, a: f(a.astype(float))),
        ),
        ("otsu threshold", OtsuThreshold.invoke, None),
        (
            "area opening 64",
            lambda a: GAreaOpening.invoke(a, 64),
            reference("skimage.morphology", "area_opening", lambda f, a: f(a, 64)),
        ),
        (
            "max-tree",
            MaxTree.invoke,
            reference("skimage.morphology", "max_tree", lambda f, a: f(a, 1)),
        ),
        (
            "tree of shapes",
            TreeOfShapes.invoke,
            reference("higra", "component_tree_tree_of_shapes_image2d", lambda f, a: f(a)),
        ),
        ("alpha-tree", AlphaTree.invoke, None),
    ]


def fastest(run: Run, image: np.ndarray, repeat: int) -> float:
    run(image)  # imports, caches
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        run(image)
        times.append(time.perf_counter() - start)
    return min(times)


def load(size: int) -> np.ndarray:
    from PIL import Image

    image = np.asarray(Image.open(IMAGE).convert("L"))
    tiles = tuple(-(-size // side) for side in image.shape)
    return np.tile(image, tiles)[:size, :size].copy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Time common operators.")
    parser.add_argument("--size", type=int, default=512, help="side of the image (default 512)")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs (default 3)")
    parser.add_argument("--only", default="", help="run the cases whose name contains this")
    args = parser.parse_args(argv)
    if args.size < 1 or args.repeat < 1:
        parser.error("--size and --repeat must be at least 1")

    image = load(args.size)
    native = "with" if _accel.native is not None else "without"
    print(f"{args.size}x{args.size} uint8, {native} the Rust extension")
    print(f"{'operation':<26}{'morpha':>10}{'reference':>12}{'ratio':>9}")
    for name, run, other in cases():
        if args.only not in name:
            continue
        ours = fastest(run, image, args.repeat)
        if other is None:
            print(f"{name:<26}{ours:>9.3f}s{'-':>12}{'-':>9}", flush=True)
            continue
        theirs = fastest(other, image, args.repeat)
        print(f"{name:<26}{ours:>9.3f}s{theirs:>11.3f}s{ours / theirs:>9.1f}", flush=True)


if __name__ == "__main__":
    main()

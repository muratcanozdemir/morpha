from __future__ import annotations

from pathlib import Path

import pytest

from morpha import ByteImage
from morpha.algorithms.hough import HoughTransformCircle, HoughTransformLine, HoughTransformLine2

GOLDEN = Path(__file__).parent / "goldens" / "hough.txt"


def gray_vals(img) -> list[int]:
    vals = []
    for y in range(img.getYDim()):
        for x in range(img.getXDim()):
            for c in range(img.getCDim()):
                vals.append(img.getXYCByte(x, y, c))
    return vals


def make_img() -> ByteImage:
    img = ByteImage(16, 12, 1)
    img.fill(False)
    for x in range(16):
        img.setXYBoolean(x, 6, True)
    for y in range(12):
        img.setXYBoolean(8, y, True)
    return img


def load_golden() -> dict[str, list[str]]:
    rows = {}
    for ln in GOLDEN.read_text().splitlines():
        parts = ln.split("\t")
        rows[parts[0]] = parts
    return rows


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden not generated")
def test_hough_matches_golden():
    golden = load_golden()
    failures = []

    def check_gray(name, img):
        row = golden.get(name)
        if row is None:
            failures.append(f"{name}: missing from golden")
            return
        g_vals = [int(v) for v in row[4].split(",")] if len(row) > 4 and row[4] else []
        a_vals = gray_vals(img)
        if g_vals != a_vals:
            failures.append(f"{name}: value mismatch got={a_vals} want={g_vals}")

    img = make_img()
    check_gray("HoughTransformLine(img)", HoughTransformLine.invoke(img))

    assert not failures, f"{len(failures)} golden checks failed:\n  " + "\n  ".join(failures[:40])


def test_hough_display2d_files_smoke():
    img = make_img()
    assert HoughTransformLine2.invoke(img) is not None

    for xdim, ydim in [(20, 10), (10, 20), (14, 14)]:
        img = ByteImage(xdim, ydim, 1)
        img.fill(False)
        for x in range(xdim):
            img.setXYBoolean(x, ydim // 2, True)
        assert HoughTransformCircle.invoke(img) is not None

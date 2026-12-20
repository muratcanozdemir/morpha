# Known limitations

- `FFT` and `IFFT` always return zeros, and `DFT2D`/`IDFT2D` are not real
  transforms. Fourier-based shape descriptors inherit this.
- Some algorithms never terminate on `BooleanImage` input, among them
  `BFillHole`, `ConvexHull(filled=True)` and `DistanceTransform`.
- `BooleanImage.getDouble` returns 1.0 for a *false* pixel.

Docstrings in the [API reference](api/core.md) note further quirks.

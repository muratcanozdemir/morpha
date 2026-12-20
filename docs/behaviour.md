# Behaviour notes

- `invoke` raises on invalid input (usually `GlobalException`); it never returns
  `None` to signal an error.
- A `BooleanImage` pixel reads as `True` = 255, 1.0 or the largest integer, and
  `False` = 0, 0.0 or the smallest integer.
- Transcendental functions go through `morpha._numerics`, so results are the
  same bit for bit on every platform. `PCA` is the exception: it uses the
  platform's linear algebra, so its last bits can differ. Each eigenvector's
  largest component is positive.
- `Convolution` flips the kernel (true convolution, as `scipy.ndimage.convolve`
  with `mode="mirror"`); kernels with a non-zero sum are normalised by it.
- `ConvexHull` draws the hull edges as digital lines, so it may include pixels
  that touch the exact hull from outside.
- `DistanceTransform`, `FeatureTransform` and other byte-valued distances
  saturate at 255.
- Label images are single-channel `IntegerImage`s.
- Histograms, max-tree filters and `Watershed` read pixels as bytes, so a
  `DoubleImage` outside [0, 1] raises. Rescale it first. Where an algorithm
  takes `levels`, another number divides [0, 1] that finely.
- The vectorial reconstructions, `MLambdaLeveling` and `PCA` raise on NaN.
- Some normalised features are NaN when there is nothing to normalise by, such
  as for an all-black image.
- Watershed, flat zones and component labelling are 8-connected by default;
  pass `connectivity=4` to join only pixels that share an edge.

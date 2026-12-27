# Behaviour notes

- `invoke` raises on invalid input (usually `GlobalException`); it never returns
  `None` to signal an error. That includes an image with no pixels or no
  channels, a NaN argument, a negative standard deviation, tolerance or moment
  order, and a length, step or count too small to mean anything.
- Some too-small sizes are raised to the smallest usable one with a warning
  instead: the sides of the `FlatSE` shapes and of `MeanFilter` are odd and at
  least 3. A negative area or path length filters nothing.
- A `BooleanImage` pixel reads as `True` = 255, 1.0 or the largest integer, and
  `False` = 0, 0.0 or the smallest integer.
- A double written to a `ByteImage` or an `IntegerImage` is rounded to the
  nearest level and saturates outside [0, 1]. `IntegerImage` maps 0.0 to the
  smallest int32 and 1.0 to the largest, so byte 0 is the smallest and 255 the
  largest; an int32 level reads as the nearest byte.
- The vector erosions, dilations and everything built on them ignore samples
  outside the image, as the gray and binary ones do. The rank filters replicate
  the border instead, so that every rank exists at every pixel. `GRankFilter`,
  `GMedianFilter`, `GMedianMinimum` and `MRankFilter` take the element reflected
  through its centre, as a dilation does; this matters only for an asymmetric one.
- Transcendental functions go through `morpha._numerics`, so results are the
  same bit for bit on every platform with the Rust extension; the pure-Python
  fallback uses the platform's libm. `PCA` also differs: it uses the platform's
  linear algebra, so its last bits can differ. Each eigenvector's
  largest component is positive.
- `Convolution` flips the kernel (true convolution, as `scipy.ndimage.convolve`
  with `mode="mirror"`); kernels with a non-zero sum are normalised by it.
- `ConvexHull` draws the hull edges as digital lines, so it may include pixels
  that touch the exact hull from outside.
- `DistanceTransform`, `FeatureTransform` and other byte-valued distances
  saturate at 255, and `DistanceTransform` counts pixels outside the image as
  background; `EuclideanDistanceTransform` returns exact, uncapped doubles.
- A NaN weight of a `NonFlatSE` leaves that pixel out of the element, as in the
  corners of `NonFlatSE.cylinder` and `cone`. A cylinder is the circle of
  `FlatSE.circle` and its centre, not a filled disc; `FlatSE.disk` is filled.
- A pixel whose structuring element lies wholly outside the image keeps its
  value. That needs an element without its centre, or with its centre outside
  its own grid, which shifts the element.
- `BitMix` and `LexicoCIELAB` order vectors of three channels, `CustomLexico`
  and `SpectralAngular` those of as many channels as their `channelOrder` or
  `ref`; on any other number they raise.
- The binary geodesic operators, `BFillHole` and `BClearBorderObjects` read
  every argument as binary, so their results are binary too.
- The reconstructions first limit the marker to the mask, keep the pixel values
  as they are (no rounding to 256 levels) and raise on NaN. A step never takes a
  pixel back, so they end for an element without its centre too.
- `CompositeOrdering` is a majority vote and not transitive. Where that leads a
  vectorial reconstruction or `MLambdaLeveling` round a cycle, it raises.
- Regional maxima and minima are exact for every image type, and are marked with
  one grey level (1/255).
- The levelings keep the pixel values as they are; `lambda_` counts grey levels
  of 1/255.
- Attribute and area filters never remove the root of a component tree, which is
  the whole image.
- Attribute, area and multivariate-gradient filters return the input's image
  type. `Mean`, `Volume`, `Sdev`, `Entropy` and `InvariantMoment` raise on a colour
  image; use their `Multi` forms.
- `GrayFZ` and `ColorFZRGB` compare pixel values exactly. The quasi-flat zones
  take their ranges in grey levels.
- `CircularGranulometry` and its spatial forms use octagons, each open with
  respect to the smaller ones; `FlatSE.disk` elements are not.
- `ComputeSEs(image, size, weight=0.25)`: a step costs `1 + weight * |difference
  of grey levels|`, and an amoeba holds the pixels reached at a cost of at most
  `size`.
- `Canny` thresholds apply to the gradient magnitude itself (the Sobel magnitude
  over 4), not to a stretched one.
- `MeanShift(image, spatial, band, minimum=1)` takes `spatial` in pixels and
  `band` in CIE L*u*v* units. Regions below `minimum` pixels are merged away.
- `BIC` counts pixels on the edge of the image as border pixels, and gives both
  histograms as fractions of all the pixels.
- `ExtendedMorphologicalCovariance` takes the angle between two orientations as
  at most a right angle, and `FlatSE.pointCouples(r)` returns `4 * r` triplets,
  some alike from radius 6 on.
- `TreeOfShapes` frames the image with the median of its border.
- `ZernikeMoment` is taken about the middle of the image, between pixels where a
  side is even.
- `ImageCentroid` returns a `Point2D`, which usually falls between pixels.
- `ADilation` is the adjoint of `AErosion`: it takes a pixel to every pixel its
  element reaches, so `AOpening` and `AClosing` are an opening and a closing for
  any elements.
- Erosion ignores samples outside the image. The morphological covariances
  (`MorphologicalCovariance`, its FFT and spatial forms and `FloatingCovariance`)
  count them as background, so that a covariance ratio is at most 1.
- `Resample` keeps the values of a `DoubleImage`. Bicubic overshoot is clipped to
  [0, 1], or to the input's range where that reaches further.
- `ToPolar` takes the nearest pixel.
- Label images are single-channel `IntegerImage`s. `Watershed` and
  `MarkerBasedWatershed` label each channel of their input separately.
- Histograms, max-tree filters, `GPathOpening` and `Watershed` read pixels as
  bytes, so a `DoubleImage` outside [0, 1] raises. Rescale it first. Where an algorithm
  takes `levels`, another number divides [0, 1] that finely.
- The vectorial reconstructions and `MLambdaLeveling` raise on NaN. `PCA`,
  `OrientationMap` and `OrientationHistogram` raise on NaN and on infinities.
- An infinite pixel equals itself, so reconstructions on such images end.
- Features that normalise by the image's content, such as moments,
  granulometries, covariances and width factors, raise on an image with no
  foreground. A single entry can still be NaN, where one scale of a filtered
  image is empty or a statistic is undefined (the skewness of a constant image).
- Watershed, flat zones and component labelling are 8-connected by default;
  pass `connectivity=4` to join only pixels that share an edge.
- Helpers that no algorithm calls are deprecated: they work as before, warn with
  `DeprecationWarning` on each call, and name their replacement in their docstring.

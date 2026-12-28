# Changelog

## [0.5.0](https://github.com/muratcanozdemir/morpha/compare/v0.4.0...v0.5.0) (2026-12-28)


### Features

* add a Gaussian filter ([#49](https://github.com/muratcanozdemir/morpha/issues/49)) ([283133e](https://github.com/muratcanozdemir/morpha/commit/283133ee208a750952677902ffbadfbf029c9622))
* add a median filter ([#48](https://github.com/muratcanozdemir/morpha/issues/48)) ([99cefe0](https://github.com/muratcanozdemir/morpha/commit/99cefe0f502edf5078c6ba8106930df8690ae916))
* default the arguments that have a conventional choice ([#46](https://github.com/muratcanozdemir/morpha/issues/46)) ([8653055](https://github.com/muratcanozdemir/morpha/commit/8653055037b344a6d7b286ca1f0d34279b22d0e4))


### Bug Fixes

* bin a hue of exactly 330 degrees with red in RGB2NUHSY733 ([#54](https://github.com/muratcanozdemir/morpha/issues/54)) ([2ffb96b](https://github.com/muratcanozdemir/morpha/commit/2ffb96b9afee09f83a13724e2646ca9948d538f2))
* end iterative operators and correct edge-case results ([#53](https://github.com/muratcanozdemir/morpha/issues/53)) ([49c5f48](https://github.com/muratcanozdemir/morpha/commit/49c5f48723044b72c24b6cc0f05aa397d2a45f33))


### Performance Improvements

* build component trees in Rust ([#45](https://github.com/muratcanozdemir/morpha/issues/45)) ([fe98a7f](https://github.com/muratcanozdemir/morpha/commit/fe98a7f79a9b0fbedcc91db7a520fe2c9f5d63c5))
* compute Sobel and Prewitt magnitude and direction on whole arrays ([#47](https://github.com/muratcanozdemir/morpha/issues/47)) ([79bf6bd](https://github.com/muratcanozdemir/morpha/commit/79bf6bd7f6fe7006998a0ba9ab4fa6e9c60c6d1c))
* faster convolution and mean filter ([#43](https://github.com/muratcanozdemir/morpha/issues/43)) ([7c84079](https://github.com/muratcanozdemir/morpha/commit/7c84079539c02724745b7b37ddbb9134d76bd54b))
* rank filter in bands, using a fixed amount of memory ([#44](https://github.com/muratcanozdemir/morpha/issues/44)) ([3a31ad1](https://github.com/muratcanozdemir/morpha/commit/3a31ad1d463eb2bc54e52590db084f2bfa691d62))


### Documentation

* add a roadmap ([#40](https://github.com/muratcanozdemir/morpha/issues/40)) ([296d376](https://github.com/muratcanozdemir/morpha/commit/296d376081437b334bc9182bfbdf281382f88117))
* add security and contributing notes ([#50](https://github.com/muratcanozdemir/morpha/issues/50)) ([a7ca5d3](https://github.com/muratcanozdemir/morpha/commit/a7ca5d30badcb94b551a9c063be0ce2f57505c07))
* say that publishing to PyPI waits for approval ([#51](https://github.com/muratcanozdemir/morpha/issues/51)) ([c6018c2](https://github.com/muratcanozdemir/morpha/commit/c6018c231be54e552da725c5e3a1b527426d7d42))

## [0.4.0](https://github.com/muratcanozdemir/morpha/compare/v0.3.0...v0.4.0) (2026-12-24)


### ⚠ BREAKING CHANGES

* NonFlatSE.cylinder and cone hold NaN instead of -1 outside the element, and MeanFilter.invoke uses the next odd size for an even one.
* byte-based operators raise on NaN or out-of-range pixels, HysteresisThreshold and Canny no longer clamp their thresholds, and IDFT2D always returns a DoubleImage.
* BitMix and LexicoCIELAB raise on other than three channels, CustomLexico on a channel count unlike its order or an order that is not a permutation, and CompositeOrdering on other than three orderings. Some of these calls returned a result.
* OSR.invoke raises on maps of different sizes, and SuperposeBorders.invoke on colour values outside 0 to 255.
* macOS is no longer supported and releases carry no macOS wheel.
* invoke raises GlobalException on NaN arguments and on a negative standard deviation, tolerance, fraction or moment order, where these calls returned a result.
* PCA, OrientationMap and OrientationHistogram reject infinite pixels, and images with no channels are rejected.
* invoke raises GlobalException on an image with no pixels, and on lengths, steps or counts below their minimum, where some of these calls returned an empty or meaningless result.

### Features

* deprecate helpers that nothing in the library calls ([#39](https://github.com/muratcanozdemir/morpha/issues/39)) ([cfbfb3c](https://github.com/muratcanozdemir/morpha/commit/cfbfb3c8a95a61af4406b3be6ff413c9135d7e12))


### Bug Fixes

* end iterations on infinite pixels and reject meaningless inputs ([#28](https://github.com/muratcanozdemir/morpha/issues/28)) ([119aa87](https://github.com/muratcanozdemir/morpha/commit/119aa8777c6f08ec30e84e8399135ad4334c25c6))
* handle arrays, booleans and edge arguments that failed or gave meaningless results ([#33](https://github.com/muratcanozdemir/morpha/issues/33)) ([37d7832](https://github.com/muratcanozdemir/morpha/commit/37d7832bc0f17f4820a4d1b18b3d4342285d87d0))
* handle infinite pixels, missing channels and sizes too large to hold ([#30](https://github.com/muratcanozdemir/morpha/issues/30)) ([62e545d](https://github.com/muratcanozdemir/morpha/commit/62e545da3643c382fe3ba5fa4cb3a391cf84e935))
* handle off-grid element centres, wrong channel counts and kernel memory errors ([#34](https://github.com/muratcanozdemir/morpha/issues/34)) ([8a73d7a](https://github.com/muratcanozdemir/morpha/commit/8a73d7af4129ca16526994a4369682bede61f7b5))
* leave pixels outside cylinders and cones out, and round even mean filters up ([#36](https://github.com/muratcanozdemir/morpha/issues/36)) ([6d2dc76](https://github.com/muratcanozdemir/morpha/commit/6d2dc76c2e162c58cedc23310786e9fe802f7e54))
* reject NaN and negative arguments, and stop crashing on huge ones ([#31](https://github.com/muratcanozdemir/morpha/issues/31)) ([c288f1f](https://github.com/muratcanozdemir/morpha/commit/c288f1fb3def8c2d9994bb6b8c862635329efe6a))
* reject unreadable pixels and fractional counts, and stop clamping hysteresis thresholds ([#35](https://github.com/muratcanozdemir/morpha/issues/35)) ([1f4012e](https://github.com/muratcanozdemir/morpha/commit/1f4012e1dbf511e186560bd7cf0bf61b13b915a1))


### Documentation

* add demo pages for morphology, area filtering and watershed ([#37](https://github.com/muratcanozdemir/morpha/issues/37)) ([019a603](https://github.com/muratcanozdemir/morpha/commit/019a603b7c88677bb60465080294299b6f912676))


### Build System

* drop macOS support ([#32](https://github.com/muratcanozdemir/morpha/issues/32)) ([0e2acfa](https://github.com/muratcanozdemir/morpha/commit/0e2acfad08f310f0e99ac7a056166e9dbcf75c78))

## [0.3.0](https://github.com/muratcanozdemir/morpha/compare/v0.2.0...v0.3.0) (2026-12-23)


### ⚠ BREAKING CHANGES

* morpha.algorithms.experimental is removed. Import AreaLimits from morpha.algorithms.mm.gray.connected, and use morpha.algorithms.mm.gray.GMedianMinimum in place of Weird.
* `morpha.util` no longer has HugeHierarchicalQueue, SortedList, Complex2DArray or ComplexNumber. Use `heapq`, `bisect`, NumPy arrays and the built-in `complex` instead. HierarchicalQueue stays; MaxTree uses it.
* `connexity` and `CONNEXITY4`/`CONNEXITY8` are now `connectivity` and `CONNECTIVITY4`/`CONNECTIVITY8`, and the reconstruction argument `flag` is now `inverse`. MOpeningByReconstructionClassic, MClosingByReconstructionClassic, the gray package's MultiSdev (use the multi package's), MaxTree.printTree and the unused or duplicate Tools functions are removed. Area filters raise on doubles outside [0, 1] instead of clipping.
* MeanShift and ComputeSEs take new arguments, Canny thresholds and several outputs change, Speckle is renamed SaltAndPepper, and GrayFZ2, GrayConnectedComponents2, CircularWidthFactor2, CircularWidthFactor3, RegionalMomentsOfInertia2, HoughTransformLine2, SaliencyMapSlow and both MultiSdev2 attributes are removed.
* AngularQFZ2, AngularQFZ5, AngularQFZ6, ColorQFZSoille, GrayQFZSoille, NormalizedWidthFactor and RotationInvariantGabor are removed, and Otsu raises on colour images.
* ImageCentroid and Tools.centerOfGravity return a Point2D. The centroid-based shape features, ZernikeMoment and ZernikeMoments, and features built on circles give different numbers. ByteImage.getInt, setInt and IntegerImage.getByte, setByte use a different mapping. BFillHole returns the type of its input, and the gray reconstructions and levelings raise on NaN.

### Features

* type-check the package and move the experimental operators ([#26](https://github.com/muratcanozdemir/morpha/issues/26)) ([8f88b60](https://github.com/muratcanozdemir/morpha/commit/8f88b60b2cab2aa7383cd6d1fffec2fc3a3b63a2))


### Bug Fixes

* compare exact values, keep image types, and drop duplicate operators ([#24](https://github.com/muratcanozdemir/morpha/issues/24)) ([a3747e2](https://github.com/muratcanozdemir/morpha/commit/a3747e29437d53a0255e580143bf936a21630229))
* correct sampling, thresholds and gradients, and compare with Python libraries ([#22](https://github.com/muratcanozdemir/morpha/issues/22)) ([41483d5](https://github.com/muratcanozdemir/morpha/commit/41483d5148eeeff25cfead5e4c7acaf197337a1c))
* follow the cited papers, and compare with reference implementations ([#23](https://github.com/muratcanozdemir/morpha/issues/23)) ([66dcb84](https://github.com/muratcanozdemir/morpha/commit/66dcb8462fad3de70dc14c1393716b9f7e341920))
* keep pixel values in reconstructions, extrema and leveling ([#20](https://github.com/muratcanozdemir/morpha/issues/20)) ([ce4cba8](https://github.com/muratcanozdemir/morpha/commit/ce4cba88fde7408e3886629f7f17b9f73b98ffbe))
* remove utility classes that no algorithm uses ([#25](https://github.com/muratcanozdemir/morpha/issues/25)) ([161d8eb](https://github.com/muratcanozdemir/morpha/commit/161d8eba7269b64bf7967df4a1ef9bc733e8e862))


### Performance Improvements

* reconstruction and component labelling in Rust, Hough votes in blocks ([#27](https://github.com/muratcanozdemir/morpha/issues/27)) ([85cd554](https://github.com/muratcanozdemir/morpha/commit/85cd554ecc62b05f26a23f2825e823bb08622ce5))

## [0.2.0](https://github.com/muratcanozdemir/morpha/compare/v0.1.3...v0.2.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* many outputs differ. IntegerImage maps 0.0 and 1.0 to the smallest and largest int32, and CONNEXITY4 and CONNEXITY8 of the fast reconstructions are 4 and 8.
* these features used to return NaN for an image with no foreground.
* there is no prebuilt wheel for Intel macOS any more; installing there needs a Rust toolchain.
* invoke raises on invalid input instead of returning None. Many results differ from 0.1.x. MultiLobeMeanShapeFeatures and the MyList classes are removed, BPathOpening returns a BooleanImage, the multivariate max-tree rejects the subtractive rule, and several quasi-flat-zone variants are aliases of one implementation.

### Features

* add component trees and hierarchies of partitions ([#6](https://github.com/muratcanozdemir/morpha/issues/6)) ([40c7cf5](https://github.com/muratcanozdemir/morpha/commit/40c7cf599489ec6949fc752ba1582928a93fe09d))
* choose 4- or 8-connectivity for watershed, flat zones and labelling ([#14](https://github.com/muratcanozdemir/morpha/issues/14)) ([f7a2c31](https://github.com/muratcanozdemir/morpha/commit/f7a2c3101a1f9d8acb5c0adadca898afea939b5a))
* convert to and from NumPy arrays and read and write image files ([#5](https://github.com/muratcanozdemir/morpha/issues/5)) ([3b6544f](https://github.com/muratcanozdemir/morpha/commit/3b6544f4559ba7e9c4d7663b1a847501f9059d33))
* exact Euclidean distance transform ([#18](https://github.com/muratcanozdemir/morpha/issues/18)) ([8ba7501](https://github.com/muratcanozdemir/morpha/commit/8ba75016553289b839f152d1d6565a02f5afc97f))
* raise on images with no foreground instead of returning NaN features ([#16](https://github.com/muratcanozdemir/morpha/issues/16)) ([c6c8d8a](https://github.com/muratcanozdemir/morpha/commit/c6c8d8a0ed02316b2c8ab3d601fe9ad98f2595e7))
* signed Euclidean distance transform, consistent error messages ([#19](https://github.com/muratcanozdemir/morpha/issues/19)) ([a495161](https://github.com/muratcanozdemir/morpha/commit/a495161d0de57c6292c3e53c7ea0a98338e4643a))
* take levels in histograms, Otsu, equalization and area openings and closings ([#15](https://github.com/muratcanozdemir/morpha/issues/15)) ([1612796](https://github.com/muratcanozdemir/morpha/commit/16127963ab52729b556ea71bf5a2a018f677e81b))
* take NumPy arrays in every invoke, returning arrays ([#12](https://github.com/muratcanozdemir/morpha/issues/12)) ([0da6dc8](https://github.com/muratcanozdemir/morpha/commit/0da6dc89eb58f63b1c57f13ebe431ce074e70f40))


### Bug Fixes

* correct algorithms and test them against scikit-image, SciPy and Higra ([#3](https://github.com/muratcanozdemir/morpha/issues/3)) ([6ab881b](https://github.com/muratcanozdemir/morpha/commit/6ab881b3925d14c8c53dd618a5333a7baecadb7b))
* fix inconsistencies across algorithms and test them against their definitions ([#17](https://github.com/muratcanozdemir/morpha/issues/17)) ([41c55cd](https://github.com/muratcanozdemir/morpha/commit/41c55cd40499a164a07dbd9829cbdebc6d51b538))
* handle out-of-range pixels, labels, NaN and damaged files, and keep channel values exact ([#11](https://github.com/muratcanozdemir/morpha/issues/11)) ([f768fc9](https://github.com/muratcanozdemir/morpha/commit/f768fc945c5979120572d389ad30448c41b55a9a))
* raise GlobalException on inputs that algorithms cannot handle ([#9](https://github.com/muratcanozdemir/morpha/issues/9)) ([3519912](https://github.com/muratcanozdemir/morpha/commit/3519912db9fcb798a677bee6ec29fd87a80d5660))
* reject mismatched image sizes and out-of-range arguments ([#10](https://github.com/muratcanozdemir/morpha/issues/10)) ([0dccc17](https://github.com/muratcanozdemir/morpha/commit/0dccc177d794adfb02b05d56913e1f4ee6715b48))


### Performance Improvements

* Rust kernels for area openings, watershed and vector dilation and erosion ([#13](https://github.com/muratcanozdemir/morpha/issues/13)) ([ed00e24](https://github.com/muratcanozdemir/morpha/commit/ed00e24986c5d612d20a445004d9fc6afd2006c0))


### Documentation

* cite the papers behind the methods ([#7](https://github.com/muratcanozdemir/morpha/issues/7)) ([40a9985](https://github.com/muratcanozdemir/morpha/commit/40a998579967444999d346a60c701f5d6013dd88))
* fix a changelog link and fill gaps in the docs home page and README ([#8](https://github.com/muratcanozdemir/morpha/issues/8)) ([15fc828](https://github.com/muratcanozdemir/morpha/commit/15fc82884bc570ec1efd45557203bda975c96497))

## [0.1.3](https://github.com/muratcanozdemir/morpha/releases/tag/v0.1.3) (2026-12-20)


### Bug Fixes

* publish releases to PyPI ([#1](https://github.com/muratcanozdemir/morpha/issues/1)) ([aaa4e4f](https://github.com/muratcanozdemir/morpha/commit/aaa4e4f24afd47a000274995b9b9183954a2b2d6))

Versions 0.1.0 to 0.1.2 below were not published to PyPI.

## 0.1.2 (2026-11-24)

### Performance Improvements

* Rust kernels for path/area openings and ComputeSEs, built with maturin

## 0.1.1 (2026-11-23)

### Performance Improvements

* Faster FFT, BPathOpening and AngularQFZ2

## 0.1.0 (2026-11-23)

First release of `morpha`.

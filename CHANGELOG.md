# Changelog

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

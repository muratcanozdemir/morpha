# Roadmap

One item per pull request, top to bottom. An item is ticked by the change that
finishes it.

## Speed and memory

- [x] **Benchmarks.** A script that times common operators on a fixed image,
  beside SciPy, scikit-image and Higra where they have the same operator.
- [x] **Convolution and mean filter.** The cost of `MeanFilter` should not grow
  with the window area.
- [x] **Rank filter memory.** `GRankFilter` should not hold one copy of the
  image for every element of the structuring element.
- [x] **Canny.** Narrow the gap to scikit-image. Done by the faster convolution:
  1.8 times scikit-image on 512x512, from 11 times.
- [x] **Max-tree and tree of shapes.** Narrow the gap to scikit-image and Higra.
- [x] **Sobel and Prewitt.** No Python loop over pixels for the magnitude and
  direction.

## API

- [x] **Defaults.** Operators with an obvious choice, such as `Sobel`, should
  not require it.
- [ ] **Median filter.** A plain median filter under an obvious name, and a
  docstring that tells it apart from `GMedianImage`.
- [ ] **Gaussian blur.** A smoothing filter, if none exists under another name.

## Project

- [ ] **Security and contributing notes.** `SECURITY.md` and `CONTRIBUTING.md`,
  including how long an API change is announced before it is made.
- [ ] **Second confirmation before publishing.** The `pypi` environment asks for
  approval.

## Towards 1.0

Keep the public API steady for two minor releases. A change to it goes through a
deprecation first.

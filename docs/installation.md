# Installation

Morpha needs Python 3.12+ and NumPy 2.0+.

!!! warning "Not on PyPI"
    The `morpha` project on PyPI is an unrelated tool. Do not `pip install morpha`.

Install from GitHub. This compiles the extension, so it needs a
[Rust toolchain](https://rustup.rs/):

```sh
pip install "morpha @ git+https://github.com/muratcanozdemir/morpha"
```

## From a release

When a `v*` [release](https://github.com/muratcanozdemir/morpha/releases) exists, it carries an sdist and
wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64).
Installing a wheel needs no Rust:

```sh
pip install morpha-<version>-cp312-abi3-<platform>.whl
```

## Environment variables

| Variable | Effect |
|---|---|
| `MORPHA_PURE_PYTHON=1` | run without the Rust extension |
| `MORPHA_REQUIRE_NATIVE=1` | fail if the extension cannot be loaded |

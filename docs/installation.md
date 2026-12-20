# Installation

Morpha needs Python 3.12+ and NumPy 2.0+.

```sh
pip install morpha
```

Wheels cover Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64),
and need no Rust. Elsewhere, or to install the unreleased `main`, you need a
[Rust toolchain](https://rustup.rs/):

```sh
pip install "morpha @ git+https://github.com/muratcanozdemir/morpha"
```

Each [release](https://github.com/muratcanozdemir/morpha/releases) also carries the same sdist and wheels.

## Environment variables

| Variable | Effect |
|---|---|
| `MORPHA_PURE_PYTHON=1` | run without the Rust extension |
| `MORPHA_REQUIRE_NATIVE=1` | fail if the extension cannot be loaded |

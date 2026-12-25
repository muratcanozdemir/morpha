# Contributing

## Set up

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain. See the
[README](README.md#develop) for the commands.

## Before a pull request

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
MORPHA_PURE_PYTHON=1 uv run pytest
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

- Test an operator against its definition or a reference library.
- A Rust kernel returns exactly what the Python it replaces returns, with a
  case in `tests/test_native_parity.py`.
- Title the pull request as a
  [conventional commit](https://www.conventionalcommits.org/). It becomes the
  commit on `main`, and release-please writes the changelog from it.

## Changing the public API

A public name or behaviour is deprecated for at least one minor release before
it is removed or changed: it keeps working, warns with `DeprecationWarning` and
says what to use instead (`morpha/_deprecation.py`). A fix to a wrong result
does not wait, but is described in the changelog.

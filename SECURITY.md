# Security

## Reporting a vulnerability

Report it privately through
[GitHub security advisories](https://github.com/muratcanozdemir/morpha/security/advisories/new),
not in a public issue. Say which version you used and how to reproduce it.

## Supported versions

Fixes go into the next release. Older releases are not patched.

## Untrusted input

Reading image files is the usual way untrusted data reaches the library.
`morpha.algorithms.io` decodes PNG, JPEG, TIFF and similar files with Pillow,
so keep Pillow up to date. Operators allocate memory and take time in
proportion to the sizes they are given, so bound image and window sizes that
come from someone else.

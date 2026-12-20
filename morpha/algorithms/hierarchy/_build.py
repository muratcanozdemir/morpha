"""Shared construction: pixel graphs, merging by edge order, and tidying parent arrays."""

from __future__ import annotations

import numpy as np

from ...GlobalException import GlobalException
from ...Image import Image


def pixel_array(image: Image, mono: bool) -> np.ndarray:
    """``(height, width[, channels])`` pixel values."""
    if mono and image.getCDim() != 1:
        raise GlobalException("Only single-channel images are supported")
    values = image.to_numpy()
    if values.size == 0:
        raise GlobalException("Empty image")
    if values.dtype == np.float64 and not np.isfinite(values).all():
        raise GlobalException("Pixel values must be finite")
    return values


def edges(shape: tuple[int, int], connectivity: int) -> tuple[np.ndarray, np.ndarray]:
    if connectivity not in (4, 8):
        raise GlobalException("connectivity must be 4 or 8")
    index = np.arange(shape[0] * shape[1]).reshape(shape)
    pairs = [(index[:, :-1], index[:, 1:]), (index[:-1, :], index[1:, :])]
    if connectivity == 8:
        pairs += [(index[:-1, :-1], index[1:, 1:]), (index[:-1, 1:], index[1:, :-1])]
    p = np.concatenate([a.ravel() for a, _ in pairs])
    q = np.concatenate([b.ravel() for _, b in pairs])
    # Pixel order, which is how ties between equal weights are broken.
    order = np.lexsort((q, p))
    return p[order], q[order]


def differences(values: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Largest absolute channel difference along each edge."""
    flat = values.reshape(values.shape[0] * values.shape[1], -1).astype(np.float64)
    return np.abs(flat[p] - flat[q]).max(axis=1)


def find(root: list[int], n: int) -> int:
    while root[n] != n:
        root[n] = root[root[n]]
        n = root[n]
    return n


def binary_tree(
    leaves: int, p: np.ndarray, q: np.ndarray, weight: np.ndarray, descending: bool = False
):
    """Merges components in order of edge weight. Returns ``parent``, the edge
    index behind each internal node, and the two children of each."""
    order = np.argsort(-weight if descending else weight, kind="stable")
    parent = list(range(2 * leaves - 1))
    root = list(range(2 * leaves - 1))
    used: list[int] = []
    children: list[tuple[int, int]] = []
    node = leaves
    for e, a, b in zip(order.tolist(), p[order].tolist(), q[order].tolist()):
        a, b = find(root, a), find(root, b)
        if a == b:
            continue
        parent[a] = parent[b] = root[a] = root[b] = node
        used.append(e)
        children.append((a, b))
        node += 1
        if node == 2 * leaves - 1:
            break
    return parent, used, children


def merge_levels(leaves: int, parent: list[int], altitude: list[float]):
    """Merges every internal node into its parent where their altitudes are
    equal, and renumbers. Needs children numbered before parents."""
    size = len(parent)
    target = list(range(size))
    for n in range(size - 2, leaves - 1, -1):
        if altitude[n] == altitude[parent[n]]:
            target[n] = target[parent[n]]
    kept = [n for n in range(size) if target[n] == n]
    number = {n: i for i, n in enumerate(kept)}
    return [number[target[parent[n]]] for n in kept], [altitude[n] for n in kept]


def node_per_component(leaves: int, parent: list[int], altitude: list[float]):
    """Gives each pixel whose altitude differs from its parent's a node of its
    own, so that every component is an internal node."""
    alone = [i for i in range(leaves) if altitude[i] != altitude[parent[i]]]
    shift = len(alone)
    moved = [n if n < leaves else n + shift for n in parent]
    out = moved[:leaves] + [moved[i] for i in alone] + moved[leaves:]
    for new, i in enumerate(alone, leaves):
        out[i] = new
    return out, altitude[:leaves] + [altitude[i] for i in alone] + altitude[leaves:]

"""Shared construction: pixel graphs, merging by edge order, and tidying parent arrays."""

from __future__ import annotations

import numpy as np

from ... import _accel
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
    if _accel.native is not None:
        parent_b, used_b, children_b = _accel.native.binary_tree(
            leaves, p[order].astype("<i8").tobytes(), q[order].astype("<i8").tobytes()
        )
        pairs = np.frombuffer(children_b, "<u8").reshape(-1, 2)
        return (
            np.frombuffer(parent_b, "<u8").tolist(),
            order[np.frombuffer(used_b, "<u8").astype(np.int64)].tolist(),
            list(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist())),
        )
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


def merge_levels(leaves: int, parent, altitude):
    """Merges every internal node into its parent where their altitudes are
    equal, and renumbers. Needs children numbered before parents."""
    parent = np.asarray(parent, np.int64)
    altitude = np.asarray(altitude, np.float64)
    nodes = np.arange(parent.size)
    merged = altitude == altitude[parent]
    merged[:leaves] = False
    merged[-1:] = False
    # Follow each chain of merged nodes to its end, doubling the step each time.
    target = np.where(merged, parent, nodes)
    while True:
        further = target[target]
        if np.array_equal(further, target):
            break
        target = further
    kept = target == nodes
    number = np.cumsum(kept) - 1
    return number[target[parent[kept]]], altitude[kept]


def node_per_component(leaves: int, parent: np.ndarray, altitude: np.ndarray):
    """Gives each pixel whose altitude differs from its parent's a node of its
    own, so that every component is an internal node."""
    alone = np.flatnonzero(altitude[:leaves] != altitude[parent[:leaves]])
    moved = np.where(parent < leaves, parent, parent + alone.size)
    out = np.concatenate([moved[:leaves], moved[alone], moved[leaves:]])
    out[alone] = np.arange(leaves, leaves + alone.size)
    return out, np.concatenate([altitude[:leaves], altitude[alone], altitude[leaves:]])

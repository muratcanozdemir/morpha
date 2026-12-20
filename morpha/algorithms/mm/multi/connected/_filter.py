"""Attribute filtering of a multivariate max-tree."""

from __future__ import annotations

from .maxtree.MaxTreeNode import MaxTreeNode

DIRECT, MIN, MAX = 0, 2, 3


def filter_tree(root: MaxTreeNode, crit, image, rule: int) -> MaxTreeNode | None:
    """Apply ``crit`` to the connected component of every node, in place.

    A removed node takes the value of its nearest kept ancestor. Returns ``None`` when the
    root is removed.
    """
    preorder = [root]
    for node in preorder:
        preorder.extend(node.children)

    passes: dict[int, bool] = {}
    below: dict[int, bool] = {}
    component: dict[int, list] = {}
    for node in reversed(preorder):
        parts = [component.pop(id(child)) for child in node.children]
        pixels = max(parts, key=len, default=[])
        for part in parts:
            if part is not pixels:
                pixels.extend(part)
        pixels.extend(node.pixels)
        component[id(node)] = pixels
        passes[id(node)] = bool(crit.test(pixels, image))
        below[id(node)] = passes[id(node)] or any(below[id(c)] for c in node.children)

    removed: set[int] = set()
    for node in preorder:
        if rule == DIRECT:
            drop = not passes[id(node)]
        elif rule == MIN:
            drop = not passes[id(node)] or id(node.parent) in removed
        else:
            drop = not below[id(node)]
        if drop:
            removed.add(id(node))
            if node.parent is None:
                return None
            node.value = node.parent.value
    return root

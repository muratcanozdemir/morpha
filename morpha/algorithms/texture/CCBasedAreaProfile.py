"""Histogram of area ratios between max-tree nodes and their parents."""

from __future__ import annotations

import math

import numpy as np
from ..._typing import UNSET
from ..._validate import requireAtLeast
from ...Algorithm import Algorithm
from ...GlobalException import GlobalException
from ...Image import Image
from ..mm.gray.connected.maxtree.MaxTree import MaxTree
from ..mm.gray.connected.maxtree.Node import Node


class CCBasedAreaProfile(Algorithm):
    def __init__(self):
        super().__init__()
        self.input: Image = UNSET
        self.size: int = UNSET
        self.output: list[float] = UNSET
        self._numberOfNodes: int = 0
        self.inputFields = "input, size"
        self.outputFields = "output"

    def execute(self) -> None:
        if self.input.getCDim() != 1:
            raise GlobalException("Only grayscale images are supported")

        requireAtLeast("size", self.size, 1)
        self.output = [0.0] * self.size

        self._numberOfNodes = 0

        root = MaxTree.invoke(self.input)

        self._processNode(root)
        for i in range(len(self.output)):
            self.output[i] /= self._numberOfNodes

    def _processNode(self, node: Node) -> None:
        area = float(len(node.pixels))
        ratio = 1.0
        if node.parent is not None:
            ratio = area / len(node.parent.pixels)

        index = math.ceil(ratio * self.size)
        if index > self.size:
            index = self.size
        if index < 1:
            index = 1
        self.output[index - 1] += 1.0
        self._numberOfNodes += 1
        for n in node.children:
            self._processNode(n)

    @staticmethod
    def invoke(image: Image | np.ndarray, size: int) -> list[float]:
        return CCBasedAreaProfile().preprocess(image, size)

"""A mutable complex value."""

from __future__ import annotations

import math

from .._numerics import det_atan2, det_cos, det_exp, det_sin, fdiv


class ComplexNumber:
    __slots__ = ("real", "imag")

    def __init__(self, *args):
        """ComplexNumber() | (real, imag) | (ComplexNumber)."""
        if not args:
            self.real = 0.0
            self.imag = 0.0
        elif len(args) == 1:
            c = args[0]
            self.real = c.real
            self.imag = c.imag
        else:
            self.real = float(args[0])
            self.imag = float(args[1])

    # ------------------------------------------------------------------
    def magnitude(self) -> float:
        return math.sqrt(self.cNorm())

    def phaseAngle(self) -> float:
        if self.real == 0.0 and self.imag == 0.0:
            return 0.0
        return det_atan2(self.imag, self.real)

    def cNorm(self) -> float:
        return self.real * self.real + self.imag * self.imag

    # ------------------------------------------------------------------
    @staticmethod
    def cExp(z: "ComplexNumber") -> "ComplexNumber":
        x = ComplexNumber(det_exp(z.real), 0.0)
        y = ComplexNumber(det_cos(z.imag), det_sin(z.imag))
        return ComplexNumber.cMult(x, y)

    @staticmethod
    def cMult(z1: "ComplexNumber", z2: "ComplexNumber") -> "ComplexNumber":
        z3 = ComplexNumber()
        z3.real = z1.real * z2.real - z1.imag * z2.imag
        z3.imag = z1.real * z2.imag + z1.imag * z2.real
        return z3

    @staticmethod
    def cSum(z1: "ComplexNumber", z2: "ComplexNumber") -> "ComplexNumber":
        return ComplexNumber(z1.real + z2.real, z1.imag + z2.imag)

    @staticmethod
    def cDiff(z1: "ComplexNumber", z2: "ComplexNumber") -> "ComplexNumber":
        return ComplexNumber(z1.real - z2.real, z1.imag - z2.imag)

    @staticmethod
    def cDiv(z1: "ComplexNumber", z2: "ComplexNumber") -> "ComplexNumber":
        z3 = ComplexNumber()
        n = z2.cNorm()
        z3.real = fdiv(z1.real * z2.real + z1.imag * z2.imag, n)
        z3.imag = fdiv(z2.real * z1.imag - z1.real * z2.imag, n)
        return z3

    def __repr__(self) -> str:
        return f"ComplexNumber({self.real}, {self.imag})"

from __future__ import annotations


def times(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    m = len(A)
    n = len(A[0]) if m else 0
    p = len(B[0]) if B else 0

    C = [[0.0] * p for _ in range(m)]
    for i in range(m):
        Arowi = A[i]
        for j in range(p):
            s = 0.0
            for k in range(n):
                s += Arowi[k] * B[k][j]
            C[i][j] = s
    return C

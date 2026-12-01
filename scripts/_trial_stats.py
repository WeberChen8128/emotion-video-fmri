"""Small second-stage least-squares fits used by both trial-beta analyses."""
import numpy as np


def small_ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve the small normal equations without platform LAPACK DLLs."""
    p = x.shape[1]
    gram = [[float((x[:, i] * x[:, j]).sum()) for j in range(p)]
            for i in range(p)]
    rhs = [float((x[:, i] * y).sum()) for i in range(p)]
    pivots = []
    for i in range(p):
        k = max(range(i, p), key=lambda row: abs(gram[row][i]))
        if abs(gram[k][i]) < 1e-10:
            raise ValueError("Rank-deficient condition GLM")
        gram[i], gram[k] = gram[k], gram[i]
        rhs[i], rhs[k] = rhs[k], rhs[i]
        pivot = gram[i][i]
        pivots.append(abs(pivot))
        for j in range(i + 1, p):
            scale = gram[j][i] / pivot
            for c in range(i, p):
                gram[j][c] -= scale * gram[i][c]
            rhs[j] -= scale * rhs[i]
    result = [0.0] * p
    for i in range(p - 1, -1, -1):
        result[i] = (rhs[i] - sum(gram[i][j] * result[j] for j in range(i + 1, p))) / gram[i][i]
    return np.asarray(result), max(pivots) / min(pivots)

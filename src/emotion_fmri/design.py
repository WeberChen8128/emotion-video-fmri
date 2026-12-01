"""Variance inflation diagnostics for full GLM design matrices."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    # math.fsum avoids relying on a platform BLAS for deterministic QC diagnostics.
    return math.fsum(a * b for a, b in zip(left, right))


def _orthonormal_basis(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    basis: list[list[float]] = []
    largest_norm = max((math.sqrt(_dot(column, column)) for column in columns), default=0.0)
    tolerance = max(1.0, largest_norm) * max((len(column) for column in columns), default=1) * np.finfo(float).eps
    for source in columns:
        vector = [float(value) for value in source]
        # Two-pass Gram-Schmidt stabilizes rank detection for nearly collinear columns.
        for _ in range(2):
            for unit in basis:
                coefficient = _dot(vector, unit)
                vector = [value - coefficient * component for value, component in zip(vector, unit)]
        norm = math.sqrt(max(0.0, _dot(vector, vector)))
        if norm > tolerance:
            basis.append([value / norm for value in vector])
    return basis


def variance_inflation_factors(design: pd.DataFrame, predictors: Sequence[str]) -> pd.DataFrame:
    """Compute the true GLM VIF of each requested predictor against all other design columns.

    Regresses each target predictor onto every remaining column in ``design``—including
    other task/visual predictors, head-motion and outlier regressors, physiological
    CompCor terms, and low-frequency drift bases—so stimulus-correlated nuisance
    collinearity is fully captured.
    """

    requested = [column for column in predictors if column in design]
    if not requested:
        return pd.DataFrame(columns=["regressor", "vif"])
    all_columns = list(design.columns)
    matrix = design[all_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Cannot calculate VIF with NaN or Inf values in the design matrix.")

    centered_columns: list[list[float]] = []
    totals: list[float] = []
    for col_idx in range(matrix.shape[1]):
        values = [float(value) for value in matrix[:, col_idx]]
        mean = math.fsum(values) / len(values)
        centered = [value - mean for value in values]
        centered_columns.append(centered)
        totals.append(_dot(centered, centered))

    rows: list[dict[str, float | str]] = []
    for column in requested:
        index = all_columns.index(column)
        target_centered = centered_columns[index]
        total = totals[index]
        if total <= 0.0:
            vif = np.inf
        else:
            other_columns = [
                centered_columns[other_idx]
                for other_idx in range(matrix.shape[1])
                if other_idx != index and totals[other_idx] > 0.0
            ]
            if not other_columns:
                vif = 1.0
            else:
                basis = _orthonormal_basis(other_columns)
                explained = math.fsum(_dot(target_centered, unit) ** 2 for unit in basis)
                r_squared = max(0.0, min(1.0, explained / total))
                vif = np.inf if 1.0 - r_squared <= 1e-12 else 1.0 / (1.0 - r_squared)
        rows.append({"regressor": column, "vif": float(vif)})
    return pd.DataFrame(rows)

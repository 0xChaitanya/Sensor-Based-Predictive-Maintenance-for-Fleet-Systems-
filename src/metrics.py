"""Competition cost metric for fleet maintenance."""

from __future__ import annotations

import numpy as np


def vehicle_costs(flag, budget, c) -> np.ndarray:
    """Compute per-vehicle maintenance cost.

    For each vehicle:
    - If flagged: 10 + 0.20 * max(c - budget, 0) + 0.02 * max(budget - c, 0)
    - If not flagged: c

    Parameters
    ----------
    flag : array-like of bool or {0, 1}
        Whether each vehicle is flagged for preventive inspection.
    budget : array-like of float or scalar
        Allocated preventive inspection budget `b` for each vehicle.
    c : array-like of float
        Actual repair cost (NaN values are treated as 0.0).

    Returns
    -------
    np.ndarray
        Per-vehicle cost array of floats.
    """
    flag_arr = np.asarray(flag, dtype=bool)
    budget_arr = np.asarray(budget, dtype=float)
    cost_arr = np.nan_to_num(np.asarray(c, dtype=float), nan=0.0)

    flagged_cost = (
        10.0
        + 0.20 * np.maximum(cost_arr - budget_arr, 0.0)
        + 0.02 * np.maximum(budget_arr - cost_arr, 0.0)
    )
    return np.where(flag_arr, flagged_cost, cost_arr)


def total_cost(flag, budget, c) -> float:
    """Compute total competition cost across all vehicles."""
    return float(np.sum(vehicle_costs(flag, budget, c)))

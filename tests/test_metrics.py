"""Tests for src/metrics.py using the 4-vehicle problem statement example."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import total_cost, vehicle_costs


def test_four_vehicle_example() -> None:
    """Verify exact per-vehicle and total cost on the 4-vehicle example."""
    # A: fail, c=400, flag=1, b=300 -> 10 + 0.20*(400-300) = 30
    # B: healthy, c=0, flag=1, b=50 -> 10 + 0.02*(50-0) = 11
    # C: fail, c=1200, flag=0 -> 1200
    # D: healthy, c=0, flag=0 -> 0
    labels = ["A", "B", "C", "D"]
    flag = np.array([1, 1, 0, 0], dtype=int)
    budget = np.array([300.0, 50.0, 0.0, 0.0], dtype=float)
    actual_c = np.array([400.0, 0.0, 1200.0, 0.0], dtype=float)
    expected_per_vehicle = np.array([30.0, 11.0, 1200.0, 0.0], dtype=float)

    per_vehicle = vehicle_costs(flag, budget, actual_c)
    total = total_cost(flag, budget, actual_c)

    for name, got, exp in zip(labels, per_vehicle, expected_per_vehicle):
        print(f"Vehicle {name}: cost={got:.2f} (expected={exp:.2f})")
    print(f"Total cost: {total:.2f} (expected=1241.00)")

    assert np.allclose(per_vehicle, expected_per_vehicle, atol=1e-9), (
        f"Per-vehicle mismatch: got {per_vehicle}, expected {expected_per_vehicle}"
    )
    assert np.isclose(total, 1241.0, atol=1e-9), f"Expected 1241.0, got {total}"


def test_nan_repair_cost_treated_as_zero() -> None:
    """Verify NaN repair_cost (healthy vehicles in train.csv) maps to 0.0."""
    flag = np.array([1, 1, 0, 0], dtype=int)
    budget = np.array([300.0, 50.0, 0.0, 0.0], dtype=float)
    actual_c = np.array([400.0, np.nan, 1200.0, np.nan], dtype=float)

    total = total_cost(flag, budget, actual_c)
    assert np.isclose(total, 1241.0, atol=1e-9), f"Expected 1241.0 with NaNs, got {total}"


if __name__ == "__main__":
    test_four_vehicle_example()
    test_nan_repair_cost_treated_as_zero()
    print("All metrics tests passed.")

"""Feature selection utilities excluding train-test shifted sensors."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STABLE_FEATURES_PATH = REPO_ROOT / "data" / "features_stable.txt"

ALL_SENSORS: tuple[str, ...] = tuple(f"s{i:03d}" for i in range(170))
SHIFTED_SENSORS: frozenset[str] = frozenset(
    {"s047", "s054", *[f"s{i:03d}" for i in range(55, 64)], "s120", "s122"}
)


def get_stable_features() -> list[str]:
    """Return s000-s169 excluding the 13 train-vs-test shifted sensors."""
    assert len(ALL_SENSORS) == 170
    assert len(SHIFTED_SENSORS) == 13
    stable = [col for col in ALL_SENSORS if col not in SHIFTED_SENSORS]
    assert len(stable) == 157, f"Expected 157 stable features, got {len(stable)}"
    return stable


def save_stable_features(output_path: Path = STABLE_FEATURES_PATH) -> list[str]:
    """Save stable feature names (one per line) to `output_path` and return them."""
    stable = get_stable_features()
    assert len(stable) == 157
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(stable) + "\n", encoding="utf-8")
    return stable


if __name__ == "__main__":
    features = save_stable_features()
    assert len(features) == 157
    print(f"Saved {len(features)} stable features to {STABLE_FEATURES_PATH}")
    print(f"Excluded ({len(SHIFTED_SENSORS)}): {sorted(SHIFTED_SENSORS)}")

"""Statistics for the exact values in a selected decoded/sampled signal."""
import numpy as np


def calculate_statistics(values):
    """Return numeric statistics, excluding non-finite values from calculations."""
    values = np.asarray(values)
    try:
        numeric = values.astype(np.float64, copy=False)
    except (TypeError, ValueError):
        numeric = np.asarray([], dtype=np.float64)
    finite = numeric[np.isfinite(numeric)]
    if finite.size == 0:
        return {
            "Minimum": None,
            "Maximum": None,
            "Mean": None,
            "Median": None,
            "Standard deviation": None,
            "Data points": int(values.size),
            "Finite numeric points": 0,
        }
    return {
        "Minimum": float(np.min(finite)),
        "Maximum": float(np.max(finite)),
        "Mean": float(np.mean(finite)),
        "Median": float(np.median(finite)),
        "Standard deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "Data points": int(values.size),
        "Finite numeric points": int(finite.size),
    }

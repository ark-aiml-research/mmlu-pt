"""Macro accuracy as reported in the paper: unweighted mean over the macro-area groups of a level."""

import numpy as np

MISCELLANEOUS = "miscellaneous"
# High-school areas with fewer than 100 test questions are pooled into one group.
POOLED_AREAS = {
    "high_school": ("computing_engineering_architecture_and_design", "health_sciences"),
}


def macro_group(level: str, config: str) -> str:
    return MISCELLANEOUS if config in POOLED_AREAS.get(level, ()) else config


def macro_mean(values: np.ndarray, groups: np.ndarray) -> float:
    """Mean of the group means; values (one row per question) are aligned with their group labels."""
    return float(np.mean([values[groups == group].mean() for group in np.unique(groups)]))

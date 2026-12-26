import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu


def benjamini_hochberg(p_values):
    """
    Adjust p-values using the Benjamini-Hochberg procedure.
    """

    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be a one-dimensional array.")

    if not np.isfinite(p_values).all():
        raise ValueError("p_values must contain only finite values.")

    if ((p_values < 0) | (p_values > 1)).any():
        raise ValueError("p_values must be between 0 and 1.")

    n = len(p_values)

    if n == 0:
        return np.array([], dtype=float)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted = sorted_p * n / np.arange(1, n + 1)

    # Enforce monotonic adjusted p-values.
    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n, dtype=float)
    result[order] = adjusted

    return result


def interpret_cliffs_delta(delta):
    """
    Interpret Cliff's Delta magnitude.
    """

    absolute_delta = abs(delta)

    if absolute_delta < 0.147:
        return "Negligible"

    if absolute_delta < 0.33:
        return "Small"

    if absolute_delta < 0.474:
        return "Medium"

    return "Large"


def compare_independent_groups(
    first_group,
    second_group,
    features,
):
    """
    Compare two independent groups using:
    - Mann-Whitney U
    - Cliff's Delta
    - Benjamini-Hochberg correction

    Positive Cliff's Delta means the first group
    tends to have higher values.
    """

    results = []

    for feature in features:
        x = (
            first_group[feature]
            .dropna()
            .to_numpy(dtype=float)
        )

        y = (
            second_group[feature]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(x) == 0 or len(y) == 0:
            raise ValueError(
                f"Feature '{feature}' has an empty comparison group."
            )

        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(
                f"Feature '{feature}' contains infinite values."
            )

        test_result = mannwhitneyu(
            x,
            y,
            alternative="two-sided",
            method="asymptotic",
        )

        cliffs_delta = (
            2 * test_result.statistic / (len(x) * len(y))
        ) - 1

        results.append({
            "feature": feature,
            "correct_count": len(x),
            "missed_count": len(y),
            "correct_median": np.median(x),
            "missed_median": np.median(y),
            "median_difference": np.median(y) - np.median(x),
            "mann_whitney_u": test_result.statistic,
            "p_value": test_result.pvalue,
            "cliffs_delta": cliffs_delta,
            "effect_size": interpret_cliffs_delta(cliffs_delta),
        })

    results_df = pd.DataFrame(results)

    results_df["adjusted_p_value"] = benjamini_hochberg(
        results_df["p_value"].to_numpy()
    )

    results_df["significant_at_0.05"] = (
        results_df["adjusted_p_value"] < 0.05
    )

    return results_df.sort_values(
        "adjusted_p_value"
    ).reset_index(drop=True)

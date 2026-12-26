import pandas as pd


def calculate_feature_statistics(
    dataframe,
    feature,
    target_column="target_multiclass",
):
    """
    Calculate descriptive statistics for a feature
    grouped by target classes.
    """

    if feature not in dataframe.columns:
        raise ValueError(f"Feature not found: {feature}")

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column not found: {target_column}")

    grouped = dataframe.groupby(target_column)[feature]

    stats = grouped.agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max",
    )

    stats["q25"] = grouped.quantile(0.25)
    stats["q75"] = grouped.quantile(0.75)

    return stats
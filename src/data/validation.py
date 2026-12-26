import pandas as pd

from src.config.settings import (
    FEATURES,
    MULTICLASS_TARGET,
    BINARY_TARGET,
)


def validate_processed_dataset(dataframe):
    """
    Display data quality checks for the processed dataset.
    """

    print("\nMissing values:")
    print(dataframe.isnull().sum())

    print("\nInfinite values:")
    infinite_values = dataframe[FEATURES].isin(
        [float("inf"), float("-inf")]
    )

    print(infinite_values.sum())

    print("\nFour-class distribution:")
    print(dataframe[MULTICLASS_TARGET].value_counts())

    print("\nBinary distribution:")
    print(dataframe[BINARY_TARGET].value_counts())

    if dataframe[FEATURES].isnull().any().any():
        raise ValueError(
            "Missing values detected in model features."
        )

    if infinite_values.any().any():
        raise ValueError(
            "Infinite values detected in model features."
        )

    return True

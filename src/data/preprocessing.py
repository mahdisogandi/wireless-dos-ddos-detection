
import pandas as pd

from src.config.settings import (
    FEATURES,
    METADATA_COLUMNS,
    DOS_DDOS_CATEGORIES,
    MULTICLASS_TARGET,
    BINARY_TARGET,
)


def map_multiclass(category):
    """
    Map original attack categories into four classes.
    """

    if category == "Benign":
        return "Benign"

    if category == "DoS":
        return "DoS"

    if category == "DDoS":
        return "DDoS"

    return "Other Attack"


class DatasetPreprocessor:
    """
    Responsible for selecting features and creating targets.
    """

    def __init__(self, features=None):
        self.features = features or FEATURES

    def transform(self, dataframe):
        required_columns = (
            self.features + METADATA_COLUMNS
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        processed_df = dataframe[
            required_columns
        ].copy()

        # Four-class target
        processed_df[MULTICLASS_TARGET] = (
            processed_df["attack_category"]
            .apply(map_multiclass)
        )

        # Binary target:
        # 1 = DoS or DDoS
        # 0 = Benign or other attacks
        processed_df[BINARY_TARGET] = (
            processed_df["attack_category"]
            .isin(DOS_DDOS_CATEGORIES)
            .astype(int)
        )

        processed_df = processed_df.drop(
            columns=["attack_category"]
        )

        return processed_df

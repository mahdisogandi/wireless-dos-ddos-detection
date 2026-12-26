import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.config.settings import (
    FEATURES,
    RANDOM_STATE,
    N_SPLITS,
)


class DatasetSplitter:
    """
    Split a dataset using stratified group cross-validation.

    Records with the same timestamp are kept in the same split.
    """

    def __init__(
        self,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    ):
        self.n_splits = n_splits
        self.random_state = random_state

    def split(self, dataframe, target_column):
        """
        Return train and test DataFrames for the requested target.
        """

        required_columns = (
            FEATURES + ["timestamp", target_column]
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

        X = dataframe[FEATURES]
        y = dataframe[target_column]
        groups = dataframe["timestamp"]

        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        expected_classes = set(y.unique())

        for train_indices, test_indices in splitter.split(
            X,
            y,
            groups,
        ):
            train_df = dataframe.iloc[train_indices].copy()
            test_df = dataframe.iloc[test_indices].copy()

            train_classes = set(
                train_df[target_column].unique()
            )

            test_classes = set(
                test_df[target_column].unique()
            )

            # Both sets must contain all target classes.
            if (
                train_classes == expected_classes
                and test_classes == expected_classes
            ):
                self._validate_split(
                    train_df,
                    test_df,
                    target_column,
                )

                return train_df, test_df

        raise ValueError(
            f"Could not find a valid split for {target_column}"
        )

    @staticmethod
    def _validate_split(
        train_df,
        test_df,
        target_column,
    ):
        """
        Validate class coverage and timestamp separation.
        """

        if train_df.empty or test_df.empty:
            raise ValueError("Train or test dataset is empty.")

        train_timestamps = set(train_df["timestamp"])
        test_timestamps = set(test_df["timestamp"])

        overlap = train_timestamps.intersection(
            test_timestamps
        )

        if overlap:
            raise ValueError(
                f"Timestamp leakage detected: {len(overlap)} "
                "shared timestamps."
            )

        train_classes = set(train_df[target_column].unique())
        test_classes = set(test_df[target_column].unique())

        if train_classes != test_classes:
            raise ValueError(
                "Train and test do not contain the same classes."
            )

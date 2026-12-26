import pandas as pd

from src.config.settings import (
    PROCESSED_DATASET_PATH,
    PROCESSED_DATASET_DIR,
    MULTICLASS_TARGET,
    BINARY_TARGET,
)

from src.data.splitter import DatasetSplitter


def print_split_report(
    train_df,
    test_df,
    target_column,
):
    """
    Display split statistics.
    """

    print(f"\n{'=' * 50}")
    print(f"Target: {target_column}")
    print("=" * 50)

    print("\nTrain shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    print("\nTrain class distribution:")
    print(train_df[target_column].value_counts())

    print("\nTest class distribution:")
    print(test_df[target_column].value_counts())

    print("\nTrain class percentages:")
    print(
        (
            train_df[target_column]
            .value_counts(normalize=True) * 100
        ).round(2)
    )

    print("\nTest class percentages:")
    print(
        (
            test_df[target_column]
            .value_counts(normalize=True) * 100
        ).round(2)
    )

    train_timestamps = set(train_df["timestamp"])
    test_timestamps = set(test_df["timestamp"])

    overlap = train_timestamps.intersection(
        test_timestamps
    )

    print("\nUnique train timestamps:", len(train_timestamps))
    print("Unique test timestamps:", len(test_timestamps))
    print("Timestamp overlap:", len(overlap))


def save_split(
    train_df,
    test_df,
    target_column,
):
    """
    Save train and test datasets.
    """

    train_path = (
        PROCESSED_DATASET_DIR
        / f"{target_column}_train.csv"
    )

    test_path = (
        PROCESSED_DATASET_DIR
        / f"{target_column}_test.csv"
    )

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\nSaved:")
    print(train_path)
    print(test_path)


def main():
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: "
            f"{PROCESSED_DATASET_PATH}"
        )

    dataframe = pd.read_csv(
        PROCESSED_DATASET_PATH
    )

    print("Dataset shape:", dataframe.shape)

    splitter = DatasetSplitter()

    targets = [
        MULTICLASS_TARGET,
        BINARY_TARGET,
    ]

    for target_column in targets:
        train_df, test_df = splitter.split(
            dataframe,
            target_column,
        )

        print_split_report(
            train_df,
            test_df,
            target_column,
        )

        save_split(
            train_df,
            test_df,
            target_column,
        )

    print("\nDataset splitting completed successfully.")


if __name__ == "__main__":
    main()

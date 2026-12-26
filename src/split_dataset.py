
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


DATASET_PATH = Path("dataset/processed/ml_dataset.csv")
OUTPUT_DIR = Path("dataset/processed")

FEATURES = [
    "dlBytes", "dlMcs", "dlBler",
    "ulBytes", "ulMcs", "ulBler",
    "phr", "pcmax", "rsrq", "sinr",
    "rsrp", "rssi", "cqi",
    "pucchSnr", "puschSnr"
]

RANDOM_STATE = 42
N_SPLITS = 5


def create_split(df, target_column):
    X = df[FEATURES]
    y = df[target_column]
    groups = df["timestamp"]

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for train_idx, test_idx in splitter.split(X, y, groups):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        # Ensure all classes exist in both sets.
        if set(train_df[target_column]) == set(y) and set(test_df[target_column]) == set(y):
            break
    else:
        raise ValueError(
            f"Could not find a split containing all classes for {target_column}"
        )

    # Verify that no timestamp is shared between train and test.
    train_timestamps = set(train_df["timestamp"])
    test_timestamps = set(test_df["timestamp"])

    overlap = train_timestamps.intersection(test_timestamps)

    if overlap:
        raise ValueError("Timestamp leakage detected!")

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
        (train_df[target_column].value_counts(normalize=True) * 100).round(2)
    )

    print("\nTest class percentages:")
    print(
        (test_df[target_column].value_counts(normalize=True) * 100).round(2)
    )

    print("\nUnique train timestamps:", len(train_timestamps))
    print("Unique test timestamps:", len(test_timestamps))
    print("Timestamp overlap:", len(overlap))

    # Save the split datasets.
    train_path = OUTPUT_DIR / f"{target_column}_train.csv"
    test_path = OUTPUT_DIR / f"{target_column}_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\nSaved:")
    print(train_path)
    print(test_path)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("Dataset shape:", df.shape)
    print("Features used:", len(FEATURES))

    create_split(df, "target_multiclass")
    create_split(df, "target_binary")

    print("\nDataset splitting completed successfully.")


if __name__ == "__main__":
    main()

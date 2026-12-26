import pandas as pd

def calculate_timestamp_groups(dataframe):
    required_columns = [
        "timestamp",
        "ue_id",
        "attack_category",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    groups = dataframe.groupby("timestamp").agg(
        records=("timestamp", "size"),
        unique_ues=("ue_id", "nunique"),
        unique_categories=("attack_category", "nunique"),
        categories=(
            "attack_category",
            lambda values: ", ".join(
                sorted(values.dropna().unique())
            ),
        ),
    )

    return groups


def calculate_timestamp_intervals(groups):
    timestamps = pd.Series(
        groups.index.sort_values()
    )

    intervals = timestamps.diff().dropna() / 1000

    return intervals


def calculate_records_distribution(groups):
    return groups["records"].value_counts().sort_index()


def find_mixed_category_timestamps(groups):
    return groups[groups["unique_categories"] > 1]
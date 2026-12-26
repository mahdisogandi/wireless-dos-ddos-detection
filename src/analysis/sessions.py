import pandas as pd


def prepare_session_data(dataframe):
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

    dataframe = dataframe[required_columns].copy()

    dataframe = dataframe.sort_values("timestamp").reset_index(drop=True)

    dataframe["datetime"] = pd.to_datetime(
        dataframe["timestamp"],
        unit="ms",
    )

    return dataframe

def calculate_ue_attack_distribution(dataframe):
    required_columns = ["ue_id", "attack_category"]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    return (
        dataframe.groupby("ue_id")["attack_category"]
        .value_counts()
        .unstack(fill_value=0)
    )


def calculate_category_transitions(dataframe):
    dataframe = dataframe.copy()

    dataframe["previous_category"] = (
        dataframe["attack_category"].shift(1)
    )

    changes = dataframe[
        dataframe["attack_category"] != dataframe["previous_category"]
    ].copy()

    return changes


def calculate_time_gaps(dataframe):
    unique_times = (
        dataframe[["timestamp", "datetime"]]
        .drop_duplicates()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    unique_times["gap_seconds"] = (
        unique_times["timestamp"].diff() / 1000
    )

    return unique_times


def calculate_category_time_spans(dataframe):
    summary = dataframe.groupby("attack_category").agg(
        records=("timestamp", "size"),
        first_seen=("datetime", "min"),
        last_seen=("datetime", "max"),
        unique_times=("timestamp", "nunique"),
    )

    summary["duration_minutes"] = (
        summary["last_seen"] - summary["first_seen"]
    ).dt.total_seconds() / 60

    return summary


def calculate_daily_distribution(dataframe):
    dataframe = dataframe.copy()

    dataframe["date"] = dataframe["datetime"].dt.date

    return pd.crosstab(
        dataframe["date"],
        dataframe["attack_category"],
    )
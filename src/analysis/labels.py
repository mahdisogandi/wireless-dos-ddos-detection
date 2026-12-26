import pandas as pd


def calculate_label_statistics(dataframe, columns):
    results = {}

    for column in columns:
        if column not in dataframe.columns:
            raise ValueError(f"Column not found: {column}")

        results[column] = (
            dataframe[column]
            .value_counts(dropna=False)
            .rename_axis("value")
            .reset_index(name="count")
        )

    return results


def calculate_attack_combinations(dataframe):
    required_columns = [
        "attack_category",
        "attack_subcategory",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    return (
        dataframe
        .groupby(required_columns, dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
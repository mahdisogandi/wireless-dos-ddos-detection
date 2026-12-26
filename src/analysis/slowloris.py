import pandas as pd


SLOWLORIS_FEATURES = [
    "dlBytes",
    "ulBytes",
    "sinr",
    "rsrp",
    "dlMcs",
    "ulMcs",
]

SLOWLORIS_GROUP_NAMES = [
    "Slowloris - Correct",
    "Slowloris - Predicted DDoS",
    "DDoS - Correct",
]


def build_comparison_groups(predictions):
    """
    Build the three groups used in the Slowloris comparison.
    Expects predictions to already contain original attack metadata
    and the selected feature columns.
    """

    required_columns = [
        "actual",
        "predicted",
        "attack_category",
        "attack_subcategory",
        *SLOWLORIS_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns for Slowloris analysis: {missing_columns}"
        )

    slowloris_correct = predictions[
        (predictions["attack_subcategory"] == "DoS_Slowloris")
        & (predictions["actual"] == "DoS")
        & (predictions["predicted"] == "DoS")
    ].copy()

    slowloris_correct["comparison_group"] = (
        SLOWLORIS_GROUP_NAMES[0]
    )

    slowloris_missed = predictions[
        (predictions["attack_subcategory"] == "DoS_Slowloris")
        & (predictions["actual"] == "DoS")
        & (predictions["predicted"] == "DDoS")
    ].copy()

    slowloris_missed["comparison_group"] = (
        SLOWLORIS_GROUP_NAMES[1]
    )

    ddos_correct = predictions[
        (predictions["attack_category"] == "DDoS")
        & (predictions["actual"] == "DDoS")
        & (predictions["predicted"] == "DDoS")
    ].copy()

    ddos_correct["comparison_group"] = (
        SLOWLORIS_GROUP_NAMES[2]
    )

    groups = pd.concat(
        [
            slowloris_correct,
            slowloris_missed,
            ddos_correct,
        ],
        ignore_index=True,
    )

    group_counts = groups["comparison_group"].value_counts()

    print("\nComparison group sizes:")

    for group_name in SLOWLORIS_GROUP_NAMES:
        print(
            f"{group_name}: "
            f"{group_counts.get(group_name, 0)}"
        )

    empty_groups = [
        name
        for name in SLOWLORIS_GROUP_NAMES
        if group_counts.get(name, 0) == 0
    ]

    if empty_groups:
        raise ValueError(
            f"Empty comparison groups: {empty_groups}"
        )

    return groups


def calculate_group_statistics(groups):
    """
    Calculate descriptive statistics for each feature
    within each comparison group.
    """

    rows = []

    for group_name in SLOWLORIS_GROUP_NAMES:
        group_df = groups[
            groups["comparison_group"] == group_name
        ]

        for feature in SLOWLORIS_FEATURES:
            values = group_df[feature]

            rows.append({
                "comparison_group": group_name,
                "feature": feature,
                "count": values.count(),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
                "min": values.min(),
                "max": values.max(),
            })

    return pd.DataFrame(rows)

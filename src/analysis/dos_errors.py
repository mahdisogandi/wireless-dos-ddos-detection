import pandas as pd

from src.config.settings import FEATURES


def analyze_overall_dos_errors(predictions):
    dos_predictions = predictions[
        predictions["actual"] == "DoS"
    ].copy()

    dos_correct = dos_predictions[
        dos_predictions["predicted"] == "DoS"
    ]

    dos_errors = dos_predictions[
        dos_predictions["predicted"] != "DoS"
    ]

    recall = (
        len(dos_correct) / len(dos_predictions)
        if len(dos_predictions)
        else 0
    )

    return dos_predictions, dos_correct, dos_errors, recall


def analyze_dos_subcategories(dos_predictions):
    results = []

    for subcategory, group in dos_predictions.groupby(
        "attack_subcategory"
    ):
        total = len(group)
        correct = (group["predicted"] == "DoS").sum()

        results.append({
            "attack_subcategory": subcategory,
            "total_samples": total,
            "correctly_detected": correct,
            "missed_samples": total - correct,
            "recall": correct / total if total else 0,
        })

    return (
        pd.DataFrame(results)
        .sort_values("recall", ascending=True)
        .reset_index(drop=True)
    )


def analyze_error_breakdown(dos_errors):
    return (
        dos_errors
        .groupby(["attack_subcategory", "predicted"])
        .size()
        .reset_index(name="error_count")
        .sort_values("error_count", ascending=False)
        .reset_index(drop=True)
    )


def compare_dos_features(dos_correct, dos_errors, processed_df):
    correct_indices = dos_correct["row_index"].to_numpy()
    missed_indices = dos_errors["row_index"].to_numpy()

    correct_features = processed_df.iloc[correct_indices][FEATURES]
    missed_features = processed_df.iloc[missed_indices][FEATURES]

    return pd.DataFrame({
        "feature": FEATURES,
        "correct_dos_median": correct_features.median().values,
        "missed_dos_median": missed_features.median().values,
        "correct_dos_mean": correct_features.mean().values,
        "missed_dos_mean": missed_features.mean().values,
    })


def save_misclassified_samples(dos_errors, processed_df):
    error_features = (
        processed_df[FEATURES]
        .reset_index()
        .rename(columns={"index": "row_index"})
    )

    return dos_errors.merge(
        error_features,
        on="row_index",
        how="left",
        validate="one_to_one",
    )
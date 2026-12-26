import pandas as pd

from src.config.settings import (
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
)

from src.data.alignment import (
    load_raw_dataset,
    validate_alignment,
    attach_attack_metadata,
)

from src.analysis.dos_errors import (
    analyze_overall_dos_errors,
    analyze_dos_subcategories,
    analyze_error_breakdown,
    compare_dos_features,
    save_misclassified_samples,
)


PREDICTIONS_PATH = RESULT_DIR / "cv_detailed_predictions.csv"


def load_analysis_data():
    raw_df = load_raw_dataset()

    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(PROCESSED_DATASET_PATH)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    processed_df = pd.read_csv(PROCESSED_DATASET_PATH)

    predictions_df = pd.read_csv(
        PREDICTIONS_PATH,
        low_memory=False,
    )

    validate_alignment(raw_df, processed_df)

    predictions = predictions_df[
        (predictions_df["task"] == "multiclass")
        & (predictions_df["feature_set"] == "all_15_features")
    ].copy()

    predictions["row_index"] = predictions["row_index"].astype(int)

    if len(predictions) != len(processed_df):
        raise ValueError("Prediction count does not match dataset size.")

    predictions = attach_attack_metadata(predictions, raw_df)

    return processed_df, predictions


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    processed_df, predictions = load_analysis_data()

    dos_predictions, dos_correct, dos_errors, recall = (
        analyze_overall_dos_errors(predictions)
    )

    print("\n" + "=" * 65)
    print("DOS CLASSIFICATION ANALYSIS")
    print("=" * 65)
    print("Total DoS samples:", len(dos_predictions))
    print("Correctly classified:", len(dos_correct))
    print("Misclassified:", len(dos_errors))
    print(f"DoS Recall: {recall:.4%}")
    print("\nDoS misclassification destinations:")
    print(dos_errors["predicted"].value_counts())

    print("\n" + "=" * 65)
    print("DOS SUBCATEGORY PERFORMANCE")
    print("=" * 65)

    subcategory_results = analyze_dos_subcategories(dos_predictions)
    print(subcategory_results.to_string(index=False))

    subcategory_results.to_csv(
        RESULT_DIR / "dos_subcategory_performance.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("DOS ERRORS BY SUBCATEGORY AND PREDICTION")
    print("=" * 65)

    error_breakdown = analyze_error_breakdown(dos_errors)
    print(error_breakdown.to_string(index=False))

    error_breakdown.to_csv(
        RESULT_DIR / "dos_error_breakdown.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FEATURE COMPARISON: CORRECT VS MISSED DOS")
    print("=" * 65)

    feature_comparison = compare_dos_features(
        dos_correct,
        dos_errors,
        processed_df,
    )

    print(feature_comparison.to_string(index=False))

    feature_comparison.to_csv(
        RESULT_DIR / "dos_feature_comparison.csv",
        index=False,
    )

    error_samples = save_misclassified_samples(
        dos_errors,
        processed_df,
    )

    error_samples.to_csv(
        RESULT_DIR / "dos_misclassified_samples.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("DOS ERROR ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
import pandas as pd

from src.config.settings import (
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
    FIGURE_DIR,
)

from src.data.alignment import (
    load_raw_dataset,
    validate_alignment,
    attach_attack_metadata,
)

from src.analysis.slowloris import (
    SLOWLORIS_FEATURES,
    build_comparison_groups,
    calculate_group_statistics,
)

from src.visualization.feature_distributions import (
    save_group_boxplots,
)


PREDICTIONS_PATH = RESULT_DIR / "cv_detailed_predictions.csv"


def load_analysis_data():
    """
    Load raw data, processed data and predictions.
    Validate row alignment before attaching metadata.
    """

    raw_df = load_raw_dataset()

    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(PROCESSED_DATASET_PATH)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    processed_df = pd.read_csv(
        PROCESSED_DATASET_PATH
    )

    predictions_df = pd.read_csv(
        PREDICTIONS_PATH,
        low_memory=False,
    )

    print("Processed dataset shape:", processed_df.shape)
    print("Predictions shape:", predictions_df.shape)

    validate_alignment(
        raw_df,
        processed_df,
    )

    predictions = predictions_df[
        (predictions_df["task"] == "multiclass")
        & (
            predictions_df["feature_set"]
            == "all_15_features"
        )
    ].copy()

    predictions["row_index"] = (
        predictions["row_index"].astype(int)
    )

    predictions = attach_attack_metadata(
        predictions,
        raw_df,
    )

    row_indices = predictions["row_index"].to_numpy()

    feature_data = processed_df.iloc[
        row_indices
    ][SLOWLORIS_FEATURES].reset_index(drop=True)

    predictions = predictions.reset_index(drop=True)

    for feature in SLOWLORIS_FEATURES:
        predictions[feature] = feature_data[feature].to_numpy()

    return predictions


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading analysis data...")

    predictions = load_analysis_data()

    print("\nBuilding comparison groups...")

    groups = build_comparison_groups(
        predictions
    )

    samples_path = (
        RESULT_DIR / "slowloris_comparison_samples.csv"
    )

    groups.to_csv(
        samples_path,
        index=False,
    )

    print("\nComparison samples saved:", samples_path)

    statistics_df = calculate_group_statistics(
        groups
    )

    statistics_path = (
        RESULT_DIR / "slowloris_comparison_statistics.csv"
    )

    statistics_df.to_csv(
        statistics_path,
        index=False,
    )

    print("\nStatistics saved:", statistics_path)

    print("\n" + "=" * 65)
    print("SLOWLORIS FEATURE COMPARISON")
    print("=" * 65)

    for feature in SLOWLORIS_FEATURES:
        print("\nFeature:", feature)

        feature_stats = statistics_df[
            statistics_df["feature"] == feature
        ]

        print(
            feature_stats[
                [
                    "comparison_group",
                    "count",
                    "mean",
                    "median",
                    "q25",
                    "q75",
                ]
            ].to_string(index=False)
        )

    save_group_boxplots(
        groups=groups,
        output_dir=FIGURE_DIR,
    )

    print("\n" + "=" * 65)
    print("SLOWLORIS SIMILARITY ANALYSIS COMPLETED")
    print("=" * 65)

    print("Samples:", samples_path)
    print("Statistics:", statistics_path)
    print("Figures:", FIGURE_DIR)


if __name__ == "__main__":
    main()

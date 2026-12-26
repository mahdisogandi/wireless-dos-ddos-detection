import pandas as pd

from src.config.settings import (
    FEATURES,
    MULTICLASS_TARGET,
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
)

from src.data.alignment import (
    load_raw_dataset,
    validate_alignment,
    attach_attack_metadata,
)

from src.evaluation.cross_validation import CrossValidator

from src.analysis.ablation import (
    evaluate_slowloris_by_fold,
)


FEATURE_ABLATION_EXPERIMENTS = {
    "baseline_15_features": FEATURES,

    "without_dlMcs": [
        feature
        for feature in FEATURES
        if feature != "dlMcs"
    ],

    "without_dlMcs_sinr": [
        feature
        for feature in FEATURES
        if feature not in ["dlMcs", "sinr"]
    ],
}


def load_analysis_data():
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(PROCESSED_DATASET_PATH)

    print("Loading processed dataset...")

    dataframe = pd.read_csv(PROCESSED_DATASET_PATH)

    print("Dataset shape:", dataframe.shape)
    print("Unique timestamps:", dataframe["timestamp"].nunique())

    raw_df = load_raw_dataset()

    validate_alignment(raw_df, dataframe)

    return dataframe, raw_df


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe, raw_df = load_analysis_data()

    validator = CrossValidator()

    all_results = []

    for experiment_name, features in FEATURE_ABLATION_EXPERIMENTS.items():
        print("\n" + "=" * 70)
        print("EXPERIMENT:", experiment_name)
        print("Number of features:", len(features))
        print("=" * 70)

        _, predictions = validator.validate_with_predictions(
            dataframe=dataframe,
            target_column=MULTICLASS_TARGET,
            features=features,
            task_name="multiclass",
            feature_name=experiment_name,
        )

        predictions = attach_attack_metadata(
            predictions,
            raw_df,
        )

        fold_results = evaluate_slowloris_by_fold(
            predictions=predictions,
            experiment_name=experiment_name,
            feature_count=len(features),
        )

        all_results.append(fold_results)

        print(
            fold_results[
                [
                    "fold",
                    "accuracy",
                    "macro_f1",
                    "dos_recall",
                    "slowloris_recall",
                    "slowloris_to_ddos",
                ]
            ].to_string(index=False)
        )

    results_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    metric_columns = [
        "accuracy",
        "macro_f1",
        "dos_recall",
        "slowloris_recall",
        "slowloris_to_ddos",
    ]

    summary_df = (
        results_df
        .groupby("experiment")[metric_columns]
        .agg(["mean", "std"])
        .round(6)
    )

    recall_pivot = results_df.pivot(
        index="fold",
        columns="experiment",
        values="slowloris_recall",
    )

    delta_df = pd.DataFrame({
        "fold": recall_pivot.index,
        "baseline_recall": recall_pivot["baseline_15_features"].to_numpy(),
        "without_dlMcs_recall": recall_pivot["without_dlMcs"].to_numpy(),
        "without_dlMcs_sinr_recall": recall_pivot["without_dlMcs_sinr"].to_numpy(),
    })

    delta_df["delta_without_dlMcs"] = (
        delta_df["without_dlMcs_recall"]
        - delta_df["baseline_recall"]
    )

    delta_df["delta_without_dlMcs_sinr"] = (
        delta_df["without_dlMcs_sinr_recall"]
        - delta_df["baseline_recall"]
    )

    delta_df["without_dlMcs_improved"] = (
        delta_df["delta_without_dlMcs"] > 0
    )

    delta_df["without_dlMcs_sinr_improved"] = (
        delta_df["delta_without_dlMcs_sinr"] > 0
    )

    fold_results_path = RESULT_DIR / "slowloris_fold_results.csv"
    summary_path = RESULT_DIR / "slowloris_fold_summary.csv"
    delta_path = RESULT_DIR / "slowloris_fold_differences.csv"

    results_df.to_csv(fold_results_path, index=False)
    summary_df.to_csv(summary_path)
    delta_df.to_csv(delta_path, index=False)

    print("\n" + "=" * 70)
    print("FOLD-BY-FOLD COMPARISON")
    print("=" * 70)

    print(delta_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print("\nSUMMARY")

    print(summary_df.to_string())

    print("\nRemoving dlMcs improved Recall in "
          f"{int(delta_df['without_dlMcs_improved'].sum())}/5 folds.")

    print("Removing dlMcs and sinr improved Recall in "
          f"{int(delta_df['without_dlMcs_sinr_improved'].sum())}/5 folds.")

    print("\nSaved files:")
    print(fold_results_path)
    print(summary_path)
    print(delta_path)


if __name__ == "__main__":
    main()
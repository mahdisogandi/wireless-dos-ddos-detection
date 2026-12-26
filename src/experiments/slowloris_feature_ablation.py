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
    evaluate_slowloris_predictions,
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
    """
    Load the processed dataset and original attack metadata.
    Validate their row alignment before running experiments.
    """

    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(PROCESSED_DATASET_PATH)

    print("Loading processed dataset...")

    dataframe = pd.read_csv(
        PROCESSED_DATASET_PATH
    )

    print("Dataset shape:", dataframe.shape)
    print("Unique timestamps:", dataframe["timestamp"].nunique())

    raw_df = load_raw_dataset()

    validate_alignment(
        raw_df,
        dataframe,
    )

    return dataframe, raw_df


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe, raw_df = load_analysis_data()

    validator = CrossValidator()

    all_results = []
    all_predictions = []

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

        # Attach original attack category and subcategory.
        predictions = attach_attack_metadata(
            predictions,
            raw_df,
        )

        result = evaluate_slowloris_predictions(
            predictions=predictions,
            experiment_name=experiment_name,
            feature_count=len(features),
        )

        all_results.append(result)

        predictions["experiment"] = experiment_name

        # Keep the useful prediction fields in the output.
        prediction_columns = [
            "row_index",
            "fold",
            "actual",
            "predicted",
            "experiment",
            "attack_subcategory",
        ]

        all_predictions.append(
            predictions[prediction_columns].copy()
        )

        print("\nResults:")

        for key, value in result.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    results_df = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    results_path = (
        RESULT_DIR / "slowloris_feature_ablation_results.csv"
    )

    predictions_path = (
        RESULT_DIR / "slowloris_feature_ablation_predictions.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("FEATURE ABLATION EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nFinal comparison:")
    print(results_df.to_string(index=False))

    print("\nResults saved:", results_path)
    print("Predictions saved:", predictions_path)


if __name__ == "__main__":
    main()

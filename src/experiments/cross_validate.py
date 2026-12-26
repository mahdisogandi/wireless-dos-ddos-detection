import pandas as pd

from src.config.settings import (
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
    TASKS,
    FEATURE_SETS,
)

from src.evaluation.cross_validation import CrossValidator


def main():
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(
            PROCESSED_DATASET_PATH
        )

    dataframe = pd.read_csv(
        PROCESSED_DATASET_PATH
    )

    print("Dataset shape:", dataframe.shape)

    print(
        "Unique timestamp groups:",
        dataframe["timestamp"].nunique(),
    )

    validator = CrossValidator()

    all_results = []

    for task_name, target_column in TASKS.items():

        for feature_name, features in FEATURE_SETS.items():

            print("\n" + "=" * 65)
            print("Task:", task_name)
            print("Feature set:", feature_name)
            print("=" * 65)

            results = validator.validate(
                dataframe=dataframe,
                target_column=target_column,
                features=features,
                task_name=task_name,
                feature_name=feature_name,
            )

            all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        RESULT_DIR / "cross_validation_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    summary = (
        results_df
        .groupby(["task", "feature_set"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_path = (
        RESULT_DIR / "cross_validation_summary.csv"
    )

    summary.to_csv(summary_path)

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 65)

    print(summary.to_string())

    print("\nDetailed results saved:", results_path)
    print("Summary saved:", summary_path)


if __name__ == "__main__":
    main()

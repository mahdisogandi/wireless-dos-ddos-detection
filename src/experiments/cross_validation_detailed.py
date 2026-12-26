import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from src.config.settings import (
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
    EXPERIMENTS,
    FEATURE_SETS,
)

from src.evaluation.cross_validation import CrossValidator


def build_classification_report(
    predictions,
    labels,
    target_names,
    task_name,
    feature_name,
):
    y_true = predictions["actual"]
    y_pred = predictions["predicted"]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    print("\nAggregated classification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    report_rows = []

    for class_name in target_names:
        metrics = report[class_name]

        report_rows.append({
            "task": task_name,
            "feature_set": feature_name,
            "class": class_name,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1-score"],
            "support": metrics["support"],
        })

    for average_name in ["macro avg", "weighted avg"]:
        metrics = report[average_name]

        report_rows.append({
            "task": task_name,
            "feature_set": feature_name,
            "class": average_name,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1-score"],
            "support": metrics["support"],
        })

    report_rows.append({
        "task": task_name,
        "feature_set": feature_name,
        "class": "accuracy",
        "precision": None,
        "recall": None,
        "f1_score": report["accuracy"],
        "support": len(predictions),
    })

    return report_rows


def save_confusion_matrix(
    predictions,
    labels,
    target_names,
    task_name,
    feature_name,
):
    matrix = confusion_matrix(
        predictions["actual"],
        predictions["predicted"],
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names,
    )

    matrix_path = (
        RESULT_DIR
        / f"confusion_matrix_{task_name}_{feature_name}.csv"
    )

    matrix_df.to_csv(matrix_path)

    print("\nAggregated confusion matrix:")
    print(matrix_df)
    print("\nSaved:", matrix_path)


def main():
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(
            PROCESSED_DATASET_PATH
        )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading dataset...")

    dataframe = pd.read_csv(
        PROCESSED_DATASET_PATH
    )

    print("Dataset shape:", dataframe.shape)
    print(
        "Unique timestamp groups:",
        dataframe["timestamp"].nunique(),
    )

    validator = CrossValidator()

    all_predictions = []
    all_reports = []

    for task_name, task_config in EXPERIMENTS.items():
        target_column = task_config["target"]
        labels = task_config["classes"]
        target_names = task_config["display_labels"]

        print("\n" + "=" * 65)
        print(f"TASK: {task_name.upper()}")
        print("=" * 65)

        for feature_name, features in FEATURE_SETS.items():
            print("\n" + "-" * 65)
            print("Feature set:", feature_name)
            print("Number of features:", len(features))
            print("-" * 65)

            _, predictions = validator.validate_with_predictions(
                dataframe=dataframe,
                target_column=target_column,
                features=features,
                task_name=task_name,
                feature_name=feature_name,
            )

            all_predictions.append(predictions)

            report_rows = build_classification_report(
                predictions=predictions,
                labels=labels,
                target_names=target_names,
                task_name=task_name,
                feature_name=feature_name,
            )

            all_reports.extend(report_rows)

            save_confusion_matrix(
                predictions=predictions,
                labels=labels,
                target_names=target_names,
                task_name=task_name,
                feature_name=feature_name,
            )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    reports_df = pd.DataFrame(
        all_reports
    )

    predictions_path = (
        RESULT_DIR / "cv_detailed_predictions.csv"
    )

    reports_path = (
        RESULT_DIR / "cv_classification_report.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    reports_df.to_csv(
        reports_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("DETAILED CROSS-VALIDATION COMPLETED")
    print("=" * 65)

    print("Predictions saved to:", predictions_path)
    print("Classification reports saved to:", reports_path)

    print("\nFinal report:")
    print(reports_df.to_string(index=False))


if __name__ == "__main__":
    main()
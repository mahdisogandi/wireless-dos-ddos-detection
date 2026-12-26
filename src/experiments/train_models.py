import joblib
import pandas as pd

from src.config.settings import (
    FEATURES,
    EXPERIMENTS,
    PROCESSED_DATASET_DIR,
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR,
)

from src.models.model_factory import create_models

from src.evaluation.metrics import evaluate_classifier

from src.visualization.confusion_matrix import (
    save_confusion_matrix,
)


def run_experiment(experiment_name, config):
    """
    Train and evaluate all models for one experiment.
    """

    target = config["target"]

    print("\n" + "=" * 60)
    print("Experiment:", experiment_name)
    print("=" * 60)

    train_path = (
        PROCESSED_DATASET_DIR
        / f"{target}_train.csv"
    )

    test_path = (
        PROCESSED_DATASET_DIR
        / f"{target}_test.csv"
    )

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Train/test files not found for {experiment_name}"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURES]
    y_train = train_df[target]

    X_test = test_df[FEATURES]
    y_test = test_df[target]

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    models = create_models()

    all_metrics = []
    reports = []

    for model_name, model in models.items():

        print("\n" + "-" * 50)
        print("Training:", model_name)
        print("-" * 50)

        # Train model
        model.fit(X_train, y_train)

        # Evaluate model
        metrics, report, predictions = evaluate_classifier(
            model,
            X_test,
            y_test,
            config["classes"],
            config["display_labels"],
        )

        print("\nClassification Report:")
        print(report)

        # Add experiment information
        metrics["experiment"] = experiment_name
        metrics["model"] = model_name

        all_metrics.append(metrics)

        reports.append(
            f"\n{'=' * 50}\n"
            f"{experiment_name} - {model_name}\n"
            f"{'=' * 50}\n"
            f"{report}"
        )

        # Save confusion matrix
        figure_path = save_confusion_matrix(
            y_test,
            predictions,
            config["classes"],
            config["display_labels"],
            model_name,
            experiment_name,
            FIGURE_DIR,
        )

        print("Confusion matrix saved:", figure_path)

        # Save trained model
        model_filename = (
            f"{experiment_name}_"
            f"{model_name.lower().replace(' ', '_')}.joblib"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(model, model_path)

        print("Model saved:", model_path)

    return all_metrics, reports


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    reports = []

    for experiment_name, config in EXPERIMENTS.items():

        metrics, experiment_reports = run_experiment(
            experiment_name,
            config,
        )

        results.extend(metrics)
        reports.extend(experiment_reports)

    # Save evaluation metrics
    results_df = pd.DataFrame(results)

    results_path = RESULT_DIR / "model_metrics.csv"

    results_df.to_csv(
        results_path,
        index=False,
    )

    # Save classification reports
    report_path = RESULT_DIR / "classification_reports.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write("\n".join(reports))

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.sort_values(
            ["experiment", "f1_macro"],
            ascending=[True, False],
        ).to_string(index=False)
    )

    print("\nMetrics saved:", results_path)
    print("Reports saved:", report_path)

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()

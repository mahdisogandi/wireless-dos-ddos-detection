
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")
FIGURE_DIR = RESULT_DIR / "figures"

FEATURES = [
    "dlBytes", "dlMcs", "dlBler",
    "ulBytes", "ulMcs", "ulBler",
    "phr", "pcmax", "rsrq", "sinr",
    "rsrp", "rssi", "cqi",
    "pucchSnr", "puschSnr"
]

RANDOM_STATE = 42

EXPERIMENTS = {
    "multiclass": {
        "target": "target_multiclass",
        "classes": [
            "Benign",
            "DoS",
            "DDoS",
            "Other Attack"
        ],
        "display_labels": [
            "Benign",
            "DoS",
            "DDoS",
            "Other Attack"
        ]
    },
    "binary": {
        "target": "target_binary",
        "classes": [0, 1],
        "display_labels": [
            "Non-DoS/DDoS",
            "DoS/DDoS"
        ]
    }
}


def create_models():
    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample",
            n_jobs=-1
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ])
    }


def evaluate_model(model, X_test, y_test, classes, display_labels,
                   experiment_name, model_name):

    predictions = model.predict(X_test)

    metrics = {
        "experiment": experiment_name,
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "f1_weighted": f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )
    }

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=display_labels,
        zero_division=0
    )
    print(report)

    # Save confusion matrix.
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=classes,
        display_labels=display_labels,
        cmap="Blues",
        xticks_rotation=30
    )

    display.ax_.set_title(
        f"{model_name} - {experiment_name}"
    )

    display.figure_.tight_layout()

    figure_path = (
        FIGURE_DIR /
        f"{experiment_name}_{model_name.lower().replace(' ', '_')}.png"
    )

    display.figure_.savefig(figure_path, dpi=150)
    plt.close(display.figure_)

    print("Confusion matrix saved:", figure_path)

    return metrics, report


def run_experiment(experiment_name, config):
    target = config["target"]

    print("\n" + "=" * 60)
    print("Experiment:", experiment_name)
    print("=" * 60)

    train_path = DATA_DIR / f"{target}_train.csv"
    test_path = DATA_DIR / f"{target}_test.csv"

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

        model.fit(X_train, y_train)

        metrics, report = evaluate_model(
            model,
            X_test,
            y_test,
            config["classes"],
            config["display_labels"],
            experiment_name,
            model_name
        )

        all_metrics.append(metrics)

        reports.append(
            f"\n{'=' * 50}\n"
            f"{experiment_name} - {model_name}\n"
            f"{'=' * 50}\n"
            f"{report}"
        )

        # Save trained model.
        model_path = (
            MODEL_DIR /
            f"{experiment_name}_{model_name.lower().replace(' ', '_')}.joblib"
        )

        joblib.dump(model, model_path)

        print("Model saved:", model_path)

    return all_metrics, reports


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    reports = []

    for experiment_name, config in EXPERIMENTS.items():
        metrics, experiment_reports = run_experiment(
            experiment_name,
            config
        )

        results.extend(metrics)
        reports.extend(experiment_reports)

    # Save all evaluation metrics.
    results_df = pd.DataFrame(results)

    results_path = RESULT_DIR / "model_metrics.csv"
    results_df.to_csv(results_path, index=False)

    # Save detailed classification reports.
    report_path = RESULT_DIR / "classification_reports.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(reports))

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.sort_values(
            ["experiment", "f1_macro"],
            ascending=[True, False]
        ).to_string(index=False)
    )

    print("\nMetrics saved:", results_path)
    print("Reports saved:", report_path)
    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()

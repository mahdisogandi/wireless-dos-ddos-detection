import joblib
import pandas as pd

from src.config.settings import (
    FEATURES,
    EXPERIMENTS,
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR,
    PROCESSED_DATASET_PATH,
    RANDOM_STATE,
)

from src.evaluation.feature_importance import (
    calculate_permutation_importance,
)

from src.visualization.feature_importance import (
    save_feature_importance_plot,
)


def run_experiment(experiment_name, config):
    print(f"\n{'=' * 60}")
    print(f"Feature Importance: {experiment_name}")
    print(f"{'=' * 60}")

    target = config["target"]

    test_path = (
        PROCESSED_DATASET_PATH.parent
        / f"{target}_test.csv"
    )

    test_df = pd.read_csv(test_path)

    X_test = test_df[FEATURES]
    y_test = test_df[target]

    model_path = (
        MODEL_DIR
        / f"{experiment_name}_random_forest.joblib"
    )

    model = joblib.load(model_path)

    importance_df = calculate_permutation_importance(
        model=model,
        X_test=X_test,
        y_test=y_test,
        features=FEATURES,
        random_state=RANDOM_STATE,
    )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = (
        RESULT_DIR
        / f"{experiment_name}_feature_importance.csv"
    )

    importance_df.to_csv(csv_path, index=False)

    figure_path = save_feature_importance_plot(
        importance_df=importance_df,
        experiment_name=experiment_name,
        output_dir=FIGURE_DIR,
    )

    print(importance_df.to_string(index=False))
    print(f"\nCSV saved: {csv_path}")
    print(f"Plot saved: {figure_path}")


def main():
    for experiment_name, config in EXPERIMENTS.items():
        run_experiment(experiment_name, config)


if __name__ == "__main__":
    main()
import pandas as pd

from src.config.settings import (
    FEATURES,
    EXPERIMENTS,
    PROCESSED_DATASET_PATH,
    RESULT_DIR,
)

from src.evaluation.ablation import evaluate_feature_set


ABLATION_FEATURES = ["dlBytes", "ulBytes"]


def run_experiment(experiment_name, config):
    target = config["target"]

    train_path = (
        PROCESSED_DATASET_PATH.parent
        / f"{target}_train.csv"
    )
    test_path = (
        PROCESSED_DATASET_PATH.parent
        / f"{target}_test.csv"
    )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURES]
    y_train = train_df[target]

    X_test = test_df[FEATURES]
    y_test = test_df[target]

    reduced_features = [
        feature
        for feature in FEATURES
        if feature not in ABLATION_FEATURES
    ]

    results = []

    for label, selected_features in [
        ("All features", FEATURES),
        ("Without dlBytes and ulBytes", reduced_features),
    ]:
        metrics = evaluate_feature_set(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            features=selected_features,
        )

        result = {
            "experiment": experiment_name,
            "feature_set": label,
            "feature_count": len(selected_features),
            **metrics,
        }

        results.append(result)

    return results


def main():
    all_results = []

    for experiment_name, config in EXPERIMENTS.items():
        print(f"\n{'=' * 55}")
        print(f"Experiment: {experiment_name}")
        print(f"{'=' * 55}")

        results = run_experiment(
            experiment_name,
            config,
        )

        all_results.extend(results)

        baseline = results[0]
        ablation = results[1]

        print("\nBaseline:")
        print(baseline)

        print("\nWithout byte counters:")
        print(ablation)

        difference = (
            baseline["f1_macro"]
            - ablation["f1_macro"]
        )

        print(f"\nMacro F1 difference: {difference:.4f}")

    results_df = pd.DataFrame(all_results)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULT_DIR / "feature_ablation_results.csv"

    results_df.to_csv(output_path, index=False)

    print(f"\n{'=' * 55}")
    print("FINAL ABLATION COMPARISON")
    print(f"{'=' * 55}")

    print(results_df.to_string(index=False))
    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
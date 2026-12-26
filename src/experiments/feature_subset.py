import pandas as pd

from src.config.settings import (
    FEATURE_SETS,
    EXPERIMENTS,
    PROCESSED_DATASET_PATH,
)

from src.evaluation.ablation import evaluate_feature_set

def run_experiment(task_name, config):
    target = config["target"]

    dataset_dir = PROCESSED_DATASET_PATH.parent

    train_df = pd.read_csv(
        dataset_dir / f"{target}_train.csv"
    )

    test_df = pd.read_csv(
        dataset_dir / f"{target}_test.csv"
    )

    features = FEATURE_SETS["byte_features_only"]

    metrics = evaluate_feature_set(
        X_train=train_df,
        y_train=train_df[target],
        X_test=test_df,
        y_test=test_df[target],
        features=features,
    )

    return metrics

def main():
    for task_name, config in EXPERIMENTS.items():
        print(f"\n{'=' * 65}")
        print(f"Task: {task_name}")
        print(f"{'=' * 65}")

        metrics = run_experiment(task_name, config)

        print("\nFeatures: byte_features_only")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision_macro']:.4f}")
        print(f"Recall:    {metrics['recall_macro']:.4f}")
        print(f"Macro F1:  {metrics['f1_macro']:.4f}")
if __name__ == "__main__":
    main()
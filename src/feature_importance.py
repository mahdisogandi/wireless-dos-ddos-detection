
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.inspection import permutation_importance


DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("results")

FEATURES = [
    "dlBytes", "dlMcs", "dlBler",
    "ulBytes", "ulMcs", "ulBler",
    "phr", "pcmax", "rsrq", "sinr",
    "rsrp", "rssi", "cqi",
    "pucchSnr", "puschSnr"
]


EXPERIMENTS = {
    "multiclass": {
        "target": "target_multiclass",
        "model": "multiclass_random_forest"
    },
    "binary": {
        "target": "target_binary",
        "model": "binary_random_forest"
    }
}


def analyze_importance(experiment_name, config):
    print("\n" + "=" * 50)
    print("Experiment:", experiment_name)
    print("=" * 50)

    test_df = pd.read_csv(
        DATA_DIR / f"{config['target']}_test.csv"
    )

    X_test = test_df[FEATURES]
    y_test = test_df[config["target"]]

    model = joblib.load(
        MODEL_DIR / f"{config['model']}.joblib"
    )

    print("Calculating permutation importance...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="f1_macro",
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False
    )

    print("\nFeature importance:")
    print(importance_df.to_string(index=False))

    # Save results.
    csv_path = OUTPUT_DIR / f"{experiment_name}_feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    # Plot results.
    plot_df = importance_df.sort_values("importance_mean")

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"]
    )

    plt.xlabel("Decrease in Macro F1-score")
    plt.ylabel("Feature")
    plt.title(
        f"Permutation Feature Importance - {experiment_name}"
    )

    plt.tight_layout()

    figure_path = (
        OUTPUT_DIR /
        "figures" /
        f"{experiment_name}_feature_importance.png"
    )

    plt.savefig(figure_path, dpi=150)
    plt.close()

    print("\nSaved:", csv_path)
    print("Saved:", figure_path)


def main():
    for experiment_name, config in EXPERIMENTS.items():
        analyze_importance(experiment_name, config)

    print("\nFeature importance analysis completed.")


if __name__ == "__main__":
    main()

import pandas as pd

from src.config.settings import (
    BYTE_FEATURES,
    MULTICLASS_TARGET,
    PROCESSED_DATASET_PATH,
    FIGURE_DIR,
)

from src.analysis.traffic_features import (
    calculate_feature_statistics,
)

from src.visualization.traffic_features import (
    save_feature_distribution,
)


def analyze_feature(dataframe, feature):
    print("\n" + "=" * 60)
    print("Feature:", feature)
    print("=" * 60)

    stats = calculate_feature_statistics(
        dataframe=dataframe,
        feature=feature,
        target_column=MULTICLASS_TARGET,
    )

    print("\nStatistics by attack category:")
    print(stats.round(3).to_string())

    output_path = save_feature_distribution(
        dataframe=dataframe,
        feature=feature,
        output_dir=FIGURE_DIR,
        target_column=MULTICLASS_TARGET,
    )

    print("\nPlot saved:", output_path)


def main():
    if not PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(PROCESSED_DATASET_PATH)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(PROCESSED_DATASET_PATH)

    for feature in BYTE_FEATURES:
        analyze_feature(dataframe, feature)

    print("\nTraffic feature analysis completed.")


if __name__ == "__main__":
    main()
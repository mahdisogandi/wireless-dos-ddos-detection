from src.config.settings import RAW_DATASET_PATH
from src.data.database import load_sqlite_table
from src.analysis.labels import (
    calculate_label_statistics,
    calculate_attack_combinations,
)


LABEL_COLUMNS = [
    "traffic_type",
    "attack_category",
    "attack_subcategory",
]


def main():
    dataframe = load_sqlite_table(RAW_DATASET_PATH)

    print("Dataset shape:", dataframe.shape)

    statistics = calculate_label_statistics(
        dataframe,
        LABEL_COLUMNS,
    )

    for column, result in statistics.items():
        print("\n" + "=" * 60)
        print(f"VALUE COUNTS: {column}")
        print("=" * 60)
        print(result.to_string(index=False))

    combinations = calculate_attack_combinations(dataframe)

    print("\n" + "=" * 60)
    print("ATTACK CATEGORY / SUBCATEGORY COMBINATIONS")
    print("=" * 60)
    print(combinations.to_string(index=False))

    print("\nLabel analysis completed.")


if __name__ == "__main__":
    main()
from src.config.settings import RAW_DATASET_PATH
from src.data.database import load_sqlite_table

from src.analysis.sessions import (
    prepare_session_data,
    calculate_ue_attack_distribution,
    calculate_category_transitions,
    calculate_time_gaps,
    calculate_category_time_spans,
    calculate_daily_distribution,
)


def main():
    dataframe = load_sqlite_table(RAW_DATASET_PATH)

    dataframe = prepare_session_data(dataframe)

    # 1. Category transitions
    changes = calculate_category_transitions(dataframe)

    print("=" * 70)
    print("1. ATTACK CATEGORY TRANSITIONS")
    print("=" * 70)

    print(f"Total category transitions: {len(changes) - 1}")

    for _, row in changes.iterrows():
        print(
            f"{row['datetime']} | "
            f"{row['previous_category']} -> "
            f"{row['attack_category']}"
        )

    # 2. Time gaps
    unique_times = calculate_time_gaps(dataframe)

    print("\n" + "=" * 70)
    print("2. LARGE TIME GAPS")
    print("=" * 70)

    for threshold in [5, 30, 60, 300, 1800]:
        count = (unique_times["gap_seconds"] > threshold).sum()

        print(
            f"Gaps greater than {threshold:4} seconds: {count:,}"
        )

    # 3. Category time spans
    summary = calculate_category_time_spans(dataframe)

    print("\n" + "=" * 70)
    print("3. TIME SPAN PER CATEGORY")
    print("=" * 70)

    print(summary.to_string())

    # 4. Daily distribution
    daily = calculate_daily_distribution(dataframe)

    print("\n" + "=" * 70)
    print("4. DAILY CLASS DISTRIBUTION")

    # 5. Attack distribution per UE
    ue_distribution = calculate_ue_attack_distribution(dataframe)

    print("\n" + "=" * 70)
    print("5. ATTACK DISTRIBUTION PER UE")
    print("=" * 70)

    print(ue_distribution.to_string())

    print("\nTotal records per UE:")
    print(ue_distribution.sum(axis=1).to_string())

    print("=" * 70)

    print(daily.to_string())

    print("\nSession analysis completed.")


if __name__ == "__main__":
    main()
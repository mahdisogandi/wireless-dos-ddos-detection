from src.config.settings import RAW_DATASET_PATH
from src.data.database import load_sqlite_table

from src.analysis.timestamp_groups import (
    calculate_timestamp_groups,
    calculate_timestamp_intervals,
    calculate_records_distribution,
    find_mixed_category_timestamps,
)


def main():
    dataframe = load_sqlite_table(RAW_DATASET_PATH)

    groups = calculate_timestamp_groups(dataframe)

    # 1. Timestamp group statistics
    print("=" * 65)
    print("1. TIMESTAMP GROUP STATISTICS")
    print("=" * 65)

    print(f"Total records: {len(dataframe):,}")
    print(f"Unique timestamps: {len(groups):,}")
    print(f"Timestamps with multiple records: {(groups['records'] > 1).sum():,}")
    print(f"Maximum records per timestamp: {groups['records'].max()}")
    print(f"Average records per timestamp: {groups['records'].mean():.2f}")

    # 2. Mixed categories
    print("\n" + "=" * 65)
    print("2. MULTIPLE CATEGORIES IN SAME TIMESTAMP")
    print("=" * 65)

    mixed = find_mixed_category_timestamps(groups)

    print(f"Timestamps containing multiple categories: {len(mixed):,}")

    if not mixed.empty:
        print("\nExamples:")
        print(mixed.head(20).to_string())
    else:
        print("No timestamp contains multiple attack categories.")

    # 3. Records distribution
    print("\n" + "=" * 65)
    print("3. RECORDS PER TIMESTAMP DISTRIBUTION")
    print("=" * 65)

    distribution = calculate_records_distribution(groups)
    print(distribution.to_string())

    # 4. Time intervals
    print("\n" + "=" * 65)
    print("4. TIME INTERVAL BETWEEN CONSECUTIVE TIMESTAMPS")
    print("=" * 65)

    intervals = calculate_timestamp_intervals(groups)

    print(f"Minimum interval: {intervals.min():.3f} seconds")
    print(f"Median interval: {intervals.median():.3f} seconds")
    print(f"Maximum interval: {intervals.max():.3f} seconds")

    print("\nInterval distribution (seconds):")
    print(intervals.describe().to_string())

    # 5. Examples
    print("\n" + "=" * 65)
    print("5. EXAMPLE TIMESTAMP GROUPS")
    print("=" * 65)

    print(groups.head(15).to_string())

    print("\nTimestamp group analysis completed.")


if __name__ == "__main__":
    main()
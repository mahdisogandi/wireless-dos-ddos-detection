from src.config.settings import RAW_DATASET_PATH
from src.data.database import load_sqlite_table
from src.data.audit import audit_dataset


def main():
    dataframe = load_sqlite_table(RAW_DATASET_PATH)
    results = audit_dataset(dataframe)

    print("=" * 65)
    print("1. DATASET SHAPE")
    print("=" * 65)
    print(f"Rows: {results['shape'][0]:,}")
    print(f"Columns: {results['shape'][1]}")

    print("\n" + "=" * 65)
    print("2. COLUMN DATA TYPES")
    print("=" * 65)
    print(results["dtypes"].to_string())

    print("\n" + "=" * 65)
    print("3. MISSING VALUES")
    print("=" * 65)
    print(results["missing_values"].to_string())
    print(f"\nTotal missing values: {results['total_missing']:,}")

    print("\n" + "=" * 65)
    print("4. DUPLICATE ROWS")
    print("=" * 65)
    print(f"Duplicate rows: {results['duplicate_rows']:,}")

    print("\n" + "=" * 65)
    print("5. UNIQUE VALUES PER COLUMN")
    print("=" * 65)
    print(results["unique_values"].to_string())

    print("\n" + "=" * 65)
    print("6. NUMERIC FEATURES SUMMARY")
    print("=" * 65)
    print(results["numeric_summary"].to_string())

    print("\n" + "=" * 65)
    print("7. SAMPLE RECORDS")
    print("=" * 65)
    print(results["sample_records"].to_string(index=False))

    print("\n" + "=" * 65)
    print("8. ATTACK CATEGORY DISTRIBUTION")
    print("=" * 65)
    print(results["attack_distribution"].to_string())

    print("\nData audit completed.")


if __name__ == "__main__":
    main()
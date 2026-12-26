import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

connection = sqlite3.connect(DB_PATH)

df = pd.read_sql_query(
    """
    SELECT timestamp, ue_id, attack_category
    FROM lower_layer_data
    ORDER BY timestamp
    """,
    connection
)

connection.close()

# گروه‌بندی رکوردها بر اساس زمان
groups = df.groupby("timestamp").agg(
    records=("timestamp", "size"),
    unique_ues=("ue_id", "nunique"),
    unique_categories=("attack_category", "nunique"),
    categories=("attack_category", lambda x: ", ".join(sorted(x.unique())))
)

print("=" * 65)
print("1. TIMESTAMP GROUP STATISTICS")
print("=" * 65)

print(f"Total records: {len(df):,}")
print(f"Unique timestamps: {len(groups):,}")
print(f"Timestamps with multiple records: {(groups['records'] > 1).sum():,}")
print(f"Maximum records per timestamp: {groups['records'].max()}")
print(f"Average records per timestamp: {groups['records'].mean():.2f}")

print("\n" + "=" * 65)
print("2. MULTIPLE CATEGORIES IN SAME TIMESTAMP")
print("=" * 65)

mixed = groups[groups["unique_categories"] > 1]

print(f"Timestamps containing multiple categories: {len(mixed):,}")

if not mixed.empty:
    print("\nExamples:")
    print(mixed.head(20).to_string())
else:
    print("No timestamp contains multiple attack categories.")

print("\n" + "=" * 65)
print("3. RECORDS PER TIMESTAMP DISTRIBUTION")
print("=" * 65)

print(groups["records"].value_counts().sort_index().to_string())

print("\n" + "=" * 65)
print("4. TIME INTERVAL BETWEEN CONSECUTIVE TIMESTAMPS")
print("=" * 65)

timestamps = pd.Series(
    groups.index.sort_values()
)

intervals = timestamps.diff().dropna() / 1000

print(f"Minimum interval: {intervals.min():.3f} seconds")
print(f"Median interval: {intervals.median():.3f} seconds")
print(f"Maximum interval: {intervals.max():.3f} seconds")

print("\nInterval distribution (seconds):")
print(intervals.describe().to_string())

print("\n" + "=" * 65)
print("5. EXAMPLE TIMESTAMP GROUPS")
print("=" * 65)

print(groups.head(15).to_string())

print("\nTimestamp group analysis completed.")

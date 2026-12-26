import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DB_PATH}")

connection = sqlite3.connect(DB_PATH)

df = pd.read_sql_query(
    """
    SELECT
        timestamp,
        ue_id,
        attack_category,
        attack_subcategory
    FROM lower_layer_data
    """,
    connection
)

connection.close()

# تبدیل timestamp به تاریخ قابل خواندن
df["datetime"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    errors="coerce"
)

print("=" * 65)
print("1. TIMESTAMP RANGE")
print("=" * 65)

print(f"Minimum timestamp: {df['datetime'].min()}")
print(f"Maximum timestamp: {df['datetime'].max()}")
print(f"Unique timestamps: {df['timestamp'].nunique():,}")

print("\n" + "=" * 65)
print("2. IS DATA CHRONOLOGICALLY ORDERED?")
print("=" * 65)

is_ordered = df["timestamp"].is_monotonic_increasing
print(f"Chronologically ordered: {is_ordered}")

print("\n" + "=" * 65)
print("3. TIMESTAMP RANGE PER ATTACK CATEGORY")
print("=" * 65)

summary = df.groupby("attack_category").agg(
    samples=("timestamp", "count"),
    min_time=("datetime", "min"),
    max_time=("datetime", "max"),
    unique_ues=("ue_id", "nunique"),
    unique_timestamps=("timestamp", "nunique")
)

print(summary.to_string())

print("\n" + "=" * 65)
print("4. RECORD COUNTS PER UE")
print("=" * 65)

print(
    df.groupby("ue_id")["attack_category"]
    .value_counts()
    .unstack(fill_value=0)
    .to_string()
)

print("\n" + "=" * 65)
print("5. FIRST AND LAST 10 RECORDS")
print("=" * 65)

print("\nFirst 10 records:")
print(
    df[["datetime", "ue_id", "attack_category"]]
    .head(10)
    .to_string(index=False)
)

print("\nLast 10 records:")
print(
    df[["datetime", "ue_id", "attack_category"]]
    .tail(10)
    .to_string(index=False)
)

print("\nTemporal inspection completed.")

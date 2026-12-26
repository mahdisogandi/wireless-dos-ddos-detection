import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

connection = sqlite3.connect(DB_PATH)

df = pd.read_sql_query(
    """
    SELECT timestamp, attack_category
    FROM lower_layer_data
    """,
    connection
)

connection.close()

# مرتب‌سازی بر اساس زمان
df = df.sort_values("timestamp").reset_index(drop=True)

df["datetime"] = pd.to_datetime(
    df["timestamp"],
    unit="ms"
)

# بررسی تغییر کلاس در ترتیب زمانی
df["previous_category"] = df["attack_category"].shift(1)

changes = df[
    df["attack_category"] != df["previous_category"]
].copy()

print("=" * 70)
print("1. ATTACK CATEGORY TRANSITIONS")
print("=" * 70)

print(f"Total category transitions: {len(changes) - 1}")

print("\nTransitions:")
for _, row in changes.iterrows():
    print(
        f"{row['datetime']} | "
        f"{row['previous_category']} -> "
        f"{row['attack_category']}"
    )


# بررسی فاصله زمانی بین timestampهای یکتا
unique_times = (
    df[["timestamp", "datetime"]]
    .drop_duplicates()
    .sort_values("timestamp")
    .reset_index(drop=True)
)

unique_times["gap_seconds"] = (
    unique_times["timestamp"].diff() / 1000
)

print("\n" + "=" * 70)
print("2. LARGE TIME GAPS")
print("=" * 70)

for threshold in [5, 30, 60, 300, 1800]:
    count = (
        unique_times["gap_seconds"] > threshold
    ).sum()

    print(
        f"Gaps greater than {threshold:4} seconds: {count:,}"
    )


# بررسی بازه زمانی هر کلاس
print("\n" + "=" * 70)
print("3. TIME SPAN PER CATEGORY")
print("=" * 70)

summary = df.groupby("attack_category").agg(
    records=("timestamp", "size"),
    first_seen=("datetime", "min"),
    last_seen=("datetime", "max"),
    unique_times=("timestamp", "nunique")
)

summary["duration_minutes"] = (
    summary["last_seen"] - summary["first_seen"]
).dt.total_seconds() / 60

print(summary.to_string())

# بررسی تعداد نمونه‌های هر کلاس در روزهای مختلف
print("\n" + "=" * 70)
print("4. DAILY CLASS DISTRIBUTION")
print("=" * 70)

df["date"] = df["datetime"].dt.date

daily = pd.crosstab(
    df["date"],
    df["attack_category"]
)

print(daily.to_string())

print("\nSession analysis completed.")

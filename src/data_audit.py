import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DB_PATH}")

connection = sqlite3.connect(DB_PATH)

df = pd.read_sql_query(
    "SELECT * FROM lower_layer_data",
    connection
)

connection.close()

print("=" * 65)
print("1. DATASET SHAPE")
print("=" * 65)
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")

print("\n" + "=" * 65)
print("2. COLUMN DATA TYPES")
print("=" * 65)
print(df.dtypes.to_string())

print("\n" + "=" * 65)
print("3. MISSING VALUES")
print("=" * 65)
missing = df.isnull().sum()
print(missing.to_string())
print(f"\nTotal missing values: {missing.sum():,}")

print("\n" + "=" * 65)
print("4. DUPLICATE ROWS")
print("=" * 65)
print(f"Duplicate rows: {df.duplicated().sum():,}")

print("\n" + "=" * 65)
print("5. UNIQUE VALUES PER COLUMN")
print("=" * 65)
for column in df.columns:
    print(f"{column:25} | {df[column].nunique():,}")

print("\n" + "=" * 65)
print("6. NUMERIC FEATURES SUMMARY")
print("=" * 65)
print(df.describe().to_string())

print("\n" + "=" * 65)
print("7. SAMPLE RECORDS")
print("=" * 65)
print(df.head(5).to_string(index=False))

print("\n" + "=" * 65)
print("8. ATTACK CATEGORY DISTRIBUTION")
print("=" * 65)
print(df["attack_category"].value_counts().to_string())

print("\nData audit completed.")

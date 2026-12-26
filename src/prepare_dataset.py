
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")
OUTPUT_PATH = Path("dataset/processed/ml_dataset.csv")

FEATURES = [
    "dlBytes", "dlMcs", "dlBler",
    "ulBytes", "ulMcs", "ulBler",
    "phr", "pcmax", "rsrq", "sinr",
    "rsrp", "rssi", "cqi",
    "pucchSnr", "puschSnr"
]

if not DB_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DB_PATH}")

# Read original dataset
connection = sqlite3.connect(DB_PATH)

df = pd.read_sql_query(
    "SELECT * FROM lower_layer_data",
    connection
)

connection.close()

print("Original dataset:", df.shape)

# Keep only model features and required metadata
df = df[FEATURES + [
    "timestamp",
    "attack_category"
]].copy()

# Create four-class target
def map_multiclass(category):
    if category == "Benign":
        return "Benign"
    elif category == "DoS":
        return "DoS"
    elif category == "DDoS":
        return "DDoS"
    else:
        return "Other Attack"

df["target_multiclass"] = (
    df["attack_category"].apply(map_multiclass)
)

# Create binary target
# 1 = DoS or DDoS
# 0 = Benign or other attack categories
df["target_binary"] = (
    df["attack_category"]
    .isin(["DoS", "DDoS"])
    .astype(int)
)

# Remove original category column
df.drop(columns=["attack_category"], inplace=True)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check infinite values in model features
print("\nInfinite values:")
print(
    df[FEATURES]
    .isin([float("inf"), float("-inf")])
    .sum()
)

# Validate target classes
print("\nFour-class distribution:")
print(df["target_multiclass"].value_counts())

print("\nBinary distribution:")
print(df["target_binary"].value_counts())

# Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nProcessed dataset saved to:", OUTPUT_PATH)
print("Final dataset shape:", df.shape)
print("\nDataset preparation completed.")

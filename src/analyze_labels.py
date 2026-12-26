import sqlite3
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DB_PATH}")

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

TABLE = "lower_layer_data"

def show_value_counts(column_name):
    print("\n" + "=" * 60)
    print(f"VALUE COUNTS: {column_name}")
    print("=" * 60)

    cursor.execute(
        f"""
        SELECT "{column_name}", COUNT(*)
        FROM "{TABLE}"
        GROUP BY "{column_name}"
        ORDER BY COUNT(*) DESC
        """
    )

    for value, count in cursor.fetchall():
        print(f"{str(value):30} | {count:8,}")

    cursor.execute(
        f"""
        SELECT COUNT(*)
        FROM "{TABLE}"
        WHERE "{column_name}" IS NULL
        """
    )

    null_count = cursor.fetchone()[0]
    print(f"\nNULL values: {null_count:,}")


# بررسی ستون‌های مرتبط با برچسب‌گذاری
for column in [
    "traffic_type",
    "attack_category",
    "attack_subcategory",
]:
    show_value_counts(column)


# بررسی ترکیب نوع حمله و زیرنوع حمله
print("\n" + "=" * 60)
print("ATTACK CATEGORY / SUBCATEGORY COMBINATIONS")
print("=" * 60)

cursor.execute(
    f"""
    SELECT attack_category, attack_subcategory, COUNT(*)
    FROM "{TABLE}"
    GROUP BY attack_category, attack_subcategory
    ORDER BY COUNT(*) DESC
    """
)

for category, subcategory, count in cursor.fetchall():
    print(
        f"Category: {str(category):20} | "
        f"Subcategory: {str(subcategory):25} | "
        f"Count: {count:,}"
    )


connection.close()

print("\nLabel analysis completed.")

import sqlite3
from pathlib import Path

DB_PATH = Path("dataset/raw/Lower_Layer_Data.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DB_PATH}")

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

print("=" * 60)
print("DATABASE INFORMATION")
print("=" * 60)

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
""")

tables = cursor.fetchall()

print("\nAvailable tables:")

for table in tables:
    table_name = table[0]

    print(f"\nTable: {table_name}")

    cursor.execute(f'PRAGMA table_info("{table_name}")')
    columns = cursor.fetchall()

    for column in columns:
        print(
            f"  Column: {column[1]}, "
            f"Type: {column[2]}"
        )

    cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"')
    row_count = cursor.fetchone()[0]

    print(f"  Total rows: {row_count}")

connection.close()

print("\nDatabase inspection completed.")

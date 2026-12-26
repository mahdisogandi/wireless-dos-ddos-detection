import sqlite3
import pandas as pd

from src.config.settings import DATABASE_TABLE


def load_sqlite_table(
    database_path,
    table_name=DATABASE_TABLE,
):
    """
    Load all records from a SQLite table.
    """

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    query = f'SELECT * FROM "{table_name}"'

    with sqlite3.connect(database_path) as connection:
        dataframe = pd.read_sql_query(
            query,
            connection,
        )

    return dataframe

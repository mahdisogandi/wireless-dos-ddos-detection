import pandas as pd

from src.config.settings import RAW_DATASET_PATH
from src.data.database import load_sqlite_table


class DatasetLoader:
    """
    Responsible for loading the raw project dataset.
    """

    def __init__(self, database_path=RAW_DATASET_PATH):
        self.database_path = database_path

    def load(self):
        dataframe = load_sqlite_table(
            self.database_path
        )

        print("Original dataset:", dataframe.shape)

        return dataframe

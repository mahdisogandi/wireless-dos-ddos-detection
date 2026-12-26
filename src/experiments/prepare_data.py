from src.config.settings import (
    RAW_DATASET_PATH,
    PROCESSED_DATASET_PATH,
)

from src.data.loader import DatasetLoader
from src.data.preprocessing import DatasetPreprocessor
from src.data.validation import validate_processed_dataset


def main():
    # 1. Load raw dataset
    loader = DatasetLoader(RAW_DATASET_PATH)
    raw_df = loader.load()

    # 2. Transform dataset
    preprocessor = DatasetPreprocessor()
    processed_df = preprocessor.transform(raw_df)

    # 3. Validate processed dataset
    validate_processed_dataset(processed_df)

    # 4. Save processed dataset
    PROCESSED_DATASET_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_df.to_csv(
        PROCESSED_DATASET_PATH,
        index=False,
    )

    print(
        "\nProcessed dataset saved to:",
        PROCESSED_DATASET_PATH,
    )

    print("Final dataset shape:", processed_df.shape)
    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()

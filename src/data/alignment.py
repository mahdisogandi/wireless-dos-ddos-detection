import sqlite3

import numpy as np
import pandas as pd

from src.config.settings import (
    RAW_DATASET_PATH,
    DATABASE_TABLE,
    FEATURES,
    MULTICLASS_TARGET,
)


def load_raw_dataset():
    """
    Load the original SQLite dataset while preserving row order.
    """

    print("Loading original SQLite database...")

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {RAW_DATASET_PATH}"
        )

    query = f"""
        SELECT rowid AS source_rowid, *
        FROM "{DATABASE_TABLE}"
        ORDER BY rowid
    """

    with sqlite3.connect(RAW_DATASET_PATH) as connection:
        raw_df = pd.read_sql_query(query, connection)

    print("Raw dataset shape:", raw_df.shape)

    return raw_df


def validate_alignment(raw_df, processed_df):
    """
    Validate that raw and processed datasets have identical
    row ordering and matching feature values.
    """

    print("\nValidating dataset alignment...")

    if len(raw_df) != len(processed_df):
        raise ValueError(
            "Raw and processed dataset row counts do not match."
        )

    # Validate timestamp order.
    raw_timestamps = raw_df["timestamp"].astype(str)
    processed_timestamps = processed_df["timestamp"].astype(str)

    if not raw_timestamps.equals(processed_timestamps):
        raise ValueError(
            "Timestamp order mismatch."
        )

    # Validate model features.
    for feature in FEATURES:
        raw_values = pd.to_numeric(
            raw_df[feature],
            errors="raise",
        ).to_numpy(dtype=float)

        processed_values = pd.to_numeric(
            processed_df[feature],
            errors="raise",
        ).to_numpy(dtype=float)

        if not np.allclose(
            raw_values,
            processed_values,
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        ):
            raise ValueError(
                f"Feature mismatch detected: {feature}"
            )

    # Reconstruct and validate multiclass labels.
    expected_target = raw_df["attack_category"].apply(
        lambda value: value
        if value in ["Benign", "DoS", "DDoS"]
        else "Other Attack"
    )

    if not expected_target.reset_index(drop=True).equals(
        processed_df[MULTICLASS_TARGET].reset_index(drop=True)
    ):
        raise ValueError(
            "Multiclass target mismatch."
        )

    print("Alignment validation passed.")

    return True


def attach_attack_metadata(predictions, raw_df):
    """
    Attach original attack labels to predictions using row_index.

    This function must only be called after alignment validation.
    """

    if "row_index" not in predictions.columns:
        raise ValueError("Predictions do not contain row_index.")

    row_indices = predictions["row_index"].to_numpy(dtype=int)

    if (
        len(row_indices) != len(raw_df)
        or len(set(row_indices)) != len(row_indices)
        or set(row_indices) != set(range(len(raw_df)))
    ):
        raise ValueError(
            "Prediction row indices do not cover the raw dataset exactly once."
        )

    if (
        row_indices.min() < 0
        or row_indices.max() >= len(raw_df)
    ):
        raise ValueError("Prediction row index is out of range.")

    matched_raw = raw_df.iloc[row_indices]

    result = predictions.copy()

    result["attack_category"] = (
        matched_raw["attack_category"].to_numpy()
    )

    result["attack_subcategory"] = (
        matched_raw["attack_subcategory"].to_numpy()
    )

    return result
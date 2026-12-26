def audit_dataset(dataframe):
    if "attack_category" not in dataframe.columns:
        raise ValueError("Missing required column: attack_category")

    missing_values = dataframe.isnull().sum()

    return {
        "shape": dataframe.shape,
        "dtypes": dataframe.dtypes,
        "missing_values": missing_values,
        "total_missing": missing_values.sum(),
        "duplicate_rows": dataframe.duplicated().sum(),
        "unique_values": dataframe.nunique(),
        "numeric_summary": dataframe.describe(),
        "sample_records": dataframe.head(5),
        "attack_distribution": dataframe["attack_category"].value_counts(),
    }
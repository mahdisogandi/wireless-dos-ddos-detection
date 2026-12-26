import numpy as np
import matplotlib.pyplot as plt


def save_feature_distribution(
    dataframe,
    feature,
    output_dir,
    target_column="target_multiclass",
):
    """
    Save a boxplot of a feature distribution across target classes.
    """

    if feature not in dataframe.columns:
        raise ValueError(f"Feature not found: {feature}")

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column not found: {target_column}")

    categories = [
        "Benign",
        "DoS",
        "DDoS",
        "Other Attack",
    ]

    plot_df = dataframe[[target_column, feature]].copy()

    if (plot_df[feature].dropna() < 0).any():
        raise ValueError(
            f"Negative values detected in {feature}; log1p is not valid."
        )

    plot_df["log_value"] = np.log1p(plot_df[feature])

    data = [
        plot_df.loc[
            plot_df[target_column] == category,
            "log_value",
        ].dropna()
        for category in categories
    ]

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.boxplot(
        data,
        tick_labels=categories,
        showfliers=False,
    )

    axis.set_title(f"{feature} Distribution by Attack Category")
    axis.set_xlabel("Attack Category")
    axis.set_ylabel(f"log(1 + {feature})")

    axis.tick_params(axis="x", labelrotation=15)

    figure.tight_layout()

    output_path = output_dir / f"{feature}_distribution.png"

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return output_path
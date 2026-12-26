import numpy as np
import matplotlib.pyplot as plt

from src.analysis.slowloris import (
    SLOWLORIS_FEATURES,
    SLOWLORIS_GROUP_NAMES,
)


def save_group_boxplots(
    groups,
    output_dir,
    features=SLOWLORIS_FEATURES,
    group_names=SLOWLORIS_GROUP_NAMES,
):
    """
    Generate and save boxplots for selected features
    across comparison groups.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nGenerating feature distribution plots...")

    for feature in features:
        plot_data = []

        for group_name in group_names:
            values = groups.loc[
                groups["comparison_group"] == group_name,
                feature,
            ].dropna()

            if feature in ["dlBytes", "ulBytes"]:
                if (values < 0).any():
                    raise ValueError(
                        f"Negative values found in {feature}."
                    )

                values = np.log1p(values)

            plot_data.append(values)

        figure, axis = plt.subplots(figsize=(10, 6))

        axis.boxplot(
            plot_data,
            tick_labels=[
                f"{name}\n(n={len(values)})"
                for name, values in zip(group_names, plot_data)
            ],
            showfliers=False,
        )

        axis.set_title(
            f"Distribution Comparison: {feature}"
        )

        axis.set_ylabel(
            "log(1 + value)"
            if feature in ["dlBytes", "ulBytes"]
            else feature
        )

        axis.set_xlabel("Comparison group")
        axis.grid(axis="y", alpha=0.3)

        figure.tight_layout()

        output_path = (
            output_dir
            / f"slowloris_{feature}_comparison.png"
        )

        figure.savefig(
            output_path,
            dpi=300,
        )

        plt.close(figure)

        print("Saved:", output_path)
